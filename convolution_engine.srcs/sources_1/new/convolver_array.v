`timescale 1ns / 1ps
// ============================================================================
// convolver_array.v
// Upgraded 600+ MHz 3x3 streaming convolution engine:
//   - 0.5 BRAM36 runtime-programmable dual-row line buffer (size_m1 = SIZE-1)
//   - Independent W_PAR-wide background weight loader into DSP48E2 B1 shadow
//   - Zero-bubble, stall-safe row-skewed B1->B2 swap (w_swap_on_start)
//   - 2-stage 4-lane grouped broadcast + replicated per-lane CE/valid FFs
//   - Explicit UINT8 activation x INT8 weight, saturating ACC_W psum + ReLU
// ============================================================================
module convolver_array #(
    parameter integer M        = 4,     // Parallel output filters (M >= 1)
    parameter integer MAX_SIZE = 1024,  // Max supported width (1 RAMB18E2 up to 1024)
    parameter integer W_PAR    = 1,     // Parallel lanes loaded per w_valid cycle (1, 2, 4...)
    parameter integer ACC_W    = 24,    // Signed accumulator width
    parameter integer SATURATE = 1,     // 1 = signed saturation on ACC_W overflow
    parameter integer ADDR_W   = $clog2(MAX_SIZE)
) (
    input  wire                     clk,
    input  wire                     reset,

    // Pixel pass control & streaming interface (UINT8 activations)
    input  wire                     start,
    input  wire [ADDR_W-1:0]        size_m1,         // Runtime (SIZE - 1), valid for SIZE >= 4
    input  wire                     acc_en,          // Latched on start: add psum_in
    input  wire                     relu_en,         // Latched on start: fused ReLU
    input  wire                     w_swap_on_start, // Latched on start: swap B1->B2 for this pass
    input  wire                     in_valid,
    input  wire [7:0]               data_in,

    // Independent background weight loader (INT8 weights into DSP48E2 B1 shadow)
    input  wire                     w_valid,
    input  wire [W_PAR*8-1:0]       w_data_in,
    output reg                      w_load_done,     // 1-cycle pulse when all M*9 B1 regs loaded
    output reg                      w_swap_done,     // 1-cycle pulse when B1->B2 swap completes (B1 free)

    // External partial-sum interface (1-cycle read latency) & packed outputs
    input  wire [M*ACC_W-1:0]       psum_in,
    output wire                     psum_rd_en,
    output wire [M*ACC_W-1:0]       data_out,
    output reg                      valid,
    output reg                      done
);
    // ------------------------------------------------------------------------
    // 1. Parameters & 5-State Streaming FSM
    // ------------------------------------------------------------------------
    localparam [2:0] S_IDLE      = 3'd0,
                     S_LOAD_R0   = 3'd1,
                     S_STREAM    = 3'd2,
                     S_FLUSH_ROW = 3'd3,
                     S_DRAIN     = 3'd4;

    localparam integer GRP_SIZE   = 4;
    localparam integer NUM_GRP    = (M + GRP_SIZE - 1) / GRP_SIZE;
    localparam integer NUM_WBANKS = (M + W_PAR - 1) / W_PAR;
    localparam integer W_BANK_W   = (NUM_WBANKS > 1) ? $clog2(NUM_WBANKS) : 1;

    (* max_fanout = 16 *) reg [2:0] state;
    reg [ADDR_W-1:0] size_m1_r;
    reg [ADDR_W-1:0] col;
    reg [ADDR_W-1:0] row;
    reg              acc_cfg;
    reg              relu_cfg;
    reg              swap_cfg;

    wire lb_start_pulse = (state == S_IDLE) && start;
    wire lb_en          = ((state == S_LOAD_R0 || state == S_STREAM) && in_valid) ||
                          (state == S_FLUSH_ROW) ||
                          (state == S_DRAIN);
    wire pipe_en        = (state == S_STREAM && in_valid) ||
                          (state == S_FLUSH_ROW) ||
                          (state == S_DRAIN);

    wire row1_mask = (state == S_STREAM) && (row == {{(ADDR_W-1){1'b0}}, 1'b1});
    wire flush_row = (state == S_FLUSH_ROW);
    // ------------------------------------------------------------------------
    // 2. Single-RAMB18E2 (0.5 BRAM36) Runtime-Width Packed Line Buffer
    // ------------------------------------------------------------------------
    wire [7:0] p_top_lb, p_mid_lb, p_bot_lb;

    line_buffer_packed #(
        .MAX_SIZE (MAX_SIZE),
        .ADDR_W   (ADDR_W)
    ) u_lb_packed (
        .clk         (clk),
        .rst         (reset),
        .start_pulse (lb_start_pulse),
        .pipe_en     (lb_en),
        .width_m1    (size_m1_r),
        .row1_mask   (row1_mask),
        .flush_row   (flush_row),
        .data_in     (data_in),
        .p_top_out   (p_top_lb),
        .p_mid_out   (p_mid_lb),
        .p_bot_out   (p_bot_lb)
    );

    // ------------------------------------------------------------------------
    // 3. Front-End 2-Cycle Tag Alignment (Matches RAMB18E2 DOA_REG=1 Latency)
    // ------------------------------------------------------------------------
    wire tag_vld_0    = (state == S_STREAM) || (state == S_FLUSH_ROW);
    wire tag_col0_0   = (col == {ADDR_W{1'b0}});
    wire tag_rowgt1_0 = (state == S_FLUSH_ROW) || (row > {{(ADDR_W-1){1'b0}}, 1'b1});
    wire tag_last_0   = (state == S_FLUSH_ROW) && (col == size_m1_r);
    wire tag_swap_0   = swap_cfg && row1_mask && tag_col0_0;

    reg tag_vld_d1,    tag_vld_d2;
    reg tag_col0_d1,   tag_col0_d2;
    reg tag_rowgt1_d1, tag_rowgt1_d2;
    reg tag_last_d1,   tag_last_d2;
    reg tag_swap_d1,   tag_swap_d2;

    // ------------------------------------------------------------------------
    // 4. Two-Stage 4-Lane Grouped Broadcast & Split Clock-Enable Domains
    // ------------------------------------------------------------------------
    // Stage B0 (combinational pipe_en domain)
    reg [7:0] p_top_bcast;
    (* dont_touch = "true" *) reg [7:0] p_mid_bcast;
    reg [7:0] p_bot_bcast;
    reg tag_vld_bcast, tag_col0_bcast, tag_rowgt1_bcast, tag_last_bcast, tag_swap_bcast;

    // Replicated registered back-end enables (0-LUT local route to DSP/lane CEs)
    reg pipe_en_ctrl;
    (* equivalent_register_removal = "no" , dont_touch = "true"*) reg [NUM_GRP-1:0] pipe_en_grp;
    (* equivalent_register_removal = "no" , dont_touch = "true"*) reg [M-1:0]       pipe_en_lane;
//    (* equivalent_register_removal = "no" , dont_touch = "true" *) reg [M-1:0]       w_swap_en_lane;
//    (* equivalent_register_removal = "no" , dont_touch = "true"*) reg [M-1:0]       conv_vld_lane;

    // Stage B1: 1 fabric register per 4 lanes (enabled by pipe_en_grp)
    (* dont_touch = "true" *) reg [7:0] p_top_grp [0:NUM_GRP-1];
    (* dont_touch = "true" *) reg [7:0] p_mid_grp [0:NUM_GRP-1];
    (* dont_touch = "true" *) reg [7:0] p_bot_grp [0:NUM_GRP-1];

    // 7-stage control tags + swap completion tracker (registered pipe_en_ctrl domain)
    reg [6:0] vld_p, col0_p, rowgt1_p, last_p;
    reg       emit_final;
    reg       conv_vld;
    reg       conv_last;
    reg stage7b_vld, stage7b_last;
    reg       w_swap_ctrl;
    reg       swap_r1_pend, swap_r2_pend;

    // Lookahead external psum BRAM read strobe (1 cycle ahead of conv_vld)
    wire out_fire     = pipe_en_ctrl && (emit_final || (vld_p[6] && (!col0_p[6] || rowgt1_p[6])));
    assign psum_rd_en = out_fire && acc_cfg;

    // ------------------------------------------------------------------------
    // 5. Independent Background Weight Loader (2-Stage Pipelined -> B1 Shadow)
    // ------------------------------------------------------------------------
    reg [3:0]           w_tap_cnt;
    reg [W_BANK_W-1:0]  w_bank_cnt;
    reg [W_PAR*8-1:0]   w_data_bcast;
    reg                 w_valid_d1;
    reg [W_BANK_W-1:0]  w_bank_d1;
    reg                 w_done_d1;
    reg                 w_done_d2;

    (* dont_touch = "true" *) reg [W_PAR*8-1:0] w_data_grp [0:NUM_GRP-1];
    (* equivalent_register_removal = "no" *) reg [M-1:0] w_shift_en_lane;

    // ------------------------------------------------------------------------
    // 6. M Parallel 9-DSP48E2 Compute Lanes
    // ------------------------------------------------------------------------
    genvar m;
    generate
        for (m = 0; m < M; m = m + 1) begin : gen_lane
            (* DONT_TOUCH = "yes" *) reg w_swap_en_r;
            (* DONT_TOUCH = "yes" *) reg conv_vld_r;

            always @(posedge clk) begin
                if (reset) begin
                    w_swap_en_r <= 1'b0;
                    conv_vld_r  <= 1'b0;
                end else begin
                    if (pipe_en_lane[m])
                        w_swap_en_r <= tag_swap_bcast;
                    conv_vld_r <= out_fire;
                end
            end

            conv_lane #(
                .ACC_W    (ACC_W),
                .SATURATE (SATURATE)
            ) u_lane (
                .clk        (clk),
                .rst        (reset),
                .pipe_en    (pipe_en_lane[m]),
                .w_shift_en (w_shift_en_lane[m]),
                .w_swap_en  (w_swap_en_r),
                .p_top_in   (p_top_grp[m / GRP_SIZE]),
                .p_mid_in   (p_mid_grp[m / GRP_SIZE]),
                .p_bot_in   (p_bot_grp[m / GRP_SIZE]),
                .w_in       (w_data_grp[m / GRP_SIZE][(m % W_PAR)*8 +: 8]),
                .vld_p4     (vld_p[6]),
                .col0_p4    (col0_p[6]),
                .emit_final (emit_final),
                .conv_vld   (conv_vld_r),
                .acc_cfg    (acc_cfg),
                .relu_cfg   (relu_cfg),
                .psum_in    (psum_in[m*ACC_W +: ACC_W]),
                .data_out   (data_out[m*ACC_W +: ACC_W])
            );
        end
    
    endgenerate

    // ------------------------------------------------------------------------
    // 7. Sequential Control, Broadcast, Tag Shift & Background Weight Loader
    // ------------------------------------------------------------------------
    integer g, i;
    always @(posedge clk) begin
        if (reset) begin
            stage7b_vld  <= 1'b0;
            stage7b_last <= 1'b0;
            state            <= S_IDLE;
            size_m1_r        <= {ADDR_W{1'b0}};
            col              <= {ADDR_W{1'b0}};
            row              <= {ADDR_W{1'b0}};
            acc_cfg          <= 1'b0;
            relu_cfg         <= 1'b0;
            swap_cfg         <= 1'b0;

            tag_vld_d1       <= 1'b0; tag_vld_d2       <= 1'b0;
            tag_col0_d1      <= 1'b0; tag_col0_d2      <= 1'b0;
            tag_rowgt1_d1    <= 1'b0; tag_rowgt1_d2    <= 1'b0;
            tag_last_d1      <= 1'b0; tag_last_d2      <= 1'b0;
            tag_swap_d1      <= 1'b0; tag_swap_d2      <= 1'b0;

            tag_vld_bcast    <= 1'b0;
            tag_col0_bcast   <= 1'b0;
            tag_rowgt1_bcast <= 1'b0;
            tag_last_bcast   <= 1'b0;
            tag_swap_bcast   <= 1'b0;

            pipe_en_ctrl     <= 1'b0;
            pipe_en_grp      <= {NUM_GRP{1'b0}};
            pipe_en_lane     <= {M{1'b0}};

            vld_p            <= 7'd0;
            col0_p           <= 7'd0;
            rowgt1_p         <= 7'd0;
            last_p           <= 7'd0;
            emit_final       <= 1'b0;
            conv_vld         <= 1'b0;
            conv_last        <= 1'b0;
            w_swap_ctrl      <= 1'b0;
            swap_r1_pend     <= 1'b0;
            swap_r2_pend     <= 1'b0;
            w_swap_done      <= 1'b0;
            valid            <= 1'b0;
            done             <= 1'b0;

            w_tap_cnt        <= 4'd0;
            w_bank_cnt       <= {W_BANK_W{1'b0}};
            w_valid_d1       <= 1'b0;
            w_bank_d1        <= {W_BANK_W{1'b0}};
            w_shift_en_lane  <= {M{1'b0}};
            w_done_d1 <= 1'b0; w_done_d2 <= 1'b0; w_load_done <= 1'b0;
        end else begin
            // Default 1-cycle strobes
            conv_vld      <= 1'b0;
            stage7b_vld  <= conv_vld;
            stage7b_last <= conv_last;
            valid        <= stage7b_vld;
            done         <= stage7b_last;
            conv_last     <= 1'b0;
            w_swap_done   <= 1'b0;

            // --- Independent Background Weight Loader ---
            w_data_bcast <= w_data_in;
            w_valid_d1   <= w_valid;
            w_bank_d1    <= w_bank_cnt;
            w_done_d1    <= 1'b0;
            w_done_d2   <= w_done_d1;
            w_load_done <= w_done_d2;

            if (w_valid) begin
                if (w_tap_cnt == 4'd8) begin
                    w_tap_cnt <= 4'd0;
                    if (w_bank_cnt == NUM_WBANKS - 1) begin
                        w_bank_cnt <= {W_BANK_W{1'b0}};
                        w_done_d1  <= 1'b1;
                    end else begin
                        w_bank_cnt <= w_bank_cnt + 1'b1;
                    end
                end else begin
                    w_tap_cnt <= w_tap_cnt + 1'b1;
                end
            end

            for (g = 0; g < NUM_GRP; g = g + 1)
                w_data_grp[g] <= w_data_bcast;

            for (i = 0; i < M; i = i + 1)
                w_shift_en_lane[i] <= w_valid_d1 && (w_bank_d1 == (i / W_PAR));

            // --- Front-End Tag Delay (2 active lb_en cycles, matching DOA_REG=1) ---
            if (lb_start_pulse) begin
                tag_vld_d1    <= 1'b0; tag_vld_d2    <= 1'b0;
                tag_col0_d1   <= 1'b0; tag_col0_d2   <= 1'b0;
                tag_rowgt1_d1 <= 1'b0; tag_rowgt1_d2 <= 1'b0;
                tag_last_d1   <= 1'b0; tag_last_d2   <= 1'b0;
                tag_swap_d1   <= 1'b0; tag_swap_d2   <= 1'b0;
            end else if (lb_en) begin
                tag_vld_d1    <= tag_vld_0;    tag_vld_d2    <= tag_vld_d1;
                tag_col0_d1   <= tag_col0_0;   tag_col0_d2   <= tag_col0_d1;
                tag_rowgt1_d1 <= tag_rowgt1_0; tag_rowgt1_d2 <= tag_rowgt1_d1;
                tag_last_d1   <= tag_last_0;   tag_last_d2   <= tag_last_d1;
                tag_swap_d1   <= tag_swap_0;   tag_swap_d2   <= tag_swap_d1;
            end

            // --- Replicated Back-End Clock Enables ---
            pipe_en_ctrl <= pipe_en;
            pipe_en_grp  <= {NUM_GRP{pipe_en}};
            pipe_en_lane <= {M{pipe_en}};

            // --- Stage B0 (combinational pipe_en domain) ---
            if (pipe_en) begin
                p_top_bcast      <= p_top_lb;
                p_mid_bcast      <= p_mid_lb;
                p_bot_bcast      <= p_bot_lb;
                tag_vld_bcast    <= tag_vld_d2;
                tag_col0_bcast   <= tag_col0_d2;
                tag_rowgt1_bcast <= tag_rowgt1_d2;
                tag_last_bcast   <= tag_last_d2;
                tag_swap_bcast   <= tag_swap_d2;
            end

            // --- Stage B1 (registered pipe_en_grp domain) ---
            for (g = 0; g < NUM_GRP; g = g + 1) begin
                if (pipe_en_grp[g]) begin
                    p_top_grp[g] <= p_top_bcast;
                    p_mid_grp[g] <= p_mid_bcast;
                    p_bot_grp[g] <= p_bot_bcast;
                end
            end

            // --- Control-Tag Shift, Swap Tracker & Stage-6 Firing (pipe_en_ctrl) ---
            if (pipe_en_ctrl) begin
                w_swap_ctrl    <= tag_swap_bcast;
                swap_r1_pend   <= w_swap_ctrl;
                swap_r2_pend   <= swap_r1_pend;
                w_swap_done    <= swap_r2_pend;

                vld_p    <= {vld_p[5:0],    tag_vld_bcast};
                col0_p   <= {col0_p[5:0],   tag_col0_bcast};
                rowgt1_p <= {rowgt1_p[5:0], tag_rowgt1_bcast};
                last_p   <= {last_p[5:0],   tag_last_bcast};

                if (emit_final) begin
                    conv_vld      <= 1'b1;
                    conv_last     <= 1'b1;
                    emit_final    <= 1'b0;
                end else if (vld_p[6]) begin
                    if (col0_p[6]) begin
                        if (rowgt1_p[6]) begin
                            conv_vld      <= 1'b1;
                        end
                    end else begin
                        conv_vld      <= 1'b1;
                        if (last_p[6])
                            emit_final <= 1'b1;
                    end
                end
            end

            // --- 5-State Streaming FSM ---
            case (state)
                S_IDLE: begin
                    if (start) begin
                        size_m1_r <= size_m1;
                        acc_cfg   <= acc_en;
                        relu_cfg  <= relu_en;
                        swap_cfg  <= w_swap_on_start;
                        col       <= {ADDR_W{1'b0}};
                        row       <= {ADDR_W{1'b0}};
                        state     <= S_LOAD_R0;
                    end
                end

                S_LOAD_R0: begin
                    if (in_valid) begin
                        if (col == size_m1_r) begin
                            col   <= {ADDR_W{1'b0}};
                            row   <= {{(ADDR_W-1){1'b0}}, 1'b1};
                            state <= S_STREAM;
                        end else begin
                            col <= col + 1'b1;
                        end
                    end
                end

                S_STREAM: begin
                    if (in_valid) begin
                        if (col == size_m1_r) begin
                            col <= {ADDR_W{1'b0}};
                            if (row == size_m1_r)
                                state <= S_FLUSH_ROW;
                            else
                                row <= row + 1'b1;
                        end else begin
                            col <= col + 1'b1;
                        end
                    end
                end

                S_FLUSH_ROW: begin
                    if (col == size_m1_r) begin
                        col   <= {ADDR_W{1'b0}};
                        state <= S_DRAIN;
                    end else begin
                        col <= col + 1'b1;
                    end
                end

                S_DRAIN: begin
                    if (stage7b_last)
                        state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule