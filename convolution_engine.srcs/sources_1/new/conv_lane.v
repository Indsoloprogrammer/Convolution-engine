`timescale 1ns / 1ps
// ============================================================================
// conv_lane.v
// 9-DSP48E2 compute lane:
//   - Single vertical BCOUT->BCIN chain across all 9 PEs (0 fabric weight FFs)
//   - Three 3-DSP PCOUT->PCIN chains broken cleanly at PE1 and PE2 via OPMODE
//   - Weight shift order into w_in (9 cycles of w_shift_en):
//       PE8(R2,C2), PE5(R1,C2), PE2(R0,C2),
//       PE7(R2,C1), PE4(R1,C1), PE1(R0,C1),
//       PE6(R2,C0), PE3(R1,C0), PE0(R0,C0)
//   - Row-skewed CEB2 swap (2 FFs) enables zero-bubble, stall-safe pass swap
//   - Stage-5b decoupling + Stage-6 CARRY8 adders + Stage-7 saturating psum+ReLU
// ============================================================================
module conv_lane #(
    parameter integer ACC_W    = 24,
    parameter integer SATURATE = 1
) (
    input  wire                     clk,
    input  wire                     rst,
    input  wire                     pipe_en,      // Lane-registered streaming CE
    input  wire                     w_shift_en,   // Background B1 shift CE (lane-reg)
    input  wire                     w_swap_en,    // 1-cycle B1->B2 swap (aligned to Row-0 pixel)

    input  wire [7:0]               p_top_in,     // UINT8 from Stage-B1 group reg
    input  wire [7:0]               p_mid_in,     // UINT8 from Stage-B1 group reg
    input  wire [7:0]               p_bot_in,     // UINT8 from Stage-B1 group reg
    input  wire [7:0]               w_in,         // INT8 weight stream into PE0 B1

    // Pipeline-aligned Stage-6/7 control tags
    input  wire                     vld_p4,       // Driven by vld_p[6]
    input  wire                     col0_p4,      // Driven by col0_p[6]
    input  wire                     emit_final,
    input  wire                     conv_vld,
    input  wire                     acc_cfg,
    input  wire                     relu_cfg,

    input  wire signed [ACC_W-1:0]  psum_in,
    output reg  signed [ACC_W-1:0]  data_out
);
    // ------------------------------------------------------------------------
    // 1. Minimal Row-2 Fabric Skew (8 FFs; Row-0/1 skew absorbed in AREG=1/2)
    // ------------------------------------------------------------------------
    reg [7:0] p_bot_skew_r;
    always @(posedge clk) begin
        if (pipe_en)
            p_bot_skew_r <= p_bot_in;
    end

    // ------------------------------------------------------------------------
    // 2. Row-Skewed B1->B2 Swap Enables (2 FFs, stall-safe on pipe_en)
    //    Pulse w_swap_en for 1 cycle on the first active cycle of a new pass
    //    (or during S_IDLE/S_LOAD_R0 while idle, where ceb2_r0 fires directly).
    // ------------------------------------------------------------------------
    reg ceb2_r1_pend, ceb2_r2_pend;
    always @(posedge clk) begin
        if (rst) begin
            ceb2_r1_pend <= 1'b0;
            ceb2_r2_pend <= 1'b0;
        end else if (pipe_en) begin
            ceb2_r1_pend <= w_swap_en;
            ceb2_r2_pend <= ceb2_r1_pend;
        end
    end

    // Row 0 swaps immediately on w_swap_en; Rows 1 & 2 follow 1 & 2 active cycles later
    wire ce_b2_r0 = w_swap_en & pipe_en;
    wire ce_b2_r1 = ceb2_r1_pend & pipe_en;
    wire ce_b2_r2 = ceb2_r2_pend & pipe_en;

    // ------------------------------------------------------------------------
    // 3. Nine Hard DSP48E2 PEs (1 Contiguous B-Chain, 3 Hard PCIN Sub-Chains)
    // ------------------------------------------------------------------------
    wire [17:0] bc_0_3, bc_3_6, bc_6_1, bc_1_4, bc_4_7, bc_7_2, bc_2_5, bc_5_8;
    wire [47:0] pc_0_3, pc_3_6, pc_1_4, pc_4_7, pc_2_5, pc_5_8;
    wire [17:0] col0_sum, col1_sum, col2_sum;

    // --- Column 0: PE0 (R0) -> PE3 (R1) -> PE6 (R2) ---
    pe_dsp48e2 #(.AREG(1), .B_INPUT("DIRECT"),  .USE_PCIN(0)) u_pe0 (
        .clk(clk), .ce_pipe(pipe_en), .ce_b1(w_shift_en), .ce_b2(ce_b2_r0),
        .img_in(p_top_in), .w_in(w_in), .bcin(18'd0), .pcin(48'd0),
        .bcout(bc_0_3), .pcout(pc_0_3), .sum_out()
    );
    pe_dsp48e2 #(.AREG(2), .B_INPUT("CASCADE"), .USE_PCIN(1)) u_pe3 (
        .clk(clk), .ce_pipe(pipe_en), .ce_b1(w_shift_en), .ce_b2(ce_b2_r1),
        .img_in(p_mid_in), .w_in(8'd0), .bcin(bc_0_3), .pcin(pc_0_3),
        .bcout(bc_3_6), .pcout(pc_3_6), .sum_out()
    );
    pe_dsp48e2 #(.AREG(2), .B_INPUT("CASCADE"), .USE_PCIN(1)) u_pe6 (
        .clk(clk), .ce_pipe(pipe_en), .ce_b1(w_shift_en), .ce_b2(ce_b2_r2),
        .img_in(p_bot_skew_r), .w_in(8'd0), .bcin(bc_3_6), .pcin(pc_3_6),
        .bcout(bc_6_1), .pcout(), .sum_out(col0_sum)
    );

    // --- Column 1: PE1 (R0) -> PE4 (R1) -> PE7 (R2) ---
    pe_dsp48e2 #(.AREG(1), .B_INPUT("CASCADE"), .USE_PCIN(0)) u_pe1 (
        .clk(clk), .ce_pipe(pipe_en), .ce_b1(w_shift_en), .ce_b2(ce_b2_r0),
        .img_in(p_top_in), .w_in(8'd0), .bcin(bc_6_1), .pcin(48'd0),
        .bcout(bc_1_4), .pcout(pc_1_4), .sum_out()
    );
    pe_dsp48e2 #(.AREG(2), .B_INPUT("CASCADE"), .USE_PCIN(1)) u_pe4 (
        .clk(clk), .ce_pipe(pipe_en), .ce_b1(w_shift_en), .ce_b2(ce_b2_r1),
        .img_in(p_mid_in), .w_in(8'd0), .bcin(bc_1_4), .pcin(pc_1_4),
        .bcout(bc_4_7), .pcout(pc_4_7), .sum_out()
    );
    pe_dsp48e2 #(.AREG(2), .B_INPUT("CASCADE"), .USE_PCIN(1)) u_pe7 (
        .clk(clk), .ce_pipe(pipe_en), .ce_b1(w_shift_en), .ce_b2(ce_b2_r2),
        .img_in(p_bot_skew_r), .w_in(8'd0), .bcin(bc_4_7), .pcin(pc_4_7),
        .bcout(bc_7_2), .pcout(), .sum_out(col1_sum)
    );

    // --- Column 2: PE2 (R0) -> PE5 (R1) -> PE8 (R2) ---
    pe_dsp48e2 #(.AREG(1), .B_INPUT("CASCADE"), .USE_PCIN(0)) u_pe2 (
        .clk(clk), .ce_pipe(pipe_en), .ce_b1(w_shift_en), .ce_b2(ce_b2_r0),
        .img_in(p_top_in), .w_in(8'd0), .bcin(bc_7_2), .pcin(48'd0),
        .bcout(bc_2_5), .pcout(pc_2_5), .sum_out()
    );
    pe_dsp48e2 #(.AREG(2), .B_INPUT("CASCADE"), .USE_PCIN(1)) u_pe5 (
        .clk(clk), .ce_pipe(pipe_en), .ce_b1(w_shift_en), .ce_b2(ce_b2_r1),
        .img_in(p_mid_in), .w_in(8'd0), .bcin(bc_2_5), .pcin(pc_2_5),
        .bcout(bc_5_8), .pcout(pc_5_8), .sum_out()
    );
    pe_dsp48e2 #(.AREG(2), .B_INPUT("CASCADE"), .USE_PCIN(1)) u_pe8 (
        .clk(clk), .ce_pipe(pipe_en), .ce_b1(w_shift_en), .ce_b2(ce_b2_r2),
        .img_in(p_bot_skew_r), .w_in(8'd0), .bcin(bc_5_8), .pcin(pc_5_8),
        .bcout(), .pcout(), .sum_out(col2_sum)
    );

    // ------------------------------------------------------------------------
    // 4. Stage-5b Decoupling & Stage-6 Horizontal CARRY8 Accumulation (no resets)
    // ------------------------------------------------------------------------
    (* dont_touch = "true" *) reg signed [17:0] s1_r, s2_r, s3_r;
    reg signed [17:0] acc0;
    reg signed [18:0] acc1;
    reg signed [19:0] conv_r;

    always @(posedge clk) begin
        if (pipe_en) begin
            s1_r <= $signed(col0_sum);
            s2_r <= $signed(col1_sum);
            s3_r <= $signed(col2_sum);

            if (vld_p4)
                acc0 <= s1_r;

            acc1   <= col0_p4 ? {s2_r[17], s2_r}
                              : ({acc0[17], acc0} + {s2_r[17], s2_r});

            conv_r <= (emit_final || col0_p4) ? {acc1[18], acc1}
                                              : ({acc1[18], acc1} + {{2{s3_r[17]}}, s3_r});
        end
    end

    // ------------------------------------------------------------------------
    // 5. Stage-7a: 25-bit Signed Addition (pure CARRY8 path -> >750 MHz)
    // ------------------------------------------------------------------------
    wire signed [ACC_W-1:0] conv_ext = {{(ACC_W-20){conv_r[19]}}, conv_r};
    wire signed [ACC_W-1:0] psum_eff = acc_cfg ? psum_in : {ACC_W{1'b0}};
    reg  signed [ACC_W:0]   sum_wide_r;
    reg                     stage7b_vld_r;

    always @(posedge clk) begin
        if (rst) begin
            stage7b_vld_r <= 1'b0;
        end else begin
            stage7b_vld_r <= conv_vld;
            if (conv_vld)
                sum_wide_r <= {conv_ext[ACC_W-1], conv_ext}
                            + {psum_eff[ACC_W-1], psum_eff};
        end
    end

    // ------------------------------------------------------------------------
    // 6. Stage-7b: 1-LUT Signed Saturation + Fused ReLU -> data_out (>850 MHz)
    //    (When acc_cfg==0, 20b conv_ext cannot overflow 24b -> ovf_pos/neg=0)
    // ------------------------------------------------------------------------
    localparam signed [ACC_W-1:0] SAT_MAX = {1'b0, {(ACC_W-1){1'b1}}};
    localparam signed [ACC_W-1:0] SAT_MIN = {1'b1, {(ACC_W-1){1'b0}}};

    wire ovf_pos = (sum_wide_r[ACC_W:ACC_W-1] == 2'b01);
    wire ovf_neg = (sum_wide_r[ACC_W:ACC_W-1] == 2'b10);

    wire signed [ACC_W-1:0] acc_val =
        (SATURATE && ovf_pos) ? SAT_MAX :
        (SATURATE && ovf_neg) ? SAT_MIN :
                                sum_wide_r[ACC_W-1:0];

    wire signed [ACC_W-1:0] out_next =
        (relu_cfg && acc_val[ACC_W-1]) ? {ACC_W{1'b0}} : acc_val;

    always @(posedge clk) begin
        if (stage7b_vld_r)
            data_out <= out_next;
    end
endmodule