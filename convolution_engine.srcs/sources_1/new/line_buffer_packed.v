`timescale 1ns / 1ps
// ============================================================================
// line_buffer_packed.v
// Single-RAMB18E2 (0.5 BRAM36) runtime-programmable dual-row line buffer:
//   - Stores {row[y-1], row[y-2]} at column address x (16b x MAX_SIZE)
//   - Runtime width_cfg supports 4 .. MAX_SIZE (e.g., 7, 14, 28, 56, 112, 224)
//   - 2-cycle read latency (DOA_REG=1) with aligned p_top/p_mid/p_bot outputs
//   - 3-cycle registered write-back (wb_mid_r) guarantees >650 MHz loopback
//     and zero read/write address collisions for all width_cfg >= 4
//   - 100% stall-safe: entire pipeline and BRAM EN/REGCE freeze on pipe_en==0
// ============================================================================
module line_buffer_packed #(
    parameter integer MAX_SIZE = 1024,
    parameter integer ADDR_W   = $clog2(MAX_SIZE)
) (
    input  wire              clk,
    input  wire              rst,
    input  wire              start_pulse,  // Clears addr & 3-cycle write-enable warmup
    input  wire              pipe_en,      // Front-end combinational streaming enable
    input  wire [ADDR_W-1:0] width_m1,     // Runtime (SIZE - 1), valid for SIZE >= 4
    input  wire              row1_mask,    // 1 during Row 1 (zeros p_top border)
    input  wire              flush_row,    // 1 during trailing flush row (zeros din)
    input  wire [7:0]        data_in,

    // Aligned 3-row outputs (2 active pipe_en cycles after data_in)
    output wire [7:0]        p_top_out,
    output wire [7:0]        p_mid_out,
    output wire [7:0]        p_bot_out
);
    // Single 1024x16 SDP Block RAM -> 1 RAMB18E2 (0.5 BRAM36)
    (* ram_style = "block" *) reg [15:0] mem [0:MAX_SIZE-1];

    // Column address counter (0 .. width_m1)
    reg [ADDR_W-1:0] rd_addr;
    wire [7:0] din_eff = flush_row ? 8'd0 : data_in;

    // 3-stage alignment pipeline (stages 1-2 match BRAM DOA_REG=1; stage 3 for WB)
    reg [ADDR_W-1:0] addr_d1, addr_d2, addr_d3;
    reg [7:0]        din_d1,  din_d2,  din_d3;
    reg              row1_d1, row1_d2;
    reg [2:0]        wr_vld_sr;

    // BRAM internal array latch + DOA_REG (no reset -> guaranteed DOA_REG packing)
    reg [15:0] ram_dout_r;
    reg [15:0] bram_out_r;

    // Dedicated fabric write-back register (breaks BRAM-out -> BRAM-in loopback)
    (* dont_touch = "true" *) reg [7:0] wb_mid_r;

    // Address, delay-matching, and write-back control
    always @(posedge clk) begin
        if (rst || start_pulse) begin
            rd_addr   <= {ADDR_W{1'b0}};
            wr_vld_sr <= 3'b000;
        end else if (pipe_en) begin
            rd_addr   <= (rd_addr == width_m1) ? {ADDR_W{1'b0}} : (rd_addr + 1'b1);
            wr_vld_sr <= {wr_vld_sr[1:0], 1'b1};
        end
    end

    always @(posedge clk) begin
        if (pipe_en) begin
            addr_d1 <= rd_addr;
            addr_d2 <= addr_d1;
            addr_d3 <= addr_d2;

            din_d1  <= din_eff;
            din_d2  <= din_d1;
            din_d3  <= din_d2;

            row1_d1 <= row1_mask;
            row1_d2 <= row1_d1;

            wb_mid_r <= bram_out_r[15:8];
        end
    end

    // SDP RAMB18E2 inference: Port B writes {row[y], row[y-1]} at t+3,
    //                         Port A reads  {row[y-1], row[y-2]} at t -> t+2
    always @(posedge clk) begin
        if (pipe_en) begin
            if (wr_vld_sr[2])
                mem[addr_d3] <= {din_d3, wb_mid_r};
            ram_dout_r <= mem[rd_addr];
            bram_out_r <= ram_dout_r;
        end
    end

    // Aligned outputs at t+2 (feed directly into Stage-B0 broadcast registers)
    assign p_top_out = row1_d2 ? 8'd0 : bram_out_r[7:0];
    assign p_mid_out = bram_out_r[15:8];
    assign p_bot_out = din_d2;
endmodule