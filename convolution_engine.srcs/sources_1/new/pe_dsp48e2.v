`timescale 1ns / 1ps
// ============================================================================
// pe_dsp48e2.v
// Hard UltraScale+ DSP48E2 leaf PE:
//   - UINT8 pixel on A (zero-extended to 30b), INT8 weight on B (sign-ext 18b)
//   - BREG=2, BCASCREG=1: B1 shifts next weight via CEB1 -> BCOUT;
//                         B2 holds active weight and latches B1 on CEB2
//   - AREG=1 (Row 0) or AREG=2 (Rows 1-2) absorbs row-alignment skew in silicon
//   - MREG=1, PREG=1, static OPMODE (0x005 for Row 0, 0x015 for Rows 1-2 PCIN)
// ============================================================================
module pe_dsp48e2 #(
    parameter integer AREG      = 1,        // 1 for Row 0, 2 for Rows 1-2
    parameter         B_INPUT   = "DIRECT", // "DIRECT" (PE0) or "CASCADE" (others)
    parameter integer USE_PCIN  = 0         // 0: P = A*B, 1: P = A*B + PCIN
) (
    input  wire        clk,
    input  wire        ce_pipe,    // Lane-registered streaming clock enable
    input  wire        ce_b1,      // Background weight shift enable (B1 -> BCOUT)
    input  wire        ce_b2,      // Active weight swap enable (B1 -> B2)

    input  wire [7:0]  img_in,     // UINT8 activation
    input  wire [7:0]  w_in,       // INT8 weight (used only when B_INPUT=="DIRECT")
    input  wire [17:0] bcin,       // Hard B cascade from previous DSP in column
    input  wire [47:0] pcin,       // Hard P cascade from previous row in column

    output wire [17:0] bcout,      // Hard B cascade to next DSP in column
    output wire [47:0] pcout,      // Hard P cascade to next row in column
    output wire [17:0] sum_out     // Fabric exit (used only on Row-2 PEs)
);
    wire [47:0] p_full;
    assign sum_out = p_full[17:0];

    // Static ALU control:
    //   W=00 (0), Z=000 (0) or 001 (PCIN), Y=01 (M), X=01 (M)
    localparam [8:0] STATIC_OPMODE = (USE_PCIN != 0) ? 9'b00_001_01_01
                                                     : 9'b00_000_01_01;

    // Zero-extend UINT8 activation to 30-bit signed A port
    wire [29:0] a_port = {22'd0, img_in};
    // Sign-extend INT8 weight to 18-bit signed B port
    wire [17:0] b_port = {{10{w_in[7]}}, w_in};

    DSP48E2 #(
        // Feature Control
        .AMULTSEL          ("A"),
        .A_INPUT           ("DIRECT"),
        .BMULTSEL          ("B"),
        .B_INPUT           (B_INPUT),
        .PREADDINSEL       ("A"),
        .RND               (48'h000000000000),
        .USE_MULT          ("MULTIPLY"),
        .USE_SIMD          ("ONE48"),
        .USE_WIDEXOR       ("FALSE"),
        .XORSIMD           ("XOR24_48_96"),
        // Pattern Detector (unused)
        .AUTORESET_PATDET  ("NO_RESET"),
        .AUTORESET_PRIORITY("RESET"),
        .MASK              (48'h3fffffffffff),
        .PATTERN           (48'h000000000000),
        .SEL_MASK          ("MASK"),
        .SEL_PATTERN       ("PATTERN"),
        .USE_PATTERN_DETECT("NO_PATDET"),
        // Pipeline Register Control
        .ACASCREG          (AREG),
        .ADREG             (0),
        .ALUMODEREG        (0),
        .AREG              (AREG),
        .BCASCREG          (1),           // BCOUT taps B1 (shadow chain)
        .BREG              (2),           // B1 -> B2 double buffer
        .CARRYINREG        (0),
        .CARRYINSELREG     (0),
        .CREG              (0),
        .DREG              (0),
        .INMODEREG         (0),
        .MREG              (1),
        .OPMODEREG         (0),
        .PREG              (1)
    ) u_dsp (
        // Cascade Outputs
        .ACOUT             (),
        .BCOUT             (bcout),
        .CARRYCASCOUT      (),
        .MULTSIGNOUT       (),
        .PCOUT             (pcout),
        // Status & Data Outputs
        .OVERFLOW          (),
        .PATTERNBDETECT    (),
        .PATTERNDETECT     (),
        .UNDERFLOW         (),
        .CARRYOUT          (),
        .P                 (p_full),
        .XOROUT            (),
        // Cascade Inputs
        .ACIN              (30'd0),
        .BCIN              (bcin),
        .CARRYCASCIN       (1'b0),
        .MULTSIGNIN        (1'b0),
        .PCIN              ((USE_PCIN != 0) ? pcin : 48'd0),
        // Control Inputs (INMODE=0 selects A2 and B2)
        .ALUMODE           (4'b0000),     // Z + W + X + Y + CIN
        .CARRYINSEL        (3'b000),
        .CLK               (clk),
        .INMODE            (5'b00000),
        .OPMODE            (STATIC_OPMODE),
        // Data Inputs
        .A                 (a_port),
        .B                 (b_port),
        .C                 (48'd0),
        .CARRYIN           (1'b0),
        .D                 (27'd0),
        // Clock Enables (when AREG=1, A2 is active and CEA1 must be 0)
        .CEA1              ((AREG == 2) ? ce_pipe : 1'b0),
        .CEA2              (ce_pipe),
        .CEAD              (1'b0),
        .CEALUMODE         (1'b0),
        .CEB1              (ce_b1),
        .CEB2              (ce_b2),
        .CEC               (1'b0),
        .CECARRYIN         (1'b0),
        .CECTRL            (1'b0),
        .CED               (1'b0),
        .CEINMODE          (1'b0),
        .CEM               (ce_pipe),
        .CEP               (ce_pipe),
        // Resets tied off for zero reset-fanout >600 MHz closure
        .RSTA              (1'b0),
        .RSTALLCARRYIN     (1'b0),
        .RSTALUMODE        (1'b0),
        .RSTB              (1'b0),
        .RSTC              (1'b0),
        .RSTCTRL           (1'b0),
        .RSTD              (1'b0),
        .RSTINMODE         (1'b0),
        .RSTM              (1'b0),
        .RSTP              (1'b0)
    );
endmodule