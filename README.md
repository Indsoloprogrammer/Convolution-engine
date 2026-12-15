# convolver_array

**A stall-safe, 600+ MHz streaming 3×3 convolution engine for Zynq UltraScale+, built on hard DSP48E2 cascades.**

`convolver_array` computes M output filters in parallel from a single shared input pixel stream.
It uses one shared line buffer, M nine-DSP compute lanes chained through dedicated PCOUT→PCIN cascades,
and a stall-safe control scheme that keeps every DSP clock-enable on a registered, low-fanout net.

> Companion paper: *"A 600+ MHz, O(1)-BRAM Multi-Filter 3×3 Convolution Engine Using Hard DSP48E2 Cascades and Grouped Pipelining"* — G. P. Keerthivarman. (arXiv / journal link: _TBD_)

---

## Highlights

| Metric (M = 32, SIZE = 224, post-route, out-of-context) | Value |
|---|---|
| Fmax (implied, 1.650 ns constraint, WNS +0.005 ns) | 607.9 MHz |
| Effective throughput | 346.54 GOPS (1.20 GOPS/DSP) |
| DSPs / hard PCIN cascades | 288 / 192 (100 % of intra-lane accumulation) |
| LUTs / FFs | 2,854 / 7,365 (9.91 LUTs/DSP) |
| Line-buffer memory | 1.0 BRAM36 tile, independent of M |
| Streaming efficiency η | 98.97 % |
| Power (vectorless, typical corner) | 0.597 W dynamic / 1.192 W total |

All numbers are from Vivado 2025.2 on `xczu7ev-ffvc1156-2-e` in out-of-context mode. See [Results](#results) for the
full scaling table and [Limitations](#limitations) for what these numbers do and do not include.

## Architecture

```mermaid
flowchart LR
    FSM[6-state FSM<br/>+ counters] --> LB
    DIN[data_in] --> LB
    subgraph LB[Shared line buffer]
        L1[u_lb1] --> R[lb1_to_lb2_r] --> L2[u_lb2]
    end
    LB --> B0[Stage B0<br/>broadcast regs]
    B0 --> B1[Stage B1<br/>ceil M/4 group regs]
    B1 --> LANES[M x conv_lane<br/>9 x DSP48E2 each]
    LANES --> OUT[data_out per filter<br/>24-bit, optional ReLU]
```

**Top level (`convolver_array`).** A six-state FSM (`S_IDLE`, `S_LOAD_K`, `S_LOAD_R0`, `S_STREAM`, `S_FLUSH_ROW`, `S_DRAIN`)
loads 9·M weights serially, fills row 0, streams the remaining rows at one pixel per cycle, appends a zero-padded final row,
and drains the pipeline.

**Line buffer (`line_buffer`).** All M lanes share one buffer pair. Depths below `BRAM_THRESH` (128) infer SRLs; above it they
infer RAMB18E2. A single registered stage (`lb1_to_lb2_r`) separates the two BRAMs so no unregistered BRAM output feeds another
BRAM input at 600+ MHz; the second buffer is shortened to `SIZE-1`, so total delay stays exactly `SIZE`.

**Broadcast tree and enable splitting.** Pixels fan out through two register stages (B0, then one register per group of four
lanes), so no net reaches more than four lanes (36 DSPs). A combinational front-end enable and a registered back-end enable
(per group and per lane, kept apart with `equivalent_register_removal="no"`) let the engine stall with no bubbles while every DSP
clock-enable stays on a registered, local net.

**Compute lane (`conv_lane`).** One 3×3 filter = nine DSP48E2 slices (`pe`) arranged as three vertical three-DSP PCIN cascades with
0/+1/+2-cycle row skew. Column sums are latched, combined horizontally with CARRY8 adders, zero-gated at the left and right image
borders, optionally added to an incoming partial sum, and passed through an optional sign-bit ReLU.

**Processing element (`pe`).** One DSP48E2 with MREG and PREG enabled. Row 0 starts each column (`P = A×B`); rows 1–2 accumulate
through PCIN (`P = A×B + PCIN`).

## Results

Five configurations of the frozen RTL, `SIZE = 224`, `DATA_W = 8`, `ACC_W = 24`, `BRAM_THRESH = 128`,
`Tclk = 1.650 ns`.

| M | LUTs | FFs | BRAM36 | DSPs | WNS (ns) | Fmax (MHz) | Eff. GOPS | Dyn. / Total power (W) | GOPS/W (total) |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1  | 184   | 344   | 1.0 | 9   | +0.152 | 667.56 | 11.96  | 0.027 / 0.619 | 19.3  |
| 4  | 443   | 1,004 | 1.0 | 36  | +0.088 | 640.20 | 45.85  | 0.071 / 0.663 | 69.2  |
| 8  | 792   | 1,908 | 1.0 | 72  | +0.045 | 623.05 | 89.17  | 0.115 / 0.707 | 126.1 |
| 16 | 1,479 | 3,739 | 1.0 | 144 | +0.031 | 617.67 | 176.55 | 0.245 / 0.838 | 210.7 |
| 32 | 2,854 | 7,365 | 1.0 | 288 | +0.005 | 607.90 | 346.54 | 0.597 / 1.192 | 290.7 |

How to read these numbers:

- **Fmax** is `1 / (Tclk − WNS)` from a single run at a fixed 1.650 ns target. It shows timing closes at that target; it is not
  a measured maximum.
- **Power** is vectorless on-chip estimation at 606.06 MHz, not board measurement.
- **Effective GOPS** = η × peak, with 18 operations per 3×3 output (9 multiplies + 9 adds) and η from the latency model below.

## Throughput model

For one input channel producing an M-filter output plane of `SIZE × SIZE` with no external stalls:

```
N_cyc  = 9·M  +  SIZE  +  SIZE²  +  11
         weights  row-0    stream    drain
         load     fill     (+flush)

GOPS_peak = 18 · M · Fmax[MHz] / 1000
η         = SIZE² / N_cyc
GOPS_eff  = η · GOPS_peak
```

Example (`M = 32`, `SIZE = 224`): `N_cyc = 50,699`, `η = 98.97 %`, `GOPS_eff = 346.54`.
Because the weight load is not overlapped with streaming, η falls on small feature maps (for example 38.5 % at 14×14).

## Interface and parameters

| Parameter | Default | Meaning |
|---|---|---|
| `M` | – | Number of parallel output filters (nine DSPs each) |
| `SIZE` | – | Square feature-map dimension (compile-time) |
| `DATA_W` | 8 | Pixel / weight width (pixels unsigned, weights signed) |
| `ACC_W` | 24 | Output / partial-sum width |
| `BRAM_THRESH` | 128 | Depth at which the line buffer switches from SRL to BRAM |

Main control and data ports: `start`, `in_valid`, `acc_en`, `relu_en`, `data_in[7:0]`, per-filter `psum_in` / `data_out`,
and `valid`, `done`, `psum_rd_en`. Check the port list in `convolver_array.v` for exact names and widths.

**Operation sequence**

1. Pulse `start`; `acc_en` and `relu_en` are latched for the pass.
2. Shift in `9·M` weights serially through `data_in` (ordering: see the golden model in the testbench).
3. Stream the image row-major at one pixel per cycle. Deasserting `in_valid` stalls the whole pipeline with no bubbles and no change
   to the output stream.
4. Collect `data_out` when `valid` is high; `done` marks the end of the pass.
5. For multi-channel accumulation, set `acc_en` and supply the running partial sum on `psum_in`. `psum_rd_en` is asserted one cycle
   ahead so an external memory with one-cycle read latency can keep up.

Zero padding is implicit, so output size equals input size (`SIZE × SIZE`).

## Repository layout

```
rtl/        convolver_array.v  conv_lane.v  line_buffer.v  pe.v
tb/         testbenches and golden-model reference vectors
scripts/    Vivado implementation scripts
constraints/ clock constraint (1.650 ns)
results/    reports behind the tables above
docs/       figures and notes
```

_Adjust to match the actual tree._

## Quick start

**Simulation (Vivado XSim).** Add `rtl/*.v` and the testbench from `tb/`, set the top to the testbench, and run. The testbench
compares every output against the software golden reference.

**Implementation.** Example out-of-context flow (adapt paths and generics):

```tcl
read_verilog [glob rtl/*.v]
synth_design -top convolver_array -part xczu7ev-ffvc1156-2-e \
    -mode out_of_context -generic M=32 -generic SIZE=224
create_clock -name clk -period 1.650 [get_ports clk]
opt_design; place_design; route_design
report_timing_summary; report_utilization -hierarchical; report_power
```

Tested with Vivado 2025.2.

## Verification

The RTL is checked in Vivado XSim against a bit-exact software golden model, across multi-channel accumulation (`acc_en` 0/1),
fused ReLU (`relu_en` 0/1), and both continuous and intermittent (back-pressured) streaming across all FSM states. Every channel pass
matched with zero bit differences and identical active-cycle counts. Verification is RTL-level; there is no gate-level or on-board test yet.

## Limitations

- Dense, stride-1, zero-padded 3×3 convolution only. 1×1 and stride-2 are not native.
- `SIZE` is a compile-time parameter; one bitstream handles one feature-map width.
- One input channel per pass. Partial sums are supplied from and returned to external memory, which is **not part of this repository**:
  the numbers above are for the engine alone, not a full accelerator.
- The 24-bit partial sum can overflow in the worst case for layers with many input channels; no saturation or requantization is included.
- Weights are loaded serially and not double-buffered, so small feature maps pay the full 9·M-cycle load.
- Results are out-of-context with vectorless power. They are not comparable one-to-one with full-system designs or board measurements.

## Roadmap

- [ ] Double-buffered weight reload through DSP48E2 B1/B2 (instantiated primitives) to remove the weight-load overhead
- [ ] Packed single-RAMB18 line buffer with a runtime-programmable width
- [ ] Input-channel accumulation inside the DSP cascade to cut partial-sum traffic
- [ ] Two-pixel INT8 packing per DSP
- [ ] Constraint sweep for true Fmax, SAIF-based power, and an on-board demonstration layer

## Related work

This design builds on the idea of mapping a 3×3 convolution to a chain of DSP slices with hard cascades, and is not the first to do
so. Closest prior work:

- A. Samajdar, T. Garg, T. Krishna, N. Kapre, "Scaling the Cascades: Interconnect-Aware FPGA Implementation of Machine Learning
  Problems," FPL 2019 — nine-DSP 3×3 convolution block at ~650 MHz.
- L. C. Chan et al., "RapidLayout: Fast Hard Block Placement of FPGA-Optimized Systolic Arrays using Evolutionary Search,"
  arXiv:2002.06998.
- X. Liu et al., "WinoCNN," ASAP 2021; AMD/Xilinx DPUCZDX8G Product Guide (PG338); UltraScale DSP Slice User Guide (UG579);
  Y. Fu et al., "Deep Learning with INT8 Optimization on Xilinx Devices," WP486.

What this repository focuses on: the stall-safe split-enable scheme, grouped broadcast, the registered dual-BRAM line buffer, and a
1–32 filter scaling study with a closed-form latency model.
