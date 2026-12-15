create_clock -name clk -period 1.550 [get_ports clk]

set_property HD.CLK_SRC BUFGCE_X0Y24 [get_ports clk]

# 3. Unlock 738 MHz RAMB18E2 FMAX_WF_NC on collision-free line buffer (SIZE >= 4)
set_property WRITE_MODE_A NO_CHANGE [get_cells -hier -filter {REF_NAME == RAMB18E2}]
set_property WRITE_MODE_B NO_CHANGE [get_cells -hier -filter {REF_NAME == RAMB18E2}]
set_property RDADDR_COLLISION_HWCONFIG PERFORMANCE [get_cells -hier -filter {REF_NAME == RAMB18E2}]