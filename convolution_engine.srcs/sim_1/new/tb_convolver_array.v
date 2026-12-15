`timescale 1ns / 1ps
module tb_convolver_array;
    localparam integer M        = 5;   // Intentionally not a multiple of 4
    localparam integer MAX_SIZE = 1024;
    localparam integer W_PAR    = 4;
    localparam integer ACC_W    = 24;
    localparam integer ADDR_W   = $clog2(MAX_SIZE);
    localparam integer NUM_WB   = (M + W_PAR - 1) / W_PAR;

    reg                     clk = 1'b0;
    reg                     reset = 1'b1;
    reg                     start = 1'b0;
    reg  [ADDR_W-1:0]       size_m1 = 0;
    reg                     acc_en = 1'b0;
    reg                     relu_en = 1'b0;
    reg                     w_swap_on_start = 1'b0;
    reg                     in_valid = 1'b0;
    reg  [7:0]              data_in = 8'd0;
    reg                     w_valid = 1'b0;
    reg  [W_PAR*8-1:0]      w_data_in = 0;
    wire                    w_load_done;
    wire                    w_swap_done;
    reg  [M*ACC_W-1:0]      psum_in = 0;
    wire                    psum_rd_en;
    wire [M*ACC_W-1:0]      data_out;
    wire                    valid;
    wire                    done;

    always #0.825 clk = ~clk; // 606.06 MHz

    convolver_array #(
        .M        (M),
        .MAX_SIZE (MAX_SIZE),
        .W_PAR    (W_PAR),
        .ACC_W    (ACC_W),
        .SATURATE (1)
    ) dut (
        .clk             (clk),
        .reset           (reset),
        .start           (start),
        .size_m1         (size_m1),
        .acc_en          (acc_en),
        .relu_en         (relu_en),
        .w_swap_on_start (w_swap_on_start),
        .in_valid        (in_valid),
        .data_in         (data_in),
        .w_valid         (w_valid),
        .w_data_in       (w_data_in),
        .w_load_done     (w_load_done),
        .w_swap_done     (w_swap_done),
        .psum_in         (psum_in),
        .psum_rd_en      (psum_rd_en),
        .data_out        (data_out),
        .valid           (valid),
        .done            (done)
    );

    // Storage for golden verification (up to 32x32 in TB)
    reg [7:0]               img_buf    [0:1023];
    reg signed [7:0]        ker_active [0:M-1][0:2][0:2];
    reg signed [7:0]        ker_next   [0:M-1][0:2][0:2];
    reg signed [ACC_W-1:0]  psum_mem   [0:1023][0:M-1];
    reg signed [ACC_W-1:0]  gold_out   [0:1023][0:M-1];

    integer psum_rd_ptr;
    integer out_cnt;
    integer total_errors = 0;

    // 1-cycle-latency external psum BRAM behavioral model
    integer pm;
    always @(posedge clk) begin
        if (reset || start) begin
            psum_rd_ptr <= 0;
            psum_in     <= 0;
        end else if (psum_rd_en) begin
            for (pm = 0; pm < M; pm = pm + 1)
                psum_in[pm*ACC_W +: ACC_W] <= psum_mem[psum_rd_ptr][pm];
            psum_rd_ptr <= psum_rd_ptr + 1;
        end
    end

    // Shift-order helper: tap 0..8 -> (kr, kc) matching PE8..PE0 B1 chain
    task automatic get_tap_rc(input integer tap, output integer kr, output integer kc);
        begin
            kc = 2 - (tap / 3);
            kr = 2 - (tap % 3);
        end
    endtask

    // Load ker_next into DSP48E2 B1 shadow (can run standalone OR in fork/join)
    task automatic load_weights_b1;
        integer b, tap, s, lane, kr, kc;
        reg [W_PAR*8-1:0] pack;
        begin
            for (b = 0; b < NUM_WB; b = b + 1) begin
                for (tap = 0; tap < 9; tap = tap + 1) begin
                    get_tap_rc(tap, kr, kc);
                    pack = 0;
                    for (s = 0; s < W_PAR; s = s + 1) begin
                        lane = b * W_PAR + s;
                        if (lane < M)
                            pack[s*8 +: 8] = ker_next[lane][kr][kc];
                    end
                    @(negedge clk);
                    w_valid   = 1'b1;
                    w_data_in = pack;
                end
            end
            @(negedge clk);
            w_valid   = 1'b0;
            w_data_in = 0;
            // Wait for 2-cycle pipeline completion pulse
            while (!w_load_done) @(posedge clk);
        end
    endtask

    // Compute bit-exact golden 3x3 UINT8*INT8 + saturating ACC_W + ReLU
    task automatic compute_golden(
        input integer sz,
        input reg     use_acc,
        input reg     use_relu
    );
        integer y, x, ky, kx, iy, ix, f;
        integer signed sum, wide, sat_max, sat_min;
        begin
            sat_max = (1 << (ACC_W - 1)) - 1;
            sat_min = -(1 << (ACC_W - 1));
            for (y = 0; y < sz; y = y + 1) begin
                for (x = 0; x < sz; x = x + 1) begin
                    for (f = 0; f < M; f = f + 1) begin
                        sum = 0;
                        for (ky = 0; ky < 3; ky = ky + 1) begin
                            for (kx = 0; kx < 3; kx = kx + 1) begin
                                iy = y + ky - 1;
                                ix = x + kx - 1;
                                if (iy >= 0 && iy < sz && ix >= 0 && ix < sz)
                                    sum = sum + $signed({1'b0, img_buf[iy*sz + ix]}) * ker_active[f][ky][kx];
                            end
                        end
                        wide = use_acc ? (sum + psum_mem[y*sz + x][f]) : sum;
                        if (wide > sat_max)      wide = sat_max;
                        else if (wide < sat_min) wide = sat_min;
                        if (use_relu && wide < 0) wide = 0;
                        gold_out[y*sz + x][f] = wide[ACC_W-1:0];
                    end
                end
            end
        end
    endtask

    // Stream one pass with optional random stalls & optional concurrent B1 reload
    task automatic run_pass(
        input integer sz,
        input reg     use_acc,
        input reg     use_relu,
        input reg     do_swap,
        input reg     enable_stalls,
        input reg     bg_load_next
    );
        integer pix, f, bg_started, stall_lfsr, errs_pass;
        reg signed [ACC_W-1:0] got;
        begin
            if (do_swap) begin
                for (f = 0; f < M; f = f + 1)
                    for (pix = 0; pix < 9; pix = pix + 1)
                        ker_active[f][pix/3][pix%3] = ker_next[f][pix/3][pix%3];
            end
            compute_golden(sz, use_acc, use_relu);

            // Pulse start
            @(negedge clk);
            size_m1         = sz - 1;
            acc_en          = use_acc;
            relu_en         = use_relu;
            w_swap_on_start = do_swap;
            start           = 1'b1;
            @(negedge clk);
            start           = 1'b0;

            pix        = 0;
            out_cnt    = 0;
            bg_started = 0;
            stall_lfsr = 32'hACE1_1234 ^ sz;
            errs_pass  = 0;

            fork
                // Thread 1: Drive pixels with optional pseudo-random stalls
                begin
                    while (pix < sz * sz) begin
                        @(negedge clk);
                        stall_lfsr = {stall_lfsr[30:0], stall_lfsr[31] ^ stall_lfsr[21] ^ stall_lfsr[1]};
                        if (!enable_stalls || (stall_lfsr[1:0] != 2'b00)) begin
                            in_valid = 1'b1;
                            data_in  = img_buf[pix];
                            pix      = pix + 1;
                        end else begin
                            in_valid = 1'b0;
                            data_in  = 8'hAA; // Junk during stall must be ignored
                        end
                    end
                    @(negedge clk);
                    in_valid = 1'b0;
                    data_in  = 8'd0;
                end

                // Thread 2: Background B1 reload immediately after w_swap_done!
                begin
                    if (bg_load_next) begin
                        if (do_swap) begin
                            while (!w_swap_done) @(posedge clk);
                            $display("[%0t] B1 free (w_swap_done) -> loading next pass weights in background!", $time);
                            // Populate new random weights in ker_next & shift into B1
                            for (f = 0; f < M; f = f + 1)
                                for (bg_started = 0; bg_started < 9; bg_started = bg_started + 1)
                                    ker_next[f][bg_started/3][bg_started%3] = ((f*7 + bg_started*13 + 5) % 255) - 127;
                            load_weights_b1();
                            $display("[%0t] Background B1 weight load finished while streaming!", $time);
                        end
                    end
                end

                // Thread 3: Check every output cycle bit-exact
                begin : check_loop
                    reg seen_done;
                    seen_done = 1'b0;
                    while (!seen_done) begin
                        @(posedge clk);
                        #0.1;
                        if (valid) begin
                            for (f = 0; f < M; f = f + 1) begin
                                got = data_out[f*ACC_W +: ACC_W];
                                if (got !== gold_out[out_cnt][f]) begin
                                    $display("ERROR sz=%0d idx=%0d lane=%0d got=%0d exp=%0d",
                                             sz, out_cnt, f, got, gold_out[out_cnt][f]);
                                    errs_pass = errs_pass + 1;
                                end
                            end
                            out_cnt = out_cnt + 1;
                        end
                        if (done) seen_done = 1'b1;
                    end
                end 
            join

            if (out_cnt != sz * sz) begin
                $display("ERROR sz=%0d: expected %0d outputs, got %0d", sz, sz*sz, out_cnt);
                errs_pass = errs_pass + 1;
            end
            total_errors = total_errors + errs_pass;
            $display("PASS COMPLETE (SIZE=%0d, acc=%0b, relu=%0b, swap=%0b, stall=%0b, bg_ld=%0b): %0d/%0d outputs, %0d errors",
                     sz, use_acc, use_relu, do_swap, enable_stalls, bg_load_next, out_cnt, sz*sz, errs_pass);
        end
    endtask

    integer idx, f, r, c;
    initial begin
        #120;
        reset = 1'b0;
        repeat (3) @(posedge clk);

        // Init Pass-1 weights & image
        for (f = 0; f < M; f = f + 1)
            for (r = 0; r < 3; r = r + 1)
                for (c = 0; c < 3; c = c + 1)
                    ker_next[f][r][c] = ((f*11 + r*5 + c*3) % 200) - 100;

        for (idx = 0; idx < 1024; idx = idx + 1) begin
            img_buf[idx] = (idx * 37 + 19) & 8'hFF;
            for (f = 0; f < M; f = f + 1)
                psum_mem[idx][f] = (idx * 101 - 5000) * (f + 1);
        end

        // 1. Preload Pass-1 weights into B1 & run SIZE=4 boundary test
        load_weights_b1();
        run_pass(4, 1'b0, 1'b0, 1'b1, 1'b0, 1'b0);

        // 2. Run SIZE=14 with random stalls AND load Pass-3 weights into B1 in background
        run_pass(14, 1'b0, 1'b0, 1'b1, 1'b1, 1'b1);

        // 3. Immediately run SIZE=7 with acc+ReLU using background-loaded B1 weights (0 load delay!)
        run_pass(7, 1'b1, 1'b1, 1'b1, 1'b1, 1'b0);

        // 4. Saturation stress test (SIZE=4, reuse weights, push psum near +SAT_MAX)
        for (idx = 0; idx < 16; idx = idx + 1) begin
            img_buf[idx] = 8'd255;
            for (f = 0; f < M; f = f + 1)
                psum_mem[idx][f] = 24'sd8388500; // Near +8,388,607
        end
        run_pass(4, 1'b1, 1'b0, 1'b0, 1'b0, 1'b0);

        if (total_errors == 0)
            $display("=== ALL 4 TESTS PASSED BIT-EXACT (0 ERRORS) ===");
        else
            $display("=== FAILED WITH %0d TOTAL ERRORS ===", total_errors);
        $finish;
    end
endmodule