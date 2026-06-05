`timescale 1ns/1ps
// FlexDPE large-parameter testbench: K=64, N_STREAM=128
// Mirrors the paper's default DPE size.
// Expected timing:
//   LOADING   = 64 cycles  (K stationary values)
//   STREAMING = 128 cycles (N_STREAM activations)
//   ADD drain = 7 cycles   (PIPE_DEPTH-1, FAN_LEVELS=6 for K=64)
//   WRITEBACK = 1 cycle
//   per test  ≈ 205 cycles × 10 ns = ~2 µs

`include "sigma_defs.svh"

module tb_flex_dpe_large;

    localparam int K            = 64;
    localparam int DATA_WIDTH   = 16;
    localparam int ACCUM_WIDTH  = 32;
    localparam int BENES_STAGES = 2*$clog2(K)+1;   // 13
    localparam int BENES_SW     = K/2;              // 32
    localparam int FAN_LEVELS   = $clog2(K);        // 6
    localparam int PIPE_DEPTH   = 1 + 1 + FAN_LEVELS; // 8

    localparam int N_STREAM     = 128;

    logic clk, rst_n;
    initial clk = 1'b0;
    always  #5 clk = ~clk;   // 10 ns period = 100 MHz

    logic                          load_valid;
    logic signed [DATA_WIDTH-1:0]  load_data;
    logic [$clog2(K)-1:0]          load_pe_idx;
    logic                          busy;
    logic                          out_valid;
    logic signed [ACCUM_WIDTH-1:0] out_data;
    logic                          stream_valid;
    logic signed [DATA_WIDTH-1:0]  stream_data;
    logic [K-1:0]                  stream_dest;
    logic                          stream_ready;
    logic signed [ACCUM_WIDTH-1:0] fold_accum_in;
    logic signed [ACCUM_WIDTH-1:0] fold_accum_out;
    logic [2:0]                    state_out;
    logic [1:0]                    routing_cfg [BENES_STAGES][BENES_SW];

    FlexDPE #(
        .K          (K),
        .DATA_WIDTH (DATA_WIDTH),
        .ACCUM_WIDTH(ACCUM_WIDTH)
    ) dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .load_valid   (load_valid),
        .load_data    (load_data),
        .load_pe_idx  (load_pe_idx),
        .busy         (busy),
        .stream_valid (stream_valid),
        .stream_data  (stream_data),
        .stream_dest  (stream_dest),
        .stream_ready (stream_ready),
        .routing_cfg  (routing_cfg),
        .out_valid    (out_valid),
        .out_data     (out_data),
        .fold_accum_in(fold_accum_in),
        .fold_accum_out(fold_accum_out),
        .state_out    (state_out)
    );

    int pass_cnt = 0, fail_cnt = 0;

    task set_benes_pass();
        for (int s = 0; s < BENES_STAGES; s++)
            for (int sw = 0; sw < BENES_SW; sw++)
                routing_cfg[s][sw] = 2'b00;  // PASS — broadcast via dest mask
    endtask

    task do_reset();
        rst_n        = 1'b0;
        load_valid   = 1'b0;
        load_data    = '0;
        load_pe_idx  = '0;
        stream_valid = 1'b0;
        stream_data  = '0;
        stream_dest  = '0;
        fold_accum_in= '0;
        set_benes_pass();
        repeat(4) @(posedge clk);
        #1 rst_n = 1'b1;
        @(posedge clk);
    endtask

    task load_stationary(input logic signed [DATA_WIDTH-1:0] vals [K]);
        @(posedge clk); #1;
        for (int i = 0; i < K; i++) begin
            load_valid  = 1'b1;
            load_data   = vals[i];
            load_pe_idx = i[$clog2(K)-1:0];
            @(posedge clk); #1;
        end
        load_valid = 1'b0;
    endtask

    task stream_activations(input logic signed [DATA_WIDTH-1:0] acts [N_STREAM]);
        wait(stream_ready); #1;
        stream_dest = {K{1'b1}};  // broadcast to all K PEs
        for (int i = 0; i < N_STREAM; i++) begin
            stream_valid = 1'b1;
            stream_data  = acts[i];
            @(posedge clk); #1;
        end
        stream_valid = 1'b0;
    endtask

    task wait_output(output logic signed [ACCUM_WIDTH-1:0] result);
        wait(out_valid); #1;
        result = out_data;
    endtask

    task check(input string label,
               input logic signed [ACCUM_WIDTH-1:0] got, exp);
        if (got === exp) begin
            $display("[PASS] %s: got %0d", label, got);
            pass_cnt++;
        end else begin
            $display("[FAIL] %s: got %0d, expected %0d", label, got, exp);
            fail_cnt++;
        end
    endtask

    // Golden: all-broadcast → output = (Σ stat[k]) × (Σ acts[m])
    function automatic logic signed [ACCUM_WIDTH-1:0] golden(
        input logic signed [DATA_WIDTH-1:0] s [K],
        input logic signed [DATA_WIDTH-1:0] a [N_STREAM]
    );
        logic signed [ACCUM_WIDTH-1:0] ss, as_;
        ss = '0; as_ = '0;
        for (int k = 0; k < K;        k++) ss  += s[k];
        for (int m = 0; m < N_STREAM; m++) as_ += a[m];
        return ss * as_;
    endfunction

    // Test data
    logic signed [DATA_WIDTH-1:0] stat_ones [K];
    logic signed [DATA_WIDTH-1:0] stat_arb  [K];   // values 1..K
    logic signed [DATA_WIDTH-1:0] acts_ones [N_STREAM];
    logic signed [DATA_WIDTH-1:0] acts_ramp [N_STREAM]; // values 1..N_STREAM (small to avoid overflow)
    logic signed [ACCUM_WIDTH-1:0] result;

    initial begin
        for (int i = 0; i < K;        i++) stat_ones[i] = 16'sd1;
        for (int i = 0; i < K;        i++) stat_arb [i] = (i % 10) + 1;  // 1-10, repeating
        for (int i = 0; i < N_STREAM; i++) acts_ones[i] = 16'sd1;
        for (int i = 0; i < N_STREAM; i++) acts_ramp[i] = (i % 10) + 1;  // 1-10, repeating
    end

    initial begin
        $display("=== FlexDPE Large (K=%0d, N_STREAM=%0d) ===", K, N_STREAM);
        $display("    BENES_STAGES=%0d  FAN_LEVELS=%0d  PIPE_DEPTH=%0d",
                 BENES_STAGES, FAN_LEVELS, PIPE_DEPTH);
        $display("    Expected cycles/test: LOAD=%0d + STREAM=%0d + DRAIN=%0d + WB=1 = ~%0d",
                 K, N_STREAM, PIPE_DEPTH-1, K+N_STREAM+PIPE_DEPTH);

        do_reset();

        // Test 1: identity stat × all-1 acts
        // sum(stat)=K=64, sum(acts)=N_STREAM=128, expected=64*128=8192
        $display("-- Test 1: identity stat × all-1 acts --");
        $display("   expected = K*N_STREAM = %0d*%0d = %0d", K, N_STREAM, K*N_STREAM);
        fork
            load_stationary(stat_ones);
            begin stream_activations(acts_ones); wait_output(result); end
        join
        check("ones_dot", result, ACCUM_WIDTH'(golden(stat_ones, acts_ones)));

        do_reset();

        // Test 2: arbitrary stat × ramp acts
        // sum(stat_arb): 10 values 1-10 repeated 6.4× → 64 values
        // each block of 10: sum=55; 6 full blocks + 4 extra (1+2+3+4=10)
        // sum = 6*55 + 10 = 340
        // sum(acts_ramp): same pattern, 12 full blocks + 8 extra (1+..+8=36)
        // sum = 12*55 + 36 = 696
        // expected = 340 * 696 = 236,640
        $display("-- Test 2: arbitrary stat × ramp acts --");
        begin
            logic signed [ACCUM_WIDTH-1:0] exp_val;
            exp_val = ACCUM_WIDTH'(golden(stat_arb, acts_ramp));
            $display("   expected = %0d", exp_val);
            fork
                load_stationary(stat_arb);
                begin stream_activations(acts_ramp); wait_output(result); end
            join
            check("arb_dot", result, exp_val);
        end

        do_reset();

        // Test 3: two consecutive GEMMs — verify FSM resets correctly
        $display("-- Test 3: two consecutive GEMMs --");
        fork
            load_stationary(stat_ones);
            begin stream_activations(acts_ones); wait_output(result); end
        join
        check("gemm1", result, ACCUM_WIDTH'(golden(stat_ones, acts_ones)));
        do_reset();
        fork
            load_stationary(stat_arb);
            begin stream_activations(acts_ones); wait_output(result); end
        join
        check("gemm2", result, ACCUM_WIDTH'(golden(stat_arb, acts_ones)));

        $display("=================================");
        $display("FlexDPE Large Tests: %0d passed, %0d failed", pass_cnt, fail_cnt);
        if (fail_cnt == 0) $display(">>> ALL PASS <<<");
        else               $display(">>> FAILURES DETECTED <<<");
        $display("=================================");
        #50 $finish;
    end

    // FSDB waveform dump (enabled by +define+FSDB_DUMP via make fsdb)
`ifdef FSDB_DUMP
    initial begin
        $fsdbDumpfile("tb_flex_dpe_large.fsdb");
        $fsdbDumpvars(0, tb_flex_dpe_large);
        $fsdbDumpMDA();
    end
`endif

`ifdef VPD_DUMP
    initial begin
        $vcdpluson(0, tb_flex_dpe_large);
        $vcdplusmemon(0, tb_flex_dpe_large);
    end
`endif

    // Watchdog: K=64 + N_STREAM=128 + drain + 4 tests + margin
    initial begin
        #200_000;
        $display("[TB] TIMEOUT");
        $finish;
    end

endmodule
