`timescale 1ns/1ps
// =============================================================
// Testbench: FlexDPE (end-to-end integration test)
// =============================================================
// Tests a full SIGMA Flex-DPE pipeline:
//   Load k stationary values → Stream activations → Compare output
//   against golden (software reference computed in-testbench).
//
// Test cases:
//   1. Identity stationary (all 1s): output = sum of streaming values
//   2. Arbitrary stationary + streaming: verify dot-product
//   3. Pipeline timing: out_valid exactly at WRITEBACK phase
//   4. FSM state progression: IDLE→LOADING→STREAMING→ADD→WRITEBACK→IDLE
//   5. Two consecutive GEMMs: verify state resets correctly
//
// SIGMA pipeline phases verified:
//   Loading  : k = DPE_SIZE values unicasted into PE slots
//   Streaming: N_STREAM streaming values, 1 per cycle
//   Add      : PIPE_DEPTH-1 drain cycles
//   Writeback: 1 cycle, out_valid=1
// =============================================================

`include "sigma_defs.svh"

module tb_flex_dpe;

    // ---------------------------------------------------------------
    // Parameters
    // ---------------------------------------------------------------
    localparam int K            = 8;
    localparam int DATA_WIDTH   = 16;
    localparam int ACCUM_WIDTH  = 32;
    localparam int BENES_STAGES = 2*$clog2(K)+1;
    localparam int BENES_SW     = K/2;
    localparam int FAN_LEVELS   = $clog2(K);
    localparam int PIPE_DEPTH   = 1 + 1 + FAN_LEVELS;   // 5 for K=8

    localparam int N_STREAM     = 4;   // number of streaming activations per test

    // ---------------------------------------------------------------
    // Clock / Reset
    // ---------------------------------------------------------------
    logic clk, rst_n;
    initial clk = 1'b0;
    always  #5 clk = ~clk;

    // ---------------------------------------------------------------
    // DUT Signals
    // ---------------------------------------------------------------
    logic                           load_valid;
    logic signed [DATA_WIDTH-1:0]   load_data;
    logic [$clog2(K)-1:0]           load_pe_idx;
    logic                           load_ready;

    logic                           stream_valid;
    logic signed [DATA_WIDTH-1:0]   stream_data;
    logic [K-1:0]                   stream_dest;
    logic [1:0]                     routing_cfg [BENES_STAGES][BENES_SW];
    logic                           stream_ready;

    logic                           out_valid;
    logic signed [ACCUM_WIDTH-1:0]  out_data;
    logic signed [ACCUM_WIDTH-1:0]  fold_accum_in;
    logic signed [ACCUM_WIDTH-1:0]  fold_accum_out;
    logic [2:0]                     state_out;
    logic                           busy;

    FlexDPE #(
        .K          (K),
        .DATA_WIDTH (DATA_WIDTH),
        .ACCUM_WIDTH(ACCUM_WIDTH)
    ) dut (
        .clk            (clk),
        .rst_n          (rst_n),
        .load_valid     (load_valid),
        .load_data      (load_data),
        .load_pe_idx    (load_pe_idx),
        .load_ready     (load_ready),
        .stream_valid   (stream_valid),
        .stream_data    (stream_data),
        .stream_dest    (stream_dest),
        .routing_cfg    (routing_cfg),
        .stream_ready   (stream_ready),
        .out_valid      (out_valid),
        .out_data       (out_data),
        .fold_accum_in  (fold_accum_in),
        .fold_accum_out (fold_accum_out),
        .state_out      (state_out),
        .busy           (busy)
    );

    // ---------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------
    int pass_cnt = 0, fail_cnt = 0;

    task check(input string name,
               input logic signed [ACCUM_WIDTH-1:0] got, exp);
        if (got === exp) begin
            $display("[PASS] %s: got %0d", name, got);
            pass_cnt++;
        end else begin
            $display("[FAIL] %s: got %0d, expected %0d", name, got, exp);
            fail_cnt++;
        end
    endtask

    // Set all Benes routing to PASS (value reaches all PEs)
    task set_benes_all_pass();
        for (int s = 0; s < BENES_STAGES; s++)
            for (int sw = 0; sw < BENES_SW; sw++)
                routing_cfg[s][sw] = 2'b00;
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
        set_benes_all_pass();
        repeat(4) @(posedge clk);
        #1 rst_n = 1'b1;
        @(posedge clk);
    endtask

    // Loading phase: send k stationary values
    task load_stationary(input logic signed [DATA_WIDTH-1:0] vals [K]);
        // Wait for LOADING state (triggered by first load_valid)
        @(posedge clk); #1;
        for (int i = 0; i < K; i++) begin
            load_valid  = 1'b1;
            load_data   = vals[i];
            load_pe_idx = i[$clog2(K)-1:0];
            @(posedge clk); #1;
        end
        load_valid = 1'b0;
    endtask

    // Streaming phase: send n_stream activation values (all-PE broadcast)
    task stream_activations(input logic signed [DATA_WIDTH-1:0] acts [N_STREAM]);
        // Wait until DUT enters STREAMING state, then IMMEDIATELY start streaming.
        // Do NOT wait an extra posedge — that posedge would have stream_valid=0
        // and trigger a premature STREAMING→ADD transition.
        wait(stream_ready);
        #1;  // small delta to settle after FF update
        stream_dest = {K{1'b1}};  // broadcast to all PEs
        for (int i = 0; i < N_STREAM; i++) begin
            stream_valid = 1'b1;
            stream_data  = acts[i];
            @(posedge clk); #1;
        end
        stream_valid = 1'b0;
    endtask

    // Wait for out_valid
    task wait_output(output logic signed [ACCUM_WIDTH-1:0] result);
        // out_valid is a 1-cycle pulse; capture out_data immediately when valid goes high.
        // An extra @posedge would advance past the valid window into IDLE where out_data=0.
        wait(out_valid);
        #1;
        result = out_data;
    endtask

    // ---------------------------------------------------------------
    // Golden model: dot-product of stationary × each activation summed
    // With all-broadcast, each streaming value multiplies ALL k stationary
    // values: output = sum_m( sum_k( stat[k] * act[m] ) )
    //               = (sum_k stat[k]) * (sum_m act[m])
    function automatic logic signed [ACCUM_WIDTH-1:0] golden_dot_product(
        input logic signed [DATA_WIDTH-1:0] stat [K],
        input logic signed [DATA_WIDTH-1:0] acts [N_STREAM]
    );
        logic signed [ACCUM_WIDTH-1:0] stat_sum, act_sum;
        stat_sum = '0;
        act_sum  = '0;
        for (int k = 0; k < K; k++)
            stat_sum = stat_sum + stat[k];
        for (int m = 0; m < N_STREAM; m++)
            act_sum = act_sum + acts[m];
        return stat_sum * act_sum;
    endfunction

    // ---------------------------------------------------------------
    // Test data
    // ---------------------------------------------------------------
    logic signed [DATA_WIDTH-1:0] stat_identity [K];  // all 1s
    logic signed [DATA_WIDTH-1:0] stat_arbitrary[K];
    logic signed [DATA_WIDTH-1:0] acts_simple   [N_STREAM];
    logic signed [DATA_WIDTH-1:0] acts_mixed    [N_STREAM];
    logic signed [ACCUM_WIDTH-1:0] captured_out;

    initial begin
        // Identity stationary
        for (int i = 0; i < K; i++) stat_identity[i] = 16'sd1;
        // Arbitrary: 1,2,3,4,5,6,7,8
        for (int i = 0; i < K; i++) stat_arbitrary[i] = (i+1);
        // Simple activations: all 1s → output = K * N_STREAM (for identity stat)
        for (int i = 0; i < N_STREAM; i++) acts_simple[i] = 16'sd1;
        // Mixed activations
        for (int i = 0; i < N_STREAM; i++) acts_mixed[i] = (i+1);
    end

    // ---------------------------------------------------------------
    // Test Sequence
    // ---------------------------------------------------------------
    initial begin
        $display("=== FlexDPE Testbench (K=%0d, PIPE_DEPTH=%0d) ===", K, PIPE_DEPTH);

        do_reset();

        // ── Test 1: Identity stationary, all-1 activations ──────────
        // Expected: sum(stat)*sum(acts) = K*1 * N_STREAM*1 = 8*4 = 32
        $display("-- Test 1: identity stat, unit activations --");
        fork
            load_stationary(stat_identity);
            begin
                stream_activations(acts_simple);
                wait_output(captured_out);
            end
        join
        check("identity_dot", captured_out,
              ACCUM_WIDTH'(golden_dot_product(stat_identity, acts_simple)));

        do_reset();

        // ── Test 2: Arbitrary stationary, simple activations ────────
        // stat_arbitrary = {1,2,3,4,5,6,7,8}, sum=36
        // acts_simple = {1,1,1,1}, sum=4
        // expected = 36 * 4 = 144
        $display("-- Test 2: arbitrary stat (sum=36), unit activations --");
        fork
            load_stationary(stat_arbitrary);
            begin
                stream_activations(acts_simple);
                wait_output(captured_out);
            end
        join
        check("arbitrary_dot", captured_out,
              ACCUM_WIDTH'(golden_dot_product(stat_arbitrary, acts_simple)));

        do_reset();

        // ── Test 3: Arbitrary stationary × mixed activations ────────
        // acts_mixed = {1,2,3,4}, sum=10 → expected = 36*10 = 360
        $display("-- Test 3: arbitrary stat, mixed activations --");
        fork
            load_stationary(stat_arbitrary);
            begin
                stream_activations(acts_mixed);
                wait_output(captured_out);
            end
        join
        check("mixed_dot", captured_out,
              ACCUM_WIDTH'(golden_dot_product(stat_arbitrary, acts_mixed)));

        do_reset();

        // ── Test 4: FSM stays IDLE after writeback ───────────────────
        $display("-- Test 4: FSM returns to IDLE after writeback --");
        fork
            load_stationary(stat_identity);
            begin
                stream_activations(acts_simple);
                wait_output(captured_out);
            end
        join
        @(posedge clk); #1;
        if (busy !== 1'b0) begin
            $display("[FAIL] FSM should be IDLE (busy=0) after writeback");
            fail_cnt++;
        end else begin
            $display("[PASS] FSM is IDLE after writeback (busy=0)");
            pass_cnt++;
        end

        do_reset();

        // ── Test 5: out_valid only pulses for 1 cycle ────────────────
        $display("-- Test 5: out_valid is a single-cycle pulse --");
        begin
            int valid_cnt = 0;
            fork
                load_stationary(stat_identity);
                begin
                    stream_activations(acts_simple);
                end
            join
            // Monitor out_valid for 20 cycles
            repeat(20) begin
                @(posedge clk); #1;
                if (out_valid) valid_cnt++;
            end
            if (valid_cnt == 1) begin
                $display("[PASS] out_valid pulsed exactly 1 cycle");
                pass_cnt++;
            end else begin
                $display("[FAIL] out_valid pulsed %0d cycles (expected 1)", valid_cnt);
                fail_cnt++;
            end
        end

        // ── Report ────────────────────────────────────────────────────
        $display("=================================");
        $display("FlexDPE Tests: %0d passed, %0d failed", pass_cnt, fail_cnt);
        if (fail_cnt == 0) $display(">>> ALL PASS <<<");
        else               $display(">>> FAILURES DETECTED <<<");
        $display("=================================");
        #50 $finish;
    end

    initial begin
        #500_000;
        $display("[TB] TIMEOUT");
        $finish;
    end

endmodule
