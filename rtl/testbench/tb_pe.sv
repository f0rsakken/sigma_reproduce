`timescale 1ns/1ps
// =============================================================
// Testbench: PE (Processing Element)
// =============================================================
// Tests:
//   1. Load stationary value and verify retention
//   2. Multiply streaming × stationary, check product_out
//   3. Multiple consecutive streaming values (pipeline behavior)
//   4. Reset clears stationary register
// =============================================================

module tb_pe;

    // ---------------------------------------------------------------
    // Clock / Reset
    // ---------------------------------------------------------------
    logic clk, rst_n;
    initial clk = 1'b0;
    always  #5 clk = ~clk;   // 100 MHz

    // ---------------------------------------------------------------
    // DUT Parameters
    // ---------------------------------------------------------------
    localparam int DATA_WIDTH  = 16;
    localparam int ACCUM_WIDTH = 32;

    // ---------------------------------------------------------------
    // DUT Signals
    // ---------------------------------------------------------------
    logic                           load_en;
    logic signed [DATA_WIDTH-1:0]   load_data;
    logic                           compute_en;
    logic signed [DATA_WIDTH-1:0]   stream_data;
    logic                           clear_en;
    logic signed [ACCUM_WIDTH-1:0]  product_out;
    logic                           product_valid;
    logic signed [ACCUM_WIDTH-1:0]  psum_out;

    PE #(
        .DATA_WIDTH (DATA_WIDTH),
        .ACCUM_WIDTH(ACCUM_WIDTH)
    ) dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .load_en      (load_en),
        .load_data    (load_data),
        .compute_en   (compute_en),
        .stream_data  (stream_data),
        .clear_en     (clear_en),
        .product_out  (product_out),
        .product_valid(product_valid),
        .psum_out     (psum_out)
    );

    // ---------------------------------------------------------------
    // Test utilities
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

    task reset();
        rst_n      = 1'b0;
        load_en    = 1'b0;
        load_data  = '0;
        compute_en = 1'b0;
        stream_data= '0;
        clear_en   = 1'b0;
        repeat(3) @(posedge clk);
        #1 rst_n = 1'b1;
        @(posedge clk);
    endtask

    // ---------------------------------------------------------------
    // Test Sequence
    // ---------------------------------------------------------------
    initial begin
        $display("=== PE Testbench ===");

        reset();

        // ── Test 1: Load stationary value ──────────────────────────
        @(posedge clk);
        #1 load_en = 1'b1; load_data = 16'sd5;
        @(posedge clk); #1 load_en = 1'b0;

        // ── Test 2: Multiply streaming × stationary (5 × 3 = 15) ──
        #1 compute_en = 1'b1; stream_data = 16'sd3;
        @(posedge clk); #1;
        check("product_5x3", product_out, 32'sd15);
        compute_en = 1'b0;

        // ── Test 3: Negative values (-7 × 4 = -28) ─────────────────
        #1 load_en = 1'b1; load_data = -16'sd7;
        @(posedge clk); #1 load_en = 1'b0;
        compute_en = 1'b1; stream_data = 16'sd4;
        @(posedge clk); #1;
        check("product_-7x4", product_out, -32'sd28);
        compute_en = 1'b0;

        // ── Test 4: Zero stream → zero product ──────────────────────
        #1 compute_en = 1'b1; stream_data = 16'sd0;
        @(posedge clk); #1;
        check("product_zero_stream", product_out, 32'sd0);
        compute_en = 1'b0;

        // ── Test 5: product_valid tracks compute_en ─────────────────
        #1 compute_en = 1'b1; stream_data = 16'sd1;
        @(posedge clk); #1;
        if (product_valid !== 1'b1) begin
            $display("[FAIL] product_valid should be 1 when compute_en=1");
            fail_cnt++;
        end else begin
            $display("[PASS] product_valid=1 during compute");
            pass_cnt++;
        end
        compute_en = 1'b0;
        @(posedge clk); #1;
        if (product_valid !== 1'b0) begin
            $display("[FAIL] product_valid should be 0 when compute_en=0");
            fail_cnt++;
        end else begin
            $display("[PASS] product_valid=0 when idle");
            pass_cnt++;
        end

        // ── Test 6: Reset clears state ───────────────────────────────
        reset();
        compute_en = 1'b1; stream_data = 16'sd10;
        @(posedge clk); #1;
        check("product_after_reset", product_out, 32'sd0);  // stationary=0 after reset
        compute_en = 1'b0;

        // ── Report ───────────────────────────────────────────────────
        $display("=================================");
        $display("PE Tests: %0d passed, %0d failed", pass_cnt, fail_cnt);
        if (fail_cnt == 0) $display(">>> ALL PASS <<<");
        else               $display(">>> FAILURES DETECTED <<<");
        $display("=================================");
        #20 $finish;
    end

    // Watchdog
    initial begin
        #10_000;
        $display("[TB] TIMEOUT");
        $finish;
    end

endmodule
