`timescale 1ns/1ps
// =============================================================
// Testbench: FANNetwork (multi-group Forwarding Adder Network)
// =============================================================
// Tests:
//   ── Single-group (uniform vec_id) ──────────────────────────
//   1. 1+2+3+4+5+6+7+8 = 36  (result at out_data[K-1])
//   2. All-zero inputs → 0
//   3. All-one inputs → K
//   4. Powers-of-2 inputs → 255
//   5. out_valid[K-1]=0 before first input (idle check)
//   ── Multi-group (varying vec_id) ────────────────────────────
//   6. 2 equal groups [0..3],[4..7]: sums=10,26 at positions 3,7
//   7. 4 groups of 2: sums=3,7,11,15 at positions 1,3,5,7
//   8. 3 unequal groups [0..2],[3..4],[5..7]: sums=6,9,21 at 2,4,7
//   9. 8 singletons: each PE is its own group, value=input
// =============================================================

module tb_fan_network;

    localparam int K           = 8;
    localparam int ACCUM_WIDTH = 32;
    localparam int FAN_LEVELS  = $clog2(K);   // 3 for K=8

    // ---------------------------------------------------------------
    // Clock / Reset
    // ---------------------------------------------------------------
    logic clk, rst_n;
    initial clk = 1'b0;
    always  #5 clk = ~clk;

    // ---------------------------------------------------------------
    // DUT Signals
    // ---------------------------------------------------------------
    logic                    in_valid;
    logic [ACCUM_WIDTH-1:0]  in_data [K];
    logic [$clog2(K)-1:0]    vec_id  [K];
    logic                    add_en    [K/2];
    logic                    bypass_en [K/2];

    logic [K-1:0]            out_valid;
    logic [ACCUM_WIDTH-1:0]  out_data [K];

    FANNetwork #(
        .K          (K),
        .ACCUM_WIDTH(ACCUM_WIDTH)
    ) dut (
        .clk      (clk),
        .rst_n    (rst_n),
        .in_valid (in_valid),
        .in_data  (in_data),
        .vec_id   (vec_id),
        .add_en   (add_en),
        .bypass_en(bypass_en),
        .out_valid(out_valid),
        .out_data (out_data)
    );

    // ---------------------------------------------------------------
    // Test utilities
    // ---------------------------------------------------------------
    int pass_cnt = 0, fail_cnt = 0;

    // Check a single output position
    task chk(input string name, int pos,
             input logic [ACCUM_WIDTH-1:0] got, exp);
        if (got === exp) begin
            $display("[PASS] %s [%0d]: got %0d", name, pos, got);
            pass_cnt++;
        end else begin
            $display("[FAIL] %s [%0d]: got %0d, expected %0d", name, pos, got, exp);
            fail_cnt++;
        end
    endtask

    // Check out_valid bit at a single position
    task chk_valid(input string name, int pos, input logic got, exp);
        if (got === exp) begin
            $display("[PASS] %s valid[%0d]=%0b", name, pos, got);
            pass_cnt++;
        end else begin
            $display("[FAIL] %s valid[%0d]: got %0b, expected %0b", name, pos, got, exp);
            fail_cnt++;
        end
    endtask

    task do_reset();
        rst_n    = 1'b0;
        in_valid = 1'b0;
        for (int i = 0; i < K;   i++) begin in_data[i] = '0; vec_id[i] = '0; end
        for (int i = 0; i < K/2; i++) begin add_en[i] = 1'b1; bypass_en[i] = 1'b0; end
        repeat(3) @(posedge clk);
        #1 rst_n = 1'b1;
        @(posedge clk);
    endtask

    // Drive inputs for one cycle then wait FAN_LEVELS cycles for output.
    // Returns with out_valid/out_data stable (#1 after last posedge).
    task drive_and_wait();
        @(posedge clk); #1;
        in_valid = 1'b1;
        @(posedge clk); #1;
        in_valid = 1'b0;
        repeat(FAN_LEVELS - 1) @(posedge clk);
        #1;
    endtask

    // ---------------------------------------------------------------
    // Test Sequence
    // ---------------------------------------------------------------
    initial begin
        $display("=== FANNetwork Testbench (K=%0d, LEVELS=%0d) ===", K, FAN_LEVELS);

        // ── Test 1: single group, 1+2+…+8 = 36 ──────────────────────
        do_reset();
        for (int i = 0; i < K; i++) begin in_data[i] = i + 1; vec_id[i] = '0; end
        drive_and_wait();
        chk("sum_1_to_8", K-1, out_data[K-1], 32'd36);
        chk_valid("sum_1_to_8", K-1, out_valid[K-1], 1'b1);

        // ── Test 2: all zeros ─────────────────────────────────────────
        do_reset(); repeat(2) @(posedge clk); #1;
        for (int i = 0; i < K; i++) begin in_data[i] = '0; vec_id[i] = '0; end
        drive_and_wait();
        chk("all_zeros", K-1, out_data[K-1], 32'd0);
        chk_valid("all_zeros", K-1, out_valid[K-1], 1'b1);

        // ── Test 3: all ones → K ─────────────────────────────────────
        do_reset(); repeat(2) @(posedge clk); #1;
        for (int i = 0; i < K; i++) begin in_data[i] = 32'd1; vec_id[i] = '0; end
        drive_and_wait();
        chk("all_ones", K-1, out_data[K-1], 32'(K));
        chk_valid("all_ones", K-1, out_valid[K-1], 1'b1);

        // ── Test 4: powers of 2 → 1+2+4+…+128 = 255 ─────────────────
        do_reset(); repeat(2) @(posedge clk); #1;
        for (int i = 0; i < K; i++) begin in_data[i] = 32'd1 << i; vec_id[i] = '0; end
        drive_and_wait();
        chk("powers_of_2", K-1, out_data[K-1], 32'd255);
        chk_valid("powers_of_2", K-1, out_valid[K-1], 1'b1);

        // ── Test 5: idle check — out_valid must be 0 after reset ─────
        do_reset(); repeat(2) @(posedge clk); #1;
        if (out_valid !== {K{1'b0}}) begin
            $display("[FAIL] out_valid should be 0 when idle (got %0b)", out_valid);
            fail_cnt++;
        end else begin
            $display("[PASS] out_valid=0 when idle after reset");
            pass_cnt++;
        end

        // ─────────────────────────────────────────────────────────────
        // Multi-group tests
        // ─────────────────────────────────────────────────────────────

        // ── Test 6: 2 groups of 4: [0..3]=10, [4..7]=26 ─────────────
        do_reset(); repeat(2) @(posedge clk); #1;
        for (int i = 0; i < K; i++) in_data[i] = i + 1;
        for (int i = 0; i < 4; i++) vec_id[i] = 3'd0;
        for (int i = 4; i < 8; i++) vec_id[i] = 3'd1;
        drive_and_wait();
        // Group 0: 1+2+3+4=10, last at pos 3
        chk("2grp_g0",  3, out_data[3], 32'd10);
        chk_valid("2grp_g0", 3, out_valid[3], 1'b1);
        // Group 1: 5+6+7+8=26, last at pos 7
        chk("2grp_g1",  7, out_data[7], 32'd26);
        chk_valid("2grp_g1", 7, out_valid[7], 1'b1);
        // Non-boundary positions must NOT be valid
        chk_valid("2grp_no_mid_valid", 0, out_valid[0], 1'b0);
        chk_valid("2grp_no_mid_valid", 4, out_valid[4], 1'b0);

        // ── Test 7: 4 groups of 2 ─────────────────────────────────────
        // vec_id=[0,0,1,1,2,2,3,3], inputs=[1..8]
        // Expected: pos1=3, pos3=7, pos5=11, pos7=15
        do_reset(); repeat(2) @(posedge clk); #1;
        for (int i = 0; i < K; i++) in_data[i] = i + 1;
        for (int i = 0; i < K; i++) vec_id[i] = i / 2;
        drive_and_wait();
        chk("4grp_g0", 1, out_data[1], 32'd3);
        chk_valid("4grp_g0", 1, out_valid[1], 1'b1);
        chk("4grp_g1", 3, out_data[3], 32'd7);
        chk_valid("4grp_g1", 3, out_valid[3], 1'b1);
        chk("4grp_g2", 5, out_data[5], 32'd11);
        chk_valid("4grp_g2", 5, out_valid[5], 1'b1);
        chk("4grp_g3", 7, out_data[7], 32'd15);
        chk_valid("4grp_g3", 7, out_valid[7], 1'b1);
        // Even-indexed positions (0,2,4,6) must not be valid
        chk_valid("4grp_no_even", 0, out_valid[0], 1'b0);
        chk_valid("4grp_no_even", 2, out_valid[2], 1'b0);

        // ── Test 8: unequal groups [0..2],[3..4],[5..7] ──────────────
        // vec_id=[0,0,0,1,1,2,2,2], inputs=[1..8]
        // Group 0: 1+2+3=6 at pos 2
        // Group 1: 4+5=9   at pos 4
        // Group 2: 6+7+8=21 at pos 7
        do_reset(); repeat(2) @(posedge clk); #1;
        for (int i = 0; i < K; i++) in_data[i] = i + 1;
        vec_id[0]=3'd0; vec_id[1]=3'd0; vec_id[2]=3'd0;
        vec_id[3]=3'd1; vec_id[4]=3'd1;
        vec_id[5]=3'd2; vec_id[6]=3'd2; vec_id[7]=3'd2;
        drive_and_wait();
        chk("unequal_g0", 2, out_data[2], 32'd6);
        chk_valid("unequal_g0", 2, out_valid[2], 1'b1);
        chk("unequal_g1", 4, out_data[4], 32'd9);
        chk_valid("unequal_g1", 4, out_valid[4], 1'b1);
        chk("unequal_g2", 7, out_data[7], 32'd21);
        chk_valid("unequal_g2", 7, out_valid[7], 1'b1);
        // pos 3,5,6 must not be valid
        chk_valid("unequal_no3", 3, out_valid[3], 1'b0);
        chk_valid("unequal_no5", 5, out_valid[5], 1'b0);

        // ── Test 9: 8 singletons (each PE its own group) ─────────────
        // vec_id=[0,1,2,3,4,5,6,7], inputs=[10,20,30,40,50,60,70,80]
        // Each out_data[i] == in_data[i], all out_valid[i]==1
        do_reset(); repeat(2) @(posedge clk); #1;
        for (int i = 0; i < K; i++) begin
            in_data[i] = (i + 1) * 10;
            vec_id[i]  = i;
        end
        drive_and_wait();
        for (int i = 0; i < K; i++) begin
            chk($sformatf("singleton_%0d",i), i, out_data[i], (i+1)*10);
            chk_valid($sformatf("singleton_v%0d",i), i, out_valid[i], 1'b1);
        end

        // ── Report ────────────────────────────────────────────────────
        $display("=================================");
        $display("FAN Tests: %0d passed, %0d failed", pass_cnt, fail_cnt);
        if (fail_cnt == 0) $display(">>> ALL PASS <<<");
        else               $display(">>> FAILURES DETECTED <<<");
        $display("=================================");
        #20 $finish;
    end

    initial begin
        #200_000;
        $display("[TB] TIMEOUT");
        $finish;
    end

endmodule
