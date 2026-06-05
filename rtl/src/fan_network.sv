// SIGMA FAN (Forwarding Adder Network) — Multi-group Reduction
// lxxy / SIGMA Reproduce Project, 2026
//
//=========================================================
// Implements Algorithm 1 from the SIGMA paper: simultaneous
// accumulation of multiple variable-size dot-products
// (virtual neurons / VNs) in O(log₂k) pipeline stages.
//
// Algorithm: segmented parallel prefix scan (Hillis-Steele)
//   - head_flag[i] = 1 iff PE i starts a new group
//   - For each pipeline stage l (stride = 2^l):
//       if head_flag[i] == 0 and i >= stride:
//           val[i]  += val[i - stride]
//           flag[i] |= flag[i - stride]   (absorb segment start info)
//       else: pass through unchanged
//   - After LEVELS stages, val[i] = cumulative sum from the start
//     of PE i's group through PE i.
//   - Outputs are emitted at boundary positions (last PE of each group).
//
// Interface change vs. baseline: out_valid and out_data are now
// per-PE buses (K-wide) so the caller can extract each VN independently.
//   - out_valid[i] = 1 → PE i is the last of its group; out_data[i] holds
//                         the complete partial sum for that group.
//   - For single-group (uniform vec_id), only out_valid[K-1] fires.
//
// Latency: LEVELS = ceil(log₂K) pipeline stages (unchanged from baseline).
//=========================================================

module FANNetwork #(
    parameter int K           = 8,
    parameter int ACCUM_WIDTH = 32,
    parameter int LEVELS      = $clog2(K)
) (
    input  logic clk,
    input  logic rst_n,

    // k product inputs from PE array
    input  logic                    in_valid,
    input  logic [ACCUM_WIDTH-1:0]  in_data [K],

    // Per-PE group ID: PEs sharing the same vec_id accumulate together.
    input  logic [$clog2(K)-1:0]   vec_id  [K],

    // Forwarding control (kept for interface compatibility; routing is
    // now derived internally from vec_id comparisons).
    input  logic                    add_en    [K/2],
    input  logic                    bypass_en [K/2],

    // Output: one slot per PE position.
    // out_valid[i] = 1 when valid and PE i is the last of its group.
    // out_data[i]  = sum of all PEs in that group (from group start to i).
    output logic [K-1:0]            out_valid,
    output logic [ACCUM_WIDTH-1:0]  out_data [K]
);

    // ── Segment flags (combinatorial from vec_id) ───────────────────────────
    // head_flag[i]  : 1 iff position i starts a new segment
    // bound_flag[i] : 1 iff position i is the last of its segment
    logic head_flag  [K];
    logic bound_flag [K];

    always_comb begin
        for (int i = 0; i < K; i++) begin
            head_flag[i]  = (i == 0) ? 1'b1 : (vec_id[i] != vec_id[i-1]);
            bound_flag[i] = (i == K-1) ? 1'b1 : (vec_id[i] != vec_id[i+1]);
        end
    end

    // ── Pipeline registers ──────────────────────────────────────────────────
    // stage[0]        = combinatorial input (comb wiring)
    // stage[1..LEVELS]= registered segmented scan results
    logic [ACCUM_WIDTH-1:0] val_s   [LEVELS+1][K];
    logic                   hflag_s [LEVELS+1][K]; // head flag, propagates scan
    logic                   bflag_s [LEVELS+1][K]; // boundary flag, passes through
    logic                   valid_s [LEVELS+1];

    // Stage 0: latch inputs
    always_comb begin
        valid_s[0] = in_valid;
        for (int i = 0; i < K; i++) begin
            val_s[0][i]   = in_data[i];
            hflag_s[0][i] = head_flag[i];
            bflag_s[0][i] = bound_flag[i];
        end
    end

    // Stages 1..LEVELS: one Hillis-Steele scan step per stage
    // Stride for stage lv = 2^lv  (lv is the genvar, 0-indexed)
    genvar lv;
    generate
        for (lv = 0; lv < LEVELS; lv++) begin : GEN_STAGE
            localparam int STRIDE = 1 << lv;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    valid_s[lv+1] <= 1'b0;
                    for (int i = 0; i < K; i++) begin
                        val_s[lv+1][i]   <= '0;
                        hflag_s[lv+1][i] <= 1'b0;
                        bflag_s[lv+1][i] <= 1'b0;
                    end
                end else begin
                    valid_s[lv+1] <= valid_s[lv];
                    for (int i = 0; i < K; i++) begin
                        bflag_s[lv+1][i] <= bflag_s[lv][i]; // boundary flag just delays
                        if (i >= STRIDE && !hflag_s[lv][i]) begin
                            // Not a segment start: accumulate from i-STRIDE
                            val_s[lv+1][i]   <= val_s[lv][i] + val_s[lv][i - STRIDE];
                            hflag_s[lv+1][i] <= hflag_s[lv][i] | hflag_s[lv][i - STRIDE];
                        end else begin
                            // Segment start or out-of-range: pass through
                            val_s[lv+1][i]   <= val_s[lv][i];
                            hflag_s[lv+1][i] <= hflag_s[lv][i];
                        end
                    end
                end
            end
        end
    endgenerate

    // ── Output ──────────────────────────────────────────────────────────────
    always_comb begin
        for (int i = 0; i < K; i++) begin
            out_valid[i] = valid_s[LEVELS] & bflag_s[LEVELS][i];
            out_data[i]  = val_s[LEVELS][i];
        end
    end

endmodule
