// SIGMA Benes Distribution Network
// lxxy / SIGMA Reproduce Project, 2026
//
//=========================================================
// Non-blocking N-input/output multicast network.
//
// Paper: 2·ceil(log₂N)+1 stages, N/2 2×2 switches per stage.
// Switch modes: PASS(00) / SWAP(01) / BC_UPPER(10) / BC_LOWER(11)
//
// Latency: 1 cycle (all stages combinatorial, output registered)
//
// The butterfly pairing for stage s with stride = schedule(s, N):
//   schedule(s) = N>>(s+1)   for s <  log2(N)   (descending)
//               = 1<<(s-log2N) for s >= log2(N) (ascending)
//   Switch sw connects ports:
//     p0 = floor(sw/stride)*2*stride + (sw mod stride)
//     p1 = p0 + stride
//
// Implementation: single always_comb with nested for-loops avoids
// multiple-driver issues that arise from generate-per-switch blocks.
//=========================================================

module BenesNetwork #(
    parameter int N          = 8,             // must be power-of-2
    parameter int DATA_WIDTH = 16,
    // Derived
    parameter int STAGES     = 2*$clog2(N)+1, // 7 for N=8
    parameter int N_SW       = N/2            // switches per stage
) (
    input  logic clk,
    input  logic rst_n,

    // Streaming input
    input  logic                  in_valid,
    input  logic [DATA_WIDTH-1:0] in_data,

    // Routing configuration precomputed by Sparsity Controller
    // routing_cfg[stage][switch] = {mode[1:0]}
    input  logic [1:0] routing_cfg [STAGES][N_SW],

    // PE-level output (registered, 1-cycle latency)
    output logic [DATA_WIDTH-1:0] out_data  [N],
    output logic                  out_valid [N]
);

    localparam int LOG2N = $clog2(N);

    // Internal pipeline: stage_d/v[0] = inputs, [STAGES] = registered outputs
    logic [DATA_WIDTH-1:0] stage_d [STAGES+1][N];
    logic                  stage_v [STAGES+1][N];

    //----------------------------------------------------------
    // Combinatorial butterfly stages (all in one always_comb)
    //----------------------------------------------------------
    always_comb begin : BENES_COMB
        // Stage 0: broadcast in_data to all ports
        for (int p = 0; p < N; p++) begin
            stage_d[0][p] = in_data;
            stage_v[0][p] = in_valid;
        end

        // Stages 1..STAGES
        for (int s = 0; s < STAGES; s++) begin
            // Default PASS for all ports in this stage
            for (int p = 0; p < N; p++) begin
                stage_d[s+1][p] = stage_d[s][p];
                stage_v[s+1][p] = stage_v[s][p];
            end

            // Apply each switch
            for (int sw = 0; sw < N_SW; sw++) begin
                // stride schedule: descending then ascending
                int stride;
                int p0, p1;
                if (s < LOG2N)
                    stride = N >> (s + 1);
                else
                    stride = 1 << (s - LOG2N);

                p0 = (sw / stride) * 2 * stride + (sw % stride);
                p1 = p0 + stride;

                case (routing_cfg[s][sw])
                    2'b01: begin // SWAP
                        stage_d[s+1][p0] = stage_d[s][p1];
                        stage_v[s+1][p0] = stage_v[s][p1];
                        stage_d[s+1][p1] = stage_d[s][p0];
                        stage_v[s+1][p1] = stage_v[s][p0];
                    end
                    2'b10: begin // BC_UPPER: broadcast p0 → both
                        stage_d[s+1][p1] = stage_d[s][p0];
                        stage_v[s+1][p1] = stage_v[s][p0];
                    end
                    2'b11: begin // BC_LOWER: broadcast p1 → both
                        stage_d[s+1][p0] = stage_d[s][p1];
                        stage_v[s+1][p0] = stage_v[s][p1];
                    end
                    default: ; // PASS: already applied above
                endcase
            end
        end
    end

    //----------------------------------------------------------
    // Register output for 1-cycle latency
    //----------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int p = 0; p < N; p++) begin
                out_data [p] <= '0;
                out_valid[p] <= 1'b0;
            end
        end else begin
            for (int p = 0; p < N; p++) begin
                out_data [p] <= stage_d[STAGES][p];
                out_valid[p] <= stage_v[STAGES][p];
            end
        end
    end

endmodule
