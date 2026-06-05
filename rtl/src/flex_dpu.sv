// SIGMA Flex-DPU (Flexible Dot Product Unit)
// lxxy / SIGMA Reproduce Project, 2026
//
//=========================================================
// N_DPE Flex-DPEs operating in lockstep:
//   - Loading  : all DPEs load the same PE index each cycle,
//                each DPE receives its own load_data slice.
//   - Streaming: same activation broadcast to all DPEs.
//   - Add/WB   : all DPEs drain and writeback in the same cycle.
//
// This lockstep property holds because all FlexDPE FSMs
// receive the same load_valid / stream_valid signals and
// therefore advance states together.
//
// Output: one ACCUM_WIDTH result per DPE, all valid in the
//         same cycle (out_valid mirrors DPE 0's signal).
//=========================================================

`include "sigma_defs.svh"

module FlexDPU #(
    parameter int N_DPE       = 4,
    parameter int K           = 8,
    parameter int DATA_WIDTH  = 16,
    parameter int ACCUM_WIDTH = 32,
    parameter int BENES_STAGES = 2*$clog2(K)+1,
    parameter int BENES_SW     = K/2,
    parameter int FAN_LEVELS   = $clog2(K),
    parameter int PIPE_DEPTH   = 1 + 1 + FAN_LEVELS
) (
    input  logic clk,
    input  logic rst_n,

    //----------------------------------------------------------
    // Loading (Phase 1)
    // K cycles: same pe_idx broadcast to all DPEs,
    //           each DPE gets its own stationary value.
    //----------------------------------------------------------
    input  logic                          load_valid,
    input  logic signed [DATA_WIDTH-1:0]  load_data [N_DPE],
    input  logic [$clog2(K)-1:0]          load_pe_idx,
    output logic                          load_ready,

    //----------------------------------------------------------
    // Streaming (Phase 2) — broadcast to all DPEs
    //----------------------------------------------------------
    input  logic                          stream_valid,
    input  logic signed [DATA_WIDTH-1:0]  stream_data,
    input  logic [K-1:0]                  stream_dest,
    input  logic [1:0]                    routing_cfg [BENES_STAGES][BENES_SW],
    output logic                          stream_ready,

    //----------------------------------------------------------
    // Output (Phase 4 WRITEBACK) — one result per DPE,
    // all valid in the same cycle.
    //----------------------------------------------------------
    output logic                          out_valid,
    output logic signed [ACCUM_WIDTH-1:0] out_data [N_DPE],

    //----------------------------------------------------------
    // Status
    //----------------------------------------------------------
    output logic [2:0] state_out,
    output logic       busy
);

    // Per-DPE internal wires
    logic                          dpe_load_ready   [N_DPE];
    logic                          dpe_stream_ready [N_DPE];
    logic                          dpe_out_valid    [N_DPE];
    logic signed [ACCUM_WIDTH-1:0] dpe_out_data     [N_DPE];
    logic signed [ACCUM_WIDTH-1:0] dpe_fold_out     [N_DPE];
    logic [2:0]                    dpe_state        [N_DPE];
    logic                          dpe_busy         [N_DPE];

    genvar d;
    generate
        for (d = 0; d < N_DPE; d++) begin : DPE_ARRAY
            FlexDPE #(
                .K          (K),
                .DATA_WIDTH (DATA_WIDTH),
                .ACCUM_WIDTH(ACCUM_WIDTH)
            ) u_dpe (
                .clk           (clk),
                .rst_n         (rst_n),
                .load_valid    (load_valid),
                .load_data     (load_data[d]),
                .load_pe_idx   (load_pe_idx),
                .load_ready    (dpe_load_ready[d]),
                .stream_valid  (stream_valid),
                .stream_data   (stream_data),
                .stream_dest   (stream_dest),
                .routing_cfg   (routing_cfg),
                .stream_ready  (dpe_stream_ready[d]),
                .out_valid     (dpe_out_valid[d]),
                .out_data      (dpe_out_data[d]),
                .fold_accum_in ('0),
                .fold_accum_out(dpe_fold_out[d]),
                .state_out     (dpe_state[d]),
                .busy          (dpe_busy[d])
            );

            assign out_data[d] = dpe_out_data[d];
        end
    endgenerate

    // All DPEs are lockstep — expose DPE 0's handshake signals
    assign load_ready   = dpe_load_ready[0];
    assign stream_ready = dpe_stream_ready[0];
    assign out_valid    = dpe_out_valid[0];
    assign state_out    = dpe_state[0];
    assign busy         = dpe_busy[0];

endmodule
