// SIGMA Flex-DPE (Flexible Dot Product Engine)
// lxxy / SIGMA Reproduce Project, 2026
//
//=========================================================
// Top-level Flex-DPE: k PEs + Benes distribution + FAN reduction.
//
// Pipeline (paper Fig. 4, Table II):
//   Phase 1 LOADING   : unicast stationary values → PE buffers
//                        (bandwidth-limited, not overlapped)
//   Phase 2 STREAMING : each cycle: Benes routes stream_data →
//                        selected PEs multiply → FAN reduces
//                        (pipelined: Benes(1cy) + Multiply(1cy) + FAN(log2k cy))
//   Phase 3 ADD       : drain FAN pipeline = pipeline_depth - 1 cycles
//   Phase 4 WRITEBACK : output psum to SRAM (1 cycle)
//
// pipeline_depth = 1 (Benes) + 1 (multiply) + ceil(log2(k)) (FAN)
//
// Parameters:
//   K          : multipliers per DPE (paper: 64/128; default 8 for simulation)
//   DATA_WIDTH : activation/weight bit-width (16-bit)
//   ACCUM_WIDTH: accumulator width (32-bit)
//=========================================================

`include "sigma_defs.svh"

module FlexDPE #(
    parameter int K           = 8,
    parameter int DATA_WIDTH  = 16,
    parameter int ACCUM_WIDTH = 32,
    // Benes network stages = 2*log2(K)+1
    parameter int BENES_STAGES   = 2*$clog2(K)+1,
    parameter int BENES_SWITCHES = K/2,
    // FAN pipeline depth
    parameter int FAN_LEVELS  = $clog2(K),
    // Total pipeline depth
    parameter int PIPE_DEPTH  = 1 + 1 + FAN_LEVELS
) (
    input  logic clk,
    input  logic rst_n,

    //----------------------------------------------------------
    // Loading interface (Phase 1)
    // The Sparsity Controller sends one stationary value per cycle.
    //----------------------------------------------------------
    input  logic                          load_valid,
    input  logic signed [DATA_WIDTH-1:0]  load_data,
    input  logic [$clog2(K)-1:0]          load_pe_idx,   // which PE slot
    output logic                          load_ready,

    //----------------------------------------------------------
    // Streaming interface (Phase 2)
    // One activation value per cycle, routed by Benes.
    //----------------------------------------------------------
    input  logic                          stream_valid,
    input  logic signed [DATA_WIDTH-1:0]  stream_data,
    // dest_bitmap[i]=1 → PE i receives this streaming value
    input  logic [K-1:0]                  stream_dest,
    // Pre-computed Benes routing configuration for this streaming element
    input  logic [1:0]                    routing_cfg [BENES_STAGES][BENES_SWITCHES],
    output logic                          stream_ready,

    //----------------------------------------------------------
    // Output interface (Phase 4 WRITEBACK)
    //----------------------------------------------------------
    output logic                          out_valid,
    output logic signed [ACCUM_WIDTH-1:0] out_data,

    //----------------------------------------------------------
    // Fold accumulator: across multiple stationary folds the
    // top-level flex_dpu accumulates FAN outputs externally.
    // The fold_accum_in is the running sum; flex_dpe adds its
    // FAN output to it every time out_valid pulses.
    //----------------------------------------------------------
    input  logic signed [ACCUM_WIDTH-1:0] fold_accum_in,
    output logic signed [ACCUM_WIDTH-1:0] fold_accum_out,

    //----------------------------------------------------------
    // FSM status
    //----------------------------------------------------------
    output logic [2:0] state_out,
    output logic       busy
);

    //==========================================================
    // FSM
    //==========================================================
    logic [2:0] state, state_next;

    localparam logic [2:0]
        S_IDLE      = `IDLE,
        S_LOADING   = `LOADING,
        S_STREAMING = `STREAMING,
        S_ADD       = `ADD,
        S_WRITEBACK = `WRITEBACK;

    // Counters
    logic [$clog2(K)+1:0]   load_cnt;      // counts stationary values loaded
    logic [15:0]            drain_cnt;     // ADD phase drain counter (PIPE_DEPTH-1)
    logic                   loading_done;
    logic                   drain_done;

    assign loading_done = (load_cnt == K);
    assign drain_done   = (drain_cnt == (PIPE_DEPTH - 1));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) state <= S_IDLE;
        else        state <= state_next;
    end

    always_comb begin
        state_next = state;
        case (state)
            S_IDLE:      if (load_valid)              state_next = S_LOADING;
            S_LOADING:   if (loading_done)            state_next = S_STREAMING;
            S_STREAMING: if (!stream_valid)           state_next = S_ADD;
            S_ADD:       if (drain_done)              state_next = S_WRITEBACK;
            S_WRITEBACK:                              state_next = S_IDLE;
            default:                                  state_next = S_IDLE;
        endcase
    end

    assign load_ready   = (state == S_LOADING);
    assign stream_ready = (state == S_STREAMING);
    assign busy         = (state != S_IDLE);
    assign state_out    = state;

    // load_accept: true when we accept a stationary value this cycle.
    // Also fires on the IDLE→LOADING transition cycle so the first
    // load_valid pulse is not lost.
    logic load_accept;
    assign load_accept = load_valid && (state == S_LOADING || state == S_IDLE);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            load_cnt  <= '0;
            drain_cnt <= '0;
        end else begin
            case (state)
                S_IDLE: begin
                    drain_cnt <= '0;
                    // Count the first load on the IDLE→LOADING cycle
                    if (load_valid) load_cnt <= 1;
                    else            load_cnt <= '0;
                end
                S_LOADING:   if (load_valid)  load_cnt  <= load_cnt  + 1;
                S_STREAMING: drain_cnt <= '0;
                S_ADD:       if (!drain_done) drain_cnt <= drain_cnt + 1;
                default: ;
            endcase
        end
    end

    //==========================================================
    // PE array: k multipliers
    //==========================================================
    logic signed [DATA_WIDTH-1:0]   pe_stationary   [K];
    logic [DATA_WIDTH-1:0]           benes_out_data  [K];
    logic                            benes_out_valid [K];
    // Registered multiply stage: data and valid advance together so FAN sees aligned inputs.
    logic signed [ACCUM_WIDTH-1:0]   pe_product_reg  [K];

    // Stationary register load (also accepts the transition cycle from IDLE)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < K; i++) pe_stationary[i] <= '0;
        end else if (load_accept) begin
            pe_stationary[load_pe_idx] <= load_data;
        end
    end

    //==========================================================
    // Benes distribution network
    //==========================================================
    logic benes_in_valid;
    assign benes_in_valid = (state == S_STREAMING) && stream_valid;

    BenesNetwork #(
        .N         (K),
        .DATA_WIDTH(DATA_WIDTH)
    ) u_benes (
        .clk         (clk),
        .rst_n       (rst_n),
        .in_valid    (benes_in_valid),
        .in_data     (DATA_WIDTH'(stream_data)),
        .routing_cfg (routing_cfg),
        .out_data    (benes_out_data),
        .out_valid   (benes_out_valid)
    );

    //==========================================================
    // FAN reduction network
    //==========================================================
    logic                   fan_in_valid;
    logic [$clog2(K)-1:0]   vec_ids [K];
    logic                   add_en_arr    [K/2];
    logic                   bypass_en_arr [K/2];

    // All PEs in same group (single output col per DPE): uniform vec_id
    always_comb begin
        for (int i = 0; i < K; i++) vec_ids[i] = '0;
        for (int i = 0; i < K/2; i++) begin
            add_en_arr[i]    = 1'b1;
            bypass_en_arr[i] = 1'b0;
        end
    end

    // Multiply pipeline register: pe_product_reg and fan_in_valid advance together.
    logic any_pe_active;
    always_comb begin
        any_pe_active = 1'b0;
        for (int i = 0; i < K; i++) any_pe_active |= benes_out_valid[i];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fan_in_valid <= 1'b0;
            for (int i = 0; i < K; i++) pe_product_reg[i] <= '0;
        end else begin
            fan_in_valid <= any_pe_active;
            for (int i = 0; i < K; i++)
                pe_product_reg[i] <= benes_out_valid[i]
                                     ? (ACCUM_WIDTH)'(pe_stationary[i] * $signed(benes_out_data[i]))
                                     : '0;
        end
    end

    logic [K-1:0]              fan_out_valid;
    logic [ACCUM_WIDTH-1:0]  fan_out_data [K];

    FANNetwork #(
        .K          (K),
        .ACCUM_WIDTH(ACCUM_WIDTH)
    ) u_fan (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (fan_in_valid),
        .in_data   (pe_product_reg),
        .vec_id    (vec_ids),
        .add_en    (add_en_arr),
        .bypass_en (bypass_en_arr),
        .out_valid (fan_out_valid),
        .out_data  (fan_out_data)
        // out_valid[K-1] / out_data[K-1] carry the result for uniform vec_id mode
    );

    //==========================================================
    // Fold accumulator
    //==========================================================
    logic signed [ACCUM_WIDTH-1:0] psum_reg;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)          psum_reg <= '0;
        else if (state == S_IDLE) psum_reg <= '0;
        else if (fan_out_valid[K-1]) psum_reg <= psum_reg + $signed(fan_out_data[K-1]);
    end

    assign fold_accum_out = psum_reg + fold_accum_in;

    //==========================================================
    // Writeback output
    //==========================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out_data  <= '0;
        end else begin
            out_valid <= (state == S_WRITEBACK);
            out_data  <= (state == S_WRITEBACK) ? psum_reg : '0;
        end
    end

endmodule
