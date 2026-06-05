// SIGMA Processing Element (PE)
// lxxy / SIGMA Reproduce Project, 2026
//
//=========================================================
// Single multiply-accumulate unit inside a Flex-DPE.
//
// Operation:
//   LOAD  : store stationary weight into stationary_reg
//   COMPUTE: multiply streaming activation × stationary_reg,
//            add product to psum register (output of FAN input)
//   CLEAR  : zero the psum register
//   READOUT: output the accumulated psum (writeback phase)
//
// The PE does NOT implement the FAN adder tree — it only
// produces a product_out that feeds upward to fan_network.
// Accumulation across folds happens in flex_dpe's fold counter.
//=========================================================

module PE #(
    parameter int DATA_WIDTH  = 16,
    parameter int ACCUM_WIDTH = 32
) (
    input  logic clk,
    input  logic rst_n,

    // Loading phase: stationary weight from SRAM
    input  logic                   load_en,
    input  logic signed [DATA_WIDTH-1:0]  load_data,

    // Streaming phase: activation value routed by Benes
    input  logic                   compute_en,
    input  logic signed [DATA_WIDTH-1:0]  stream_data,

    // Control
    input  logic                   clear_en,    // zero psum

    // Outputs
    output logic signed [ACCUM_WIDTH-1:0] product_out,   // current multiply result → to FAN
    output logic                          product_valid,  // product_out is valid this cycle
    output logic signed [ACCUM_WIDTH-1:0] psum_out        // accumulated sum (writeback)
);

    logic signed [DATA_WIDTH-1:0]  stationary_reg;
    logic signed [ACCUM_WIDTH-1:0] psum_reg;

    // --- Stationary register load
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)       stationary_reg <= '0;
        else if (load_en) stationary_reg <= load_data;
    end

    // --- Partial sum accumulation
    // product_out is combinatorial; registered accumulation happens in flex_dpe
    // (the FAN reduces k products first, then the fold accumulator adds them)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)        psum_reg <= '0;
        else if (clear_en) psum_reg <= '0;
        // psum accumulation driven externally from FAN output; PE only holds state
    end

    // Product: signed multiply, sign-extended to ACCUM_WIDTH
    assign product_out   = compute_en
                           ? (ACCUM_WIDTH)'(stationary_reg * stream_data)
                           : '0;
    assign product_valid = compute_en;
    assign psum_out      = psum_reg;

endmodule
