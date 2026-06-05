
`ifndef __SIGMA_DEFS_SVH__
`define __SIGMA_DEFS_SVH__

`define SD #0.6

//=========================================================
// SIGMA Hardware Parameters (paper defaults)
//=========================================================
`define DPE_SIZE     8    // k: multipliers per Flex-DPE (paper: 64/128; use 8 for sim)
`define DATA_WIDTH   16   // activation/weight bit-width (BF16 represented as INT16)
`define ACCUM_WIDTH  32   // accumulator bit-width
`define MAX_DPES     4    // Flex-DPEs in this Flex-DPU instance (paper: 128)

// Benes switch modes
`define BENES_PASS      2'b00
`define BENES_SWAP      2'b01
`define BENES_BC_UPPER  2'b10  // broadcast upper input to both outputs
`define BENES_BC_LOWER  2'b11  // broadcast lower input to both outputs

// Flex-DPE FSM states
`define IDLE       3'd0
`define LOADING    3'd1
`define STREAMING  3'd2
`define ADD        3'd3
`define WRITEBACK  3'd4

`endif  // __SIGMA_DEFS_SVH__
