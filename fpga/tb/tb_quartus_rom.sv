// Compare all four ROMs against the .mem files, including between-edge holds.
// For the Quartus implementation, compile altera_mf.v and compile this design
// with +define+ALTERA_RESERVED_QIS. Run from fpga/tb.
`timescale 1ns/1ps

module tb_quartus_rom;
  import snn_params_pkg::*;

  logic clk = 0;
  always #5 clk = ~clk;
  logic [17:0] a1w;
  logic [7:0] a1b;
  logic [11:0] a2w;
  logic [3:0] a2b;
  wire [15:0] d1w, d2w;
  wire [31:0] d1b, d2b;
  logic [15:0] ref1w [0:L1_WEIGHT_DEPTH-1];
  logic [31:0] ref1b [0:L1_BIAS_DEPTH-1];
  logic [15:0] ref2w [0:L2_WEIGHT_DEPTH-1];
  logic [31:0] ref2b [0:L2_BIAS_DEPTH-1];
  logic [15:0] old1w, old2w;
  logic [31:0] old1b, old2b;

  sync_rom #(.WIDTH(16), .DEPTH(L1_WEIGHT_DEPTH), .ADDR_WIDTH(18),
    .INIT_FILE(L1_WEIGHT_FILE),
    .INIT_MIF("C:/Users/Sarim/Project1/fpga/mem/layer1_weights.mif"))
    r1w (.clk(clk), .addr(a1w), .data(d1w));
  sync_rom #(.WIDTH(32), .DEPTH(L1_BIAS_DEPTH), .ADDR_WIDTH(8),
    .INIT_FILE(L1_BIAS_FILE),
    .INIT_MIF("C:/Users/Sarim/Project1/fpga/mem/layer1_bias.mif"))
    r1b (.clk(clk), .addr(a1b), .data(d1b));
  sync_rom #(.WIDTH(16), .DEPTH(L2_WEIGHT_DEPTH), .ADDR_WIDTH(12),
    .INIT_FILE(L2_WEIGHT_FILE),
    .INIT_MIF("C:/Users/Sarim/Project1/fpga/mem/layer2_weights.mif"))
    r2w (.clk(clk), .addr(a2w), .data(d2w));
  sync_rom #(.WIDTH(32), .DEPTH(L2_BIAS_DEPTH), .ADDR_WIDTH(4),
    .INIT_FILE(L2_BIAS_FILE),
    .INIT_MIF("C:/Users/Sarim/Project1/fpga/mem/layer2_bias.mif"))
    r2b (.clk(clk), .addr(a2b), .data(d2b));

  initial begin
    $readmemh(L1_WEIGHT_FILE, ref1w);
    $readmemh(L1_BIAS_FILE, ref1b);
    $readmemh(L2_WEIGHT_FILE, ref2w);
    $readmemh(L2_BIAS_FILE, ref2b);
    a1w = 0; a1b = 0; a2w = 0; a2b = 0;
    for (int i = 0; i < L1_WEIGHT_DEPTH; i++) begin
      @(negedge clk);
      old1w = d1w; old1b = d1b; old2w = d2w; old2b = d2b;
      a1w = i;
      a1b = i % L1_BIAS_DEPTH;
      a2w = i % L2_WEIGHT_DEPTH;
      a2b = i % L2_BIAS_DEPTH;
      #1;
      if (d1w !== old1w || d1b !== old1b || d2w !== old2w || d2b !== old2b)
        $fatal(1, "ROM output changed before clock at address %0d", i);
      @(posedge clk); #1;
      if (d1w !== ref1w[a1w] || d1b !== ref1b[a1b] ||
          d2w !== ref2w[a2w] || d2b !== ref2b[a2b])
        $fatal(1, "ROM data mismatch at L1 weight address %0d", i);
    end
    $display("PASS: tb_quartus_rom: all addresses and one-clock holds");
    $finish;
  end
endmodule
