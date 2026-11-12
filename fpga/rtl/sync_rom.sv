// Synchronous ROM: generic simulation model and Cyclone V synthesis primitive.
//
// Timing: address presented before clock edge N -> data valid after edge N
// (1-cycle registered read). `data` keeps its value until the next edge, even if
// `addr` changes in between, so a consumer must delay its other signals
// (pixel index, valid, ...) by one cycle to stay aligned with the data.
//
// Contents are raw bits; consumers interpret them with $signed(data).
// Simulation reads INIT_FILE with $readmemh; Quartus loads INIT_MIF.
module sync_rom #(
    parameter integer WIDTH      = 16,
    parameter integer DEPTH      = 256,
    parameter integer ADDR_WIDTH = $clog2(DEPTH),
    parameter INIT_FILE = "",
    parameter INIT_MIF = ""
) (
    input  logic                  clk,
    input  logic [ADDR_WIDTH-1:0] addr,
    output logic [WIDTH-1:0]      data
);

`ifdef ALTERA_RESERVED_QIS
  // Quartus 17 defines ALTERA_RESERVED_QIS. Use M10K blocks directly to avoid
  // elaborating the large initialized SystemVerilog array during synthesis.
  // Port A's address is clocked inside the RAM; registering q_a would add a cycle.
  altsyncram #(
      .operation_mode("ROM"),
      .intended_device_family("Cyclone V"),
      .ram_block_type("M10K"),
      .width_a(WIDTH),
      .widthad_a(ADDR_WIDTH),
      .numwords_a(DEPTH),
      .outdata_reg_a("UNREGISTERED"),
      .clock_enable_input_a("BYPASS"),
      .clock_enable_output_a("BYPASS"),
      .init_file(INIT_MIF),
      .lpm_type("altsyncram")
  ) u_rom (
      .clock0(clk),
      .address_a(addr),
      .q_a(data),
      .wren_a(1'b0),
      .rden_a(1'b1),
      .addressstall_a(1'b0),
      .clocken0(1'b1),
      .data_a({WIDTH{1'b0}})
  );
`else
  logic [WIDTH-1:0] mem [0:DEPTH-1];

  initial begin
    $readmemh(INIT_FILE, mem);
  end

  always_ff @(posedge clk) begin
    data <= mem[addr];
  end
`endif

endmodule
