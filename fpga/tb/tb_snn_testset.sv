// Full-test-set accuracy run of the SV model (snn_inference_core).
//
// For every MNIST test image: write the 784 raw pixels into the core through its pixel write
// port, pulse `start` once, wait for `done`, and record predicted_digit and the 10 spike counts.
// The SV model is NOT given any Python result: it computes the prediction on its own, and the
// testbench only compares it with the true label (accuracy) and, offline, with Python.
//
// Inputs  (generate with: py -m fpga.scripts.export_testset_vectors):
//   vectors/ts_pixels.mem   count*784 lines, 2 hex digits
//   vectors/ts_labels.mem   count lines, 1 hex digit
// Output:
//   ts_sv_results.txt       one line per image: "index label prediction c0 .. c9"
//   compare offline:        py -m fpga.scripts.compare_testset_results
//
// Plusargs (optional): +FIRST=<first image index>  +NIMG=<number of images>  +OUT=<file name>
//
// Run from fpga/tb.
//   ModelSim / Questa:
//     vlog -sv ../rtl/snn_params_pkg.sv ../rtl/sync_rom.sv ../rtl/pixel_buffer.sv ../rtl/l1_mac.sv \
//              ../rtl/l1_neuron_engine.sv ../rtl/cur1_ram.sv ../rtl/l1_current_sweep.sv ../rtl/mem1_ram.sv \
//              ../rtl/decay_19_20.sv ../rtl/lif_core.sv ../rtl/l1_lif_sweep.sv ../rtl/l2_acc.sv \
//              ../rtl/l2_current_engine.sv ../rtl/l2_lif_sweep.sv ../rtl/output_spike_counters.sv \
//              ../rtl/argmax10.sv ../rtl/snn_inference_controller.sv ../rtl/snn_inference_core.sv \
//              tb_snn_testset.sv
//     vsim -c work.tb_snn_testset +NIMG=200 -do "run -all; quit -f"
//     (ModelSim is slow for 10,000 images: about 2.8 billion clock cycles. Use +NIMG for a subset,
//      or split the run with +FIRST / +NIMG / +OUT into several simulations.)
//   With the free Verilator simulator (fast, used for the full 10,000-image run):
//     $ verilator --binary --timing -Wno-fatal -O3 --top-module tb_snn_testset <same file list>
//     $ ./obj_dir/Vtb_snn_testset +FIRST=0 +NIMG=10000
`timescale 1ns/1ps

module tb_snn_testset;
  import snn_params_pkg::*;

  localparam int MAX_IMG = 10000;

  logic clk = 1'b0;
  always #5 clk = ~clk;

  logic        rst;
  logic        pixel_we;
  logic [9:0]  pixel_waddr;
  logic [7:0]  pixel_wdata;
  logic        start;
  logic        busy, done;
  logic [3:0]  predicted_digit;
  logic [SPIKE_COUNT_WIDTH-1:0] counts [0:OUTPUT_SIZE-1];

  snn_inference_core dut (
      .clk(clk), .rst(rst),
      .pixel_we(pixel_we), .pixel_waddr(pixel_waddr), .pixel_wdata(pixel_wdata),
      .start(start), .busy(busy), .done(done),
      .predicted_digit(predicted_digit), .counts(counts));

  logic [7:0] pix   [0:MAX_IMG*INPUT_SIZE-1];
  logic [3:0] label [0:MAX_IMG-1];

  int first_img, n_img, img, p, k, fd, correct, cycles, wait_cycles;
  string out_name, line;

  initial begin
    if (!$value$plusargs("FIRST=%d", first_img)) first_img = 0;
    if (!$value$plusargs("NIMG=%d", n_img))      n_img     = MAX_IMG;
    if (!$value$plusargs("OUT=%s", out_name))    out_name  = "ts_sv_results.txt";
    if (first_img + n_img > MAX_IMG) n_img = MAX_IMG - first_img;

    $readmemh("vectors/ts_pixels.mem", pix);
    $readmemh("vectors/ts_labels.mem", label);
    fd = $fopen(out_name, "w");
    if (fd == 0) begin
      $display("ERROR: cannot open %s", out_name);
      $finish;
    end

    rst = 1'b1; pixel_we = 1'b0; pixel_waddr = '0; pixel_wdata = '0; start = 1'b0;
    repeat (4) @(posedge clk);
    #1 rst = 1'b0;

    correct = 0;
    for (img = first_img; img < first_img + n_img; img++) begin
      // 1. load the image: the same raw bytes Python receives (pixel / 255 is undone by rint(x*255))
      for (p = 0; p < INPUT_SIZE; p++) begin
        @(posedge clk); #1;
        pixel_we    = 1'b1;
        pixel_waddr = 10'(p);
        pixel_wdata = pix[img*INPUT_SIZE + p];
      end
      @(posedge clk); #1 pixel_we = 1'b0;

      // 2. one start pulse: the controller runs the whole 25-step inference by itself
      @(posedge clk); #1 start = 1'b1;
      @(posedge clk); #1 start = 1'b0;

      // 3. wait for done (with a timeout far above the measured 279,708 clocks)
      wait_cycles = 0;
      while (!done) begin
        @(posedge clk);
        wait_cycles++;
        if (wait_cycles > 400000) begin
          $display("ERROR: image %0d timed out", img);
          $finish;
        end
      end
      cycles = wait_cycles;

      // 4. record the SV prediction and counts
      if (predicted_digit == label[img]) correct++;
      line = $sformatf("%0d %0d %0d", img, label[img], predicted_digit);
      for (k = 0; k < OUTPUT_SIZE; k++) line = {line, $sformatf(" %0d", counts[k])};
      $fdisplay(fd, "%s", line);

      if (((img - first_img + 1) % 500) == 0)
        $display("[%0d/%0d] running accuracy %0d/%0d (last inference %0d clocks)",
                 img - first_img + 1, n_img, correct, img - first_img + 1, cycles);
    end

    $fclose(fd);
    $display("==================================================");
    $display("SV model test accuracy: %0d / %0d correct", correct, n_img);
    $display("results written to %s", out_name);
    $display("==================================================");
    $finish;
  end

endmodule
