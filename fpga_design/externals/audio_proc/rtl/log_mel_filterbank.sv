`include "timescale.v"
//
//   ln(mel + 1e-8), then z = (ln - mean) / std as ap_fixed<16,6> (Q5.10).
//
// The xfft is scaled by 2^FFT_SCALE_SHIFT, so a bin is about rfft(int16)/64.
// mel_float = acc / 2^MEL_LN_SHIFT, with acc = sum(re^2+im^2) * round(w*2^16).
module log_mel_filterbank #(
    parameter int unsigned NUM_MELS  = 20,
    parameter int unsigned NUM_BINS  = 129,
    parameter int unsigned MEL_OUT_W = 16,
    parameter logic        TCQ       = 1
) (
    input  wire                          axis_clk,
    input  wire                          aresetn,
    input  wire [31:0]                   s_axis_fft_tdata,
    input  wire                          s_axis_fft_tvalid,
    input  wire                          fft_axis_tready,
    input  wire                          s_axis_fft_tlast,
    input  wire                          mel_log_ready,
    output wire                          mel_log_valid,
    output wire [MEL_OUT_W*NUM_MELS-1:0] mel_log_packed
);

    localparam integer FFT_SCALE_SHIFT = 6;
    localparam integer MEL_LN_SHIFT    = 46 - (2 * FFT_SCALE_SHIFT); // 34
    localparam integer EPS_ACC         = 172;           // round(1e-8 * 2^MEL_LN_SHIFT)
    localparam integer LN2_Q16         = 45426;
    localparam integer MEL_LN_BIAS     = MEL_LN_SHIFT * LN2_Q16;
    localparam signed [31:0] MEAN_Q16  = -32'sd266649;  // round(-4.068739756702549 * 2^16)
    localparam signed [31:0] INV_STD   = 32'sd62043;    // round((2^10 / 4.2251686108463105) * 2^8)
    localparam integer COEF_BINS       = 129;
    localparam integer FIFO_DEPTH      = 8;

    reg [15:0] coef [0:NUM_MELS*COEF_BINS-1];
    reg [15:0] ln_lut [0:1023];

    initial begin
        $readmemh("filt0.mem",  coef, 0*COEF_BINS, 0*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt1.mem",  coef, 1*COEF_BINS, 1*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt2.mem",  coef, 2*COEF_BINS, 2*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt3.mem",  coef, 3*COEF_BINS, 3*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt4.mem",  coef, 4*COEF_BINS, 4*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt5.mem",  coef, 5*COEF_BINS, 5*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt6.mem",  coef, 6*COEF_BINS, 6*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt7.mem",  coef, 7*COEF_BINS, 7*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt8.mem",  coef, 8*COEF_BINS, 8*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt9.mem",  coef, 9*COEF_BINS, 9*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt10.mem", coef, 10*COEF_BINS, 10*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt11.mem", coef, 11*COEF_BINS, 11*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt12.mem", coef, 12*COEF_BINS, 12*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt13.mem", coef, 13*COEF_BINS, 13*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt14.mem", coef, 14*COEF_BINS, 14*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt15.mem", coef, 15*COEF_BINS, 15*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt16.mem", coef, 16*COEF_BINS, 16*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt17.mem", coef, 17*COEF_BINS, 17*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt18.mem", coef, 18*COEF_BINS, 18*COEF_BINS + COEF_BINS - 1);
        $readmemh("filt19.mem", coef, 19*COEF_BINS, 19*COEF_BINS + COEF_BINS - 1);
        $readmemh("ln_lut.mem", ln_lut);
    end

    function automatic signed [15:0] mel_to_q510(input [63:0] acc_u);
        reg [63:0] v;
        integer e;
        integer i;
        reg [9:0] mant;
        reg signed [31:0] ln_q16;
        reg signed [31:0] delta;
        reg signed [63:0] prod;
        reg signed [63:0] mag;
        reg signed [31:0] z;
        begin
            v = acc_u + EPS_ACC;
            if (v == 64'd0)
                v = 64'd1;
            e = 0;
            for (i = 63; i >= 0; i = i - 1) begin
                if (v[i]) begin
                    e = i;
                    break;
                end
            end
            if (e == 0)
                mant = 10'd0;
            else if (e >= 10)
                mant = v[e-1 -: 10];
            else
                mant = (v << (10 - e));

            ln_q16 = (e * LN2_Q16) + $signed({16'b0, ln_lut[mant]}) - MEL_LN_BIAS;
            delta  = ln_q16 - MEAN_Q16;
            prod   = {{32{delta[31]}}, delta} * {{32{INV_STD[31]}}, INV_STD};
            if (prod >= 0)
                mag = prod;
            else
                mag = -prod;
            mag = (mag + 64'sd8388608) >>> 24;
            if (prod >= 0)
                z = mag[31:0];
            else
                z = -mag[31:0];
            if (z > 32'sd32767)
                z = 32'sd32767;
            else if (z < -32'sd32768)
                z = -32'sd32768;
            mel_to_q510 = z[15:0];
        end
    endfunction

    wire fft_hs = s_axis_fft_tvalid && fft_axis_tready;

    wire signed [16:0] re_s = {s_axis_fft_tdata[15],  s_axis_fft_tdata[15:0]};
    wire signed [16:0] im_s = {s_axis_fft_tdata[31], s_axis_fft_tdata[31:16]};
    wire signed [33:0] re_sq = re_s * re_s;
    wire signed [33:0] im_sq = im_s * im_s;
    wire [33:0] power = re_sq[33:0] + im_sq[33:0];

    reg [63:0] acc [0:NUM_MELS-1];
    reg [7:0]  bin_idx;
    reg        cap_arm;

    reg [MEL_OUT_W*NUM_MELS-1:0] fifo [0:FIFO_DEPTH-1];
    reg [2:0] wr_ptr;
    reg [2:0] rd_ptr;
    reg [3:0] fifo_count;

    integer m;
    reg [MEL_OUT_W*NUM_MELS-1:0] frame_word;

    assign mel_log_valid  = (fifo_count != 0);
    assign mel_log_packed = fifo[rd_ptr];

    wire pop     = mel_log_valid && mel_log_ready;
    wire push_ok = cap_arm && (fifo_count < FIFO_DEPTH);

    always @(posedge axis_clk) begin
        if (!aresetn) begin
            bin_idx    <= #TCQ 8'd0;
            cap_arm    <= #TCQ 1'b0;
            wr_ptr     <= #TCQ 3'd0;
            rd_ptr     <= #TCQ 3'd0;
            fifo_count <= #TCQ 4'd0;
            for (m = 0; m < NUM_MELS; m = m + 1)
                acc[m] <= #TCQ 64'd0;
        end
        else begin
            if (cap_arm) begin
                cap_arm <= #TCQ 1'b0;
                if (fifo_count < FIFO_DEPTH) begin
                    frame_word = {MEL_OUT_W*NUM_MELS{1'b0}};
                    for (m = 0; m < NUM_MELS; m = m + 1)
                        frame_word[m*MEL_OUT_W +: MEL_OUT_W] = mel_to_q510(acc[m]);
                    fifo[wr_ptr] <= #TCQ frame_word;
                    wr_ptr <= #TCQ wr_ptr + 3'd1;
                end
                for (m = 0; m < NUM_MELS; m = m + 1)
                    acc[m] <= #TCQ 64'd0;
            end
            else if (fft_hs && (bin_idx < NUM_BINS)) begin
                for (m = 0; m < NUM_MELS; m = m + 1)
                    acc[m] <= #TCQ acc[m] + (power * coef[m*COEF_BINS + bin_idx]);
                if (bin_idx == NUM_BINS-1)
                    cap_arm <= #TCQ 1'b1;
            end

            if (fft_hs) begin
                if (s_axis_fft_tlast)
                    bin_idx <= #TCQ 8'd0;
                else
                    bin_idx <= #TCQ bin_idx + 8'd1;
            end

            if (pop)
                rd_ptr <= #TCQ rd_ptr + 3'd1;

            case ({push_ok, pop})
                2'b10: fifo_count <= #TCQ fifo_count + 4'd1;
                2'b01: fifo_count <= #TCQ fifo_count - 4'd1;
                default: fifo_count <= #TCQ fifo_count;
            endcase
        end
    end

endmodule
