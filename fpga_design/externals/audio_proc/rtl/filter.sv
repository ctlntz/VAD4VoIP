// One mel band: E_m = sum_k (Q1.31_coef[m,k] * |FFT[k]|), scaled >>31 via [31:16] MAC + >>15 out.
module filter #(
                parameter TCQ              =   1,
                parameter AXIS_DATA_WIDTH  =  32,
                parameter FILTER_LENGTH    = 128,
                parameter ACC_WIDTH        =  48,
                parameter COEFFICIENT_FILE = "../rtl/filt0.mem"
               ) 
               (
                input                            ACLK,
                input                            ARESETN,
                input                            in_valid,
                input      [AXIS_DATA_WIDTH-1:0] sample_value,
                output reg [AXIS_DATA_WIDTH-1:0] filter_out = {AXIS_DATA_WIDTH{1'b0}},
                output reg                       filter_end  = 1'b0
               );

localparam int unsigned    COEF_CNT          = FILTER_LENGTH + 1;
localparam int unsigned    CNT_W             = $clog2(COEF_CNT);
localparam [ACC_WIDTH-1:0] DEFAULT_LOAD      = {ACC_WIDTH{1'b0}};
localparam                 INTEGER_PART_W    = 1'd1;
localparam                 FRACTIONAL_PART_W = 4'd15;

wire [17:0]          A;
wire [17:0]          B;
wire [ACC_WIDTH-1:0] acc;
wire [2:0]           ovf_params;
wire                 overflow;
wire                 mac_ce;
wire                 mac_load;

reg [31:0]           coef_buff [0:FILTER_LENGTH];
reg [CNT_W-1:0]      cnt_s = '0;

assign #TCQ A        = in_valid ? {sample_value[17:0]} : 18'd0;
assign #TCQ B        = in_valid ? {{2{coef_buff[cnt_s][31]}}, coef_buff[cnt_s][31:16]} : 18'd0;
assign #TCQ mac_ce   = (cnt_s <= FILTER_LENGTH) ? in_valid : 1'b0;
assign #TCQ mac_load = in_valid && (cnt_s == '0);

initial begin
    $readmemh(COEFFICIENT_FILE, coef_buff);
end

// Sample counter for NFFT/2 + 1
always @(posedge ACLK) begin
    if (!ARESETN)
        cnt_s <= #TCQ '0;
    else if (in_valid)
        cnt_s <= #TCQ cnt_s + 1'b1;
    else if (!in_valid)
        cnt_s <= #TCQ '0;
end

// End of filter signal
always @(posedge ACLK) begin
    if (!ARESETN)
        filter_end <= #TCQ 1'b0;
    else
        filter_end <= #TCQ (cnt_s == FILTER_LENGTH);
end

// Accumulator overflow logic -> worst case 39 bits unsigned
// 16b sample * 16b coeff = 32b result + 7 taps of overflow (7 out of 129 coeffs != 0) 
assign #TCQ overflow   = (|(acc[39:32] ^ {8{acc[31]}})) && filter_end;
assign #TCQ ovf_params = {filter_end, overflow, acc[31]};

always @(posedge ACLK) begin
    if (!ARESETN)
        filter_out <= #TCQ {AXIS_DATA_WIDTH{1'b0}};
    else begin
        casez (ovf_params)
            3'b111  : filter_out <= #TCQ {1'b0, {FRACTIONAL_PART_W{1'b1}}};
            3'b110  : filter_out <= #TCQ {1'b1, {FRACTIONAL_PART_W{1'b0}}};
            3'b10?  : filter_out <= #TCQ acc[30:15];
            default : filter_out <= #TCQ filter_out;
        endcase
    end
end

// DSP instance
MACC_MACRO #(
            .DEVICE    ( "7SERIES" ),
            .LATENCY   ( 1 ),
            .WIDTH_A   ( 18 ),
            .WIDTH_B   ( 18 ),
            .WIDTH_P   ( ACC_WIDTH )
            ) 
DSP_MULTP_ACC (
            .P         ( acc ),
            .A         ( A ),
            .ADDSUB    ( 1'b1 ),
            .B         ( B ),
            .CARRYIN   ( 1'b0 ),
            .CE        ( mac_ce ),
            .CLK       ( ACLK ),
            .LOAD      ( mac_load ),
            .LOAD_DATA ( DEFAULT_LOAD ),
            .RST       ( !ARESETN )
            );

endmodule
