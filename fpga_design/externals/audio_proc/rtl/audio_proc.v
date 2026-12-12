`include "timescale.v"

module audio_proc #(
                    parameter       AXI_LITE_DWIDTH      = 32,
                    parameter       AXI_LITE_AWIDTH      = 12,
                    parameter       AXIS_DATA_WIDTH      = 32,
                    parameter       NUM_MELS             = 20,
                    parameter       NUM_MFCC             = 13,
                    parameter       MEL_OUT_W            = 32,
                    parameter       MFCC_OUT_W           = 64,
                    parameter       FFT_TRANSFORM_LENGTH = 256,
                    parameter       FFT_FORWARD          = 1'b1,
                    parameter [6:0] FFT_CP_LENGTH        = 7'd0,
                    parameter       TCQ                  = 1
                    ) (
                    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
                    input  wire aresetn,
                    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 axis_clk CLK" *)
                    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axis_audio:m_axis_audio:m_axis_config:s_axis_fft, ASSOCIATED_RESET aresetn" *)
                    input  wire axis_clk,
                    //
                    input    [AXIS_DATA_WIDTH - 1:0] s_axis_audio_tdata,
                    input                            s_axis_audio_tvalid,
                    output                           s_axis_audio_tready,
                    input                            s_axis_audio_tlast,
                    input    [0:0]                   s_axis_audio_tdest,
                    //
                    output   [AXIS_DATA_WIDTH - 1:0] m_axis_audio_tdata,
                    output                           m_axis_audio_tvalid,
                    input                            m_axis_audio_tready,
                    output                           m_axis_audio_tlast,
                    output   [0:0]                   m_axis_audio_tdest,
                    //
                    input    [AXIS_DATA_WIDTH - 1:0] s_axis_fft_tdata,
                    input                            s_axis_fft_tvalid,
                    output                           s_axis_fft_tready,
                    input                            s_axis_fft_tlast,
                    input    [7:0]                   s_axis_fft_tuser,
                    //
                    output   [AXIS_DATA_WIDTH - 1:0] m_axis_config_tdata,
                    output                           m_axis_config_tvalid,
                    input                            m_axis_config_tready,
                    output                           m_axis_config_tlast,
                    output   [0:0]                   m_axis_config_tdest,
                    //
                    input                            fft_event_frame_started,
                    input                            fft_event_tlast_unexpected,
                    input                            fft_event_tlast_missing,
                    input                            fft_event_data_in_channel_halt,
                    //
                    input                            ap_ready,
                    input                            ap_done,
                    input                            ap_idle,
                    output                           ap_start,
                    //
                    output [319:0]                   mel_log_o,
                    output                           mel_log_valid_o,
                    input                            mel_log_ready_o
                    );

localparam integer LOG_MEL_NUM_BINS = (FFT_TRANSFORM_LENGTH >> 1) + 1;
localparam integer MEL_ACTIVE_W     = NUM_MELS * MEL_OUT_W;
localparam integer MEL_LOG_O_W      = NUM_MFCC * MFCC_OUT_W;
localparam integer MEL_PAD_W        = MEL_LOG_O_W - MEL_ACTIVE_W;
// PG109 pipelined-streaming config, low 16 bits (the width xfft samples):
//   [0]   FWD_INV = 1 (forward). This bit is not byte-padded.
//   [8:1] SCALE_SCH, two bits per radix-2 pair, LSB pair = first stages.
//         8'b00101010 is pairs 2,2,2,0 from the first stage (/64), so quiet
//         speech bins survive the 16-bit output. [15:9] is padding.
localparam [15:0] FFT_S_AXIS_CFG = {7'b0, 8'b00101010, FFT_FORWARD};

wire [   MEL_ACTIVE_W-1:0] mel_log_packed_w;
wire [AXIS_DATA_WIDTH-1:0] fft_cfg_tdata_w;

assign fft_cfg_tdata_w = {{(AXIS_DATA_WIDTH-16){1'b0}}, FFT_S_AXIS_CFG};

// I2S passthrough
assign #TCQ m_axis_audio_tdata  = s_axis_audio_tdata;
assign #TCQ m_axis_audio_tvalid = s_axis_audio_tvalid;
assign #TCQ m_axis_audio_tlast  = s_axis_audio_tlast;
assign #TCQ m_axis_audio_tdest  = s_axis_audio_tdest;
assign #TCQ s_axis_audio_tready = m_axis_audio_tready;

// FFT config: single-beat static schedule; hold valid while out of reset
assign #TCQ m_axis_config_tdata  = fft_cfg_tdata_w;
assign #TCQ m_axis_config_tvalid = aresetn;
assign #TCQ m_axis_config_tlast  = 1'b1;
assign #TCQ m_axis_config_tdest  = 1'b0;

// FFT always ready
assign #TCQ s_axis_fft_tready = 1'b1;

log_mel_filterbank #(
          .NUM_MELS         ( NUM_MELS ),
          .NUM_BINS         ( LOG_MEL_NUM_BINS ),
          .MEL_OUT_W        ( MEL_OUT_W ),
          .TCQ              ( TCQ )
          )
u_log_mel (
          .axis_clk         ( axis_clk ),
          .aresetn          ( aresetn ),
          .s_axis_fft_tdata ( s_axis_fft_tdata ),
          .s_axis_fft_tvalid( s_axis_fft_tvalid ),
          .fft_axis_tready  ( 1'b1 ),
          .s_axis_fft_tlast ( s_axis_fft_tlast ),
          .mel_log_ready    ( mel_log_ready_o ),
          .mel_log_valid    ( mel_log_valid_o ),
          .mel_log_packed   ( mel_log_packed_w )
          );

generate
    if (MEL_PAD_W > 0) begin : g_mel_pad
        assign #TCQ mel_log_o = {{MEL_PAD_W{1'b0}}, mel_log_packed_w};
    end
    else begin : g_mel_no_pad
        assign #TCQ mel_log_o = mel_log_packed_w[MEL_LOG_O_W-1:0];
    end
endgenerate

endmodule
