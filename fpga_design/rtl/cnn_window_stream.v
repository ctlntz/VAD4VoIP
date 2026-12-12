`include "timescale.v"

module cnn_window_stream #(
    parameter integer NUM_MELS       = 20,
    parameter integer CONTEXT_FRAMES = 5,
    parameter integer VALUE_W        = 16
) (
    input  wire axis_clk,
    input  wire aresetn,

    input  wire [NUM_MELS*VALUE_W-1:0] frame_tdata,
    input  wire                        frame_tvalid,
    output wire                        frame_tready,

    output reg  [CONTEXT_FRAMES*VALUE_W-1:0] cnn_tdata,
    output wire                              cnn_tvalid,
    input  wire                              cnn_tready
);

    reg [NUM_MELS*VALUE_W-1:0] frame_mem [0:CONTEXT_FRAMES-1];
    reg [$clog2(CONTEXT_FRAMES)-1:0] write_ptr;
    reg [$clog2(CONTEXT_FRAMES)-1:0] oldest_ptr;
    reg [$clog2(CONTEXT_FRAMES+1)-1:0] frame_count;
    reg [$clog2(NUM_MELS)-1:0] mel_idx;
    reg sending;
    integer context_idx;
    integer frame_idx;
    integer reset_idx;

    assign frame_tready = !sending;
    assign cnn_tvalid    = sending;

    always @* begin
        cnn_tdata = {CONTEXT_FRAMES*VALUE_W{1'b0}};
        for (context_idx = 0;
             context_idx < CONTEXT_FRAMES;
             context_idx = context_idx + 1) begin
            frame_idx = oldest_ptr + context_idx;
            if (frame_idx >= CONTEXT_FRAMES)
                frame_idx = frame_idx - CONTEXT_FRAMES;
            cnn_tdata[context_idx*VALUE_W +: VALUE_W] =
                frame_mem[frame_idx][mel_idx*VALUE_W +: VALUE_W];
        end
    end

    always @(posedge axis_clk) begin
        if (!aresetn) begin
            write_ptr   <= 0;
            oldest_ptr  <= 0;
            frame_count <= 0;
            mel_idx     <= 0;
            sending     <= 1'b0;
            for (reset_idx = 0;
                 reset_idx < CONTEXT_FRAMES;
                 reset_idx = reset_idx + 1)
                frame_mem[reset_idx] <= 0;
        end
        else begin
            if (frame_tvalid && frame_tready) begin
                frame_mem[write_ptr] <= frame_tdata;
                if (write_ptr == CONTEXT_FRAMES-1)
                    write_ptr <= 0;
                else
                    write_ptr <= write_ptr + 1'b1;

                if (frame_count < CONTEXT_FRAMES)
                    frame_count <= frame_count + 1'b1;

                if (frame_count >= CONTEXT_FRAMES-1) begin
                    if (write_ptr == CONTEXT_FRAMES-1)
                        oldest_ptr <= 0;
                    else
                        oldest_ptr <= write_ptr + 1'b1;
                    mel_idx <= 0;
                    sending <= 1'b1;
                end
            end

            if (cnn_tvalid && cnn_tready) begin
                if (mel_idx == NUM_MELS-1) begin
                    mel_idx <= 0;
                    sending <= 1'b0;
                end
                else begin
                    mel_idx <= mel_idx + 1'b1;
                end
            end
        end
    end

endmodule
