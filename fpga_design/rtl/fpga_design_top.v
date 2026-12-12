module fpga_design_top (
                    output [63:0]  CNN_DECISION,
                    output         CNN_VALID_O, 
                    input          CNN_READY_O 
                );

ps8_bd_wrapper u_ps8_bd_wrapper (
    .CNN_DECISION(CNN_DECISION),
    .CNN_VALID_O (CNN_VALID_O),
    .CNN_READY_O (CNN_READY_O)
);

endmodule
