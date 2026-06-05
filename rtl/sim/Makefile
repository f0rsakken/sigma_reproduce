#############################################################################################
## Makefile FOR SIGMA RTL SIMULATION
##-------------------------------------------------------------------------------------------
## < USAGE >
##
##          make [TARGET=<tb>]       : Compile & run behavioral simulation
##          make vpd  [TARGET=<tb>] : Compile & run with VPD waveform dump
##          make fsdb [TARGET=<tb>] : Compile & run with FSDB waveform dump
##          make check [TARGET=<tb>]: Compare output against golden file
##          make commit[TARGET=<tb>]: Save current output as golden file
##          make clean               : Remove all generated files
##          make verdi [TARGET=<tb>]: Open waveform in Verdi
##
## < TARGETS >
##
##          TARGET=tb_pe             : PE unit test
##          TARGET=tb_fan_network    : FANNetwork reduction test
##          TARGET=tb_benes_network  : BenesNetwork routing test
##          TARGET=tb_flex_dpe       : FlexDPE integration test (default)
##
## < SIMULATION TYPE >
##
##          TYPE=BHV  : Behavioral simulation (default)
##          TYPE=SYN  : Post-synthesis simulation (requires syn netlist)
##          TYPE=APR  : Post-APR simulation       (requires apr netlist)
##
## < EXAMPLES >
##
##          make                              # FlexDPE BHV sim
##          make TARGET=tb_fan_network        # FAN unit test
##          make vpd TARGET=tb_flex_dpe       # FlexDPE with waveform
##          make check TARGET=tb_flex_dpe     # regression check
##          make verdi TARGET=tb_flex_dpe     # open waveform
##
##-------------------------------------------------------------------------------------------
#############################################################################################

#####################
## Simulation Type ##
#####################
TYPE   ?= BHV

#####################
## Default Target  ##
#####################
TARGET ?= tb_flex_dpe

#################
## Directories ##
#################
CURRENT_PATH = $(dir $(realpath $(firstword $(MAKEFILE_LIST))))
RTL_ROOT     = $(CURRENT_PATH)..
SRC_DIR      = $(RTL_ROOT)/src
TB_DIR       = $(RTL_ROOT)/testbench
UTILS_DIR    = $(RTL_ROOT)/utils
GOLD_DIR     = $(CURRENT_PATH)gold

###############
## VCS Flags ##
###############
VFLAGS_main = +v2k +vc -sverilog +systemverilogext+sv \
              -timescale=1ns/1ps +vcs+lic+wait \
              +multisource_int_delays +plusarg_save +overlap \
              -full64 -Mupdate -lca \
              +libext+.v+.vlib+.vh+.sv \
              -debug_access+all -debug_pp \
              +noerrorIOPCWM +nowarnTFMPC \
              +vcs+dumparrays +memcbk \
              +error+100

########################################
## Settings for Behavioral Simulation ##
########################################
ifeq ($(TYPE), BHV)

SEARCH_DIRS  = -y $(SRC_DIR)/  \
               -y $(TB_DIR)/   \
               -y $(UTILS_DIR)/

FILE_LIST    = -f $(UTILS_DIR)/flist.f

INCLUDE_DIRS = +incdir+$(SRC_DIR)/    \
               +incdir+$(TB_DIR)/     \
               +incdir+$(UTILS_DIR)/

VERILOG_FILES = $(UTILS_DIR)/sigma_defs.svh

PREFIX        = $(TARGET)

VFLAGS        = $(VFLAGS_main) +define+SIM+DEBUG
VFLAGS_vpd    = $(VFLAGS_main) +define+SIM+DEBUG+VPD_DUMP
VFLAGS_fsdb   = $(VFLAGS_main) +define+SIM+DEBUG+FSDB_DUMP

## VCS 2022.06 requires matching Verdi 2022.06 PLI for correct FSDB output.
## VERDI_HOME defaults to 2020.03-SP1 in the CAEN module environment, which
## causes version mismatch (X values in waveform).  Override here.
VERDI_HOME_FSDB = /usr/caen/verdi-2022.06

############################################
## Settings for Post-Synthesis Simulation ##
############################################
else ifeq ($(TYPE), SYN)

SYN_NETLIST  = $(RTL_ROOT)/syn/data/sigma_top.syn.v
SYN_SDC      = $(RTL_ROOT)/syn/data/sigma_top.syn.sdc

SEARCH_DIRS  =
FILE_LIST    = -f $(UTILS_DIR)/flist_syn.f
INCLUDE_DIRS = +incdir+$(UTILS_DIR)/
VERILOG_FILES = $(UTILS_DIR)/sigma_defs.svh $(SYN_NETLIST)

PREFIX        = $(TARGET).syn
VFLAGS        = $(VFLAGS_main) +define+SIM+SYN+DEBUG+SDF
VFLAGS_vpd    = $(VFLAGS_main) +define+SIM+SYN+DEBUG+SDF+VPD_DUMP
VFLAGS_fsdb   = $(VFLAGS_main) +define+SIM+SYN+DEBUG+SDF+FSDB_DUMP

######################################
## Settings for Post-APR Simulation ##
######################################
else ifeq ($(TYPE), APR)

APR_NETLIST  = $(RTL_ROOT)/apr/data/sigma_top.apr.v
APR_SDF      = $(RTL_ROOT)/apr/data/sigma_top.apr.sdf

SEARCH_DIRS  =
FILE_LIST    = -f $(UTILS_DIR)/flist_apr.f
INCLUDE_DIRS = +incdir+$(UTILS_DIR)/
VERILOG_FILES = $(UTILS_DIR)/sigma_defs.svh $(APR_NETLIST)

PREFIX        = $(TARGET).apr
VFLAGS        = $(VFLAGS_main) +define+SIM+APR+SDF
VFLAGS_vpd    = $(VFLAGS_main) +define+SIM+APR+SDF+VPD_DUMP
VFLAGS_fsdb   = $(VFLAGS_main) +define+SIM+APR+SDF+FSDB_DUMP

endif

######################
## Commands & Files ##
######################
VV       = vcs
SIMV     = ./simv -cm line+cond+fsm+tgl
URG      = urg -full64 -dir simv.vdb -report ./REPORTS/$(TARGET)/

LOG_FILE  = $(PREFIX).log
OUT_FILE  = $(PREFIX).out
GOLD_FILE = $(GOLD_DIR)/$(PREFIX).out.gold

######################
## Makefile Recipes ##
######################
all: $(TARGET)

$(TARGET): compile run

$(TARGET).vpd: compile.vpd run

$(TARGET).fsdb: compile.fsdb run.fsdb

compile:
	$(VV) $(VFLAGS) \
	      -l $(LOG_FILE) \
	      $(VERILOG_FILES) \
	      $(SEARCH_DIRS) \
	      $(INCLUDE_DIRS) \
	      $(FILE_LIST) \
	      $(TB_DIR)/$(TARGET).sv

compile.vpd:
	$(VV) $(VFLAGS_vpd) \
	      -l $(LOG_FILE) \
	      $(VERILOG_FILES) \
	      $(SEARCH_DIRS) \
	      $(INCLUDE_DIRS) \
	      $(FILE_LIST) \
	      $(TB_DIR)/$(TARGET).sv

compile.fsdb:
	VERDI_HOME=$(VERDI_HOME_FSDB) $(VV) $(VFLAGS_fsdb) \
	      -l $(LOG_FILE) \
	      $(VERILOG_FILES) \
	      $(SEARCH_DIRS) \
	      $(INCLUDE_DIRS) \
	      $(FILE_LIST) \
	      $(TB_DIR)/$(TARGET).sv

run:
	$(SIMV) | tee $(OUT_FILE)

run.fsdb:
	VERDI_HOME=$(VERDI_HOME_FSDB) NOVAS_HOME=$(VERDI_HOME_FSDB) \
	$(SIMV) | tee $(OUT_FILE)

gui: compile
	$(SIMV) -gui &

vpd:  $(TARGET).vpd
fsdb: $(TARGET).fsdb

coverage:
	$(URG)

verdi:
	verdi -sverilog -2012 -autoalias \
	      $(VERILOG_FILES) \
	      $(SEARCH_DIRS) \
	      $(INCLUDE_DIRS) \
	      $(FILE_LIST) \
	      $(TB_DIR)/$(TARGET).sv \
	      -top $(TARGET) \
	      -ssf ./$(PREFIX).fsdb &

verdi_syn:
	verdi -sverilog -2012 -autoalias +define+SYN+DEBUG \
	      $(VERILOG_FILES) \
	      $(SEARCH_DIRS) \
	      $(INCLUDE_DIRS) \
	      $(FILE_LIST) \
	      $(TB_DIR)/$(TARGET).sv \
	      -top $(TARGET) \
	      -ssf ./$(TARGET).syn.fsdb &

check:
	@if [ ! -f $(GOLD_FILE) ]; then \
	    echo "[ERROR] Golden file not found: $(GOLD_FILE)"; \
	    echo "        Run 'make commit TARGET=$(TARGET)' first."; \
	    exit 1; \
	fi
	@echo "Comparing $(OUT_FILE) against $(GOLD_FILE)..."
	@diff $(OUT_FILE) $(GOLD_FILE) && \
	    echo "[PASS] Output matches golden." || \
	    (echo "[FAIL] Output differs from golden." && exit 1)

commit:
	@mkdir -p $(GOLD_DIR)
	@cp $(OUT_FILE) $(GOLD_FILE)
	@echo "Saved $(OUT_FILE) → $(GOLD_FILE)"

clean:
	rm -rf ./simv ./simv* ./csrc ./ucli.key ./vcs.prof \
	       ./inter.vpd ./DVEfiles ./vcs.key \
	       ./*.log ./*.out ./*.vpd ./*.fsdb \
	       ./simv.vdb ./simv.daidir \
	       ./REPORTS ./verdiLog ./novas.conf ./novas.rc \
	       ./silotiLog

.PHONY: all $(TARGET) $(TARGET).vpd $(TARGET).fsdb \
        compile compile.vpd compile.fsdb \
        run gui vpd fsdb coverage verdi verdi_syn \
        check commit clean
