# Build the three static libraries linked into each dynamic CUDA plugin.
ROOT     := $(abspath .)
LLVM_PREFIX ?= /opt/homebrew/opt/llvm
CC       := $(LLVM_PREFIX)/bin/clang
CXX      := $(LLVM_PREFIX)/bin/clang++
LLVM_INC := $(LLVM_PREFIX)/include
DEMANGLE := $(LLVM_PREFIX)/lib/libLLVMDemangle.a
# Which macOS SDK: build/sdk.sh picks the first candidate that actually links on this machine (the toolchain changed
# three times on 2026-09-14 and took the pinned SDK with it; see the script). Both compilers get it explicitly, since
# Homebrew clang hardcodes its own sysroot and ignores SDKROOT; libtinynv's Apple cc gets it on the sub-make's command
# line rather than through an exported SDKROOT, which xcrun would also apply to make, ar and strings.
SDK      := $(shell sh $(ROOT)/build/sdk.sh)
ifeq ($(SDK),)
$(error no usable macOS SDK on this machine; see build/sdk.sh)
endif
SYSROOT  := -isysroot $(SDK)
CUDA_INC ?= $(ROOT)/cuda-13/include
CFLAGS   := $(SYSROOT) -std=c11 -O2 -g -Wall -Wextra -Wno-unused-parameter -fPIC -I$(ROOT)/include -I$(ROOT)/libtinycudart
BUILD    := build/shim
# Which architecture's committed kernels ride inside the libraries: empty takes the plain names (symlinks to this tree's
# default, sm_120), sm_86 takes the Ampere set. An sm_89 engine uses the same support kernels
# because Ada can execute sm_86 cubins. Engine builds keep their shims in separate build directories.
CUBIN_ARCH ?=
CUBIN_SUF  := $(if $(filter sm_89,$(CUBIN_ARCH)),.sm_86,$(if $(CUBIN_ARCH),.$(CUBIN_ARCH)))
# libtinynv is built into OUR build dir, never into libtinynv/build/, which Session B builds in concurrently
NV_BUILD := $(ROOT)/$(BUILD)/nv
NV_LIB   := $(NV_BUILD)/libtinynv.a
CUDART   := $(BUILD)/libtinycudart.a
CUBLAS   := $(BUILD)/libtinycublas.a

.PHONY: all clean FORCE
all: $(NV_LIB) $(CUDART) $(CUBLAS)

$(NV_LIB): FORCE
	@$(MAKE) --no-print-directory -C libtinynv BUILD=$(NV_BUILD) CC="cc $(SYSROOT)"

$(CUDART): $(BUILD)/cudart.o $(BUILD)/fatbin.o $(BUILD)/hostpool.o $(BUILD)/cudart_api.o $(BUILD)/compat_newer.o $(BUILD)/graph.o $(BUILD)/demangle.o $(BUILD)/copy2d_cubin.o $(BUILD)/copy1d_cubin.o $(BUILD)/keepalive_cubin.o
	ar rcs $@ $^
# the strided-copy kernel travels inside the runtime the same way (libtinycudart/copy2d.cu, built by the remote nvcc)
$(BUILD)/copy2d_cubin.c: libtinycudart/copy2d$(CUBIN_SUF).cubin
	@mkdir -p $(@D)
	cd libtinycudart && xxd -i -n copy2d_cubin copy2d$(CUBIN_SUF).cubin > $(ROOT)/$@
$(BUILD)/copy2d_cubin.o: $(BUILD)/copy2d_cubin.c
	$(CC) $(CFLAGS) -c $< -o $@
# the 1-D copy kernel the driver launches for downloads when TINYNV_DOWNLOAD_VIA_COMPUTE=1 (libtinycudart/copy1d.cu)
$(BUILD)/copy1d_cubin.c: libtinycudart/copy1d$(CUBIN_SUF).cubin
	@mkdir -p $(@D)
	cd libtinycudart && xxd -i -n copy1d_cubin copy1d$(CUBIN_SUF).cubin > $(ROOT)/$@
$(BUILD)/copy1d_cubin.o: $(BUILD)/copy1d_cubin.c
	$(CC) $(CFLAGS) -c $< -o $@
# the keep-alive kernel the driver launches after a synchronisation when TINYNV_KEEPALIVE=1 (libtinycudart/keepalive.cu)
$(BUILD)/keepalive_cubin.c: libtinycudart/keepalive.cubin
	@mkdir -p $(@D)
	cd libtinycudart && xxd -i keepalive.cubin > $(ROOT)/$@
$(BUILD)/keepalive_cubin.o: $(BUILD)/keepalive_cubin.c
	$(CC) $(CFLAGS) -c $< -o $@
$(CUBLAS): $(BUILD)/cublas.o $(BUILD)/gemm_cubin.o
	ar rcs $@ $^

$(BUILD)/%.o: libtinycudart/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/demangle.o: libtinycudart/demangle.cpp
	@mkdir -p $(@D)
	$(CXX) $(SYSROOT) -std=c++17 -O2 -fPIC -I$(LLVM_INC) -c $< -o $@
$(BUILD)/compat_newer.o: libtinycudart/compat_newer.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -I$(CUDA_INC) -c $< -o $@
$(BUILD)/cudart_api.o: libtinycudart/cudart_api.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -I$(CUDA_INC) -c $< -o $@
$(BUILD)/graph.o: libtinycudart/graph.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -I$(CUDA_INC) -c $< -o $@
$(BUILD)/cublas.o: libtinycublas/cublas.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -I$(CUDA_INC) -c $< -o $@
# the GEMM cubin travels inside the library, so a linked binary needs no files at run time
$(BUILD)/gemm_cubin.c: libtinycublas/gemm$(CUBIN_SUF).cubin
	@mkdir -p $(@D)
	cd libtinycublas && xxd -i -n gemm_cubin gemm$(CUBIN_SUF).cubin > $(ROOT)/$@
$(BUILD)/gemm_cubin.o: $(BUILD)/gemm_cubin.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD)
