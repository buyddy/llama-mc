# Build libtinynv for the macuda CUDA shim.
.DEFAULT_GOAL := all
CC      ?= cc
CFLAGS  ?= -std=c11 -O2 -g -Wall -Wextra -Werror -Wno-unused-parameter -fPIC -Iinclude -I../include
# Pick the same SDK the rest of the tree picks, even when this makefile is run on its own. The top level passes
# CC="cc -isysroot ..." and that still wins; this is for the direct sub-make, which otherwise takes Apple cc's default.
# It is not a style point: it produced driver test binaries stamped sdk 27.0 while every other binary on the box was
# 26.5, which is a difference nobody intended sitting underneath a measurement, and Session A found it rather than the
# build saying so. The machine has changed three times in a day; a build that chooses for itself is the only kind that
# stays right.
SDK     := $(shell sh $(dir $(lastword $(MAKEFILE_LIST)))../build/sdk.sh 2>/dev/null)
ifneq ($(SDK),)
CFLAGS  += -isysroot $(SDK)
endif
# absolute, from the source tree: a relative firmware path finds the images from one directory and not from another,
# which turns a missing fetch into a test that passes without testing anything
CFLAGS  += '-DTINYNV_FW_DEFAULT_DIR="$(abspath third_party/firmware)"'
BUILD   := build
# track header dependencies. without this a change to a struct in a header rebuilds only the .c files that were edited,
# and the rest of the library keeps the old layout: the two halves then disagree about where a field is, which shows up
# as a value that was set a moment ago reading back as zero. cost me a debugging round; never again.
DEPFLAGS := -MMD -MP

# Which commit this build came from, and whether the tree was clean. Baked into one object so only that one rebuilds
# when it changes. Three runs in this project have been diagnosed against code they were not running; a binary that can
# say what it is turns "are you running the fix?" into a question with an answer.
# Scoped to this directory on purpose: the repository holds the shim as well, and a driver that called itself dirty
# because somebody else had an edit open would be reporting the wrong thing.
BUILD_ID := $(shell git rev-parse --short HEAD 2>/dev/null || echo nogit)$(shell git diff --quiet -- . 2>/dev/null || echo -dirty)
$(BUILD)/src/build_id.o: CFLAGS += -DTINYNV_BUILD_ID='"$(BUILD_ID)"'

.PHONY: always
always:
$(BUILD)/src/build_id.o: always

UNAME := $(shell uname -s)
SRCS  := src/err.c src/build_id.c src/qmd.c src/image.c src/arena.c src/exec.c src/cubin.c src/sha256.c src/fw.c src/dev.c src/mmu.c src/tlsf.c src/pt.c src/gpu.c src/gsp.c src/flcn.c src/vbios.c src/submit.c \
         src/tinynv.c src/pci_replay.c src/rm_client.c
ifeq ($(UNAME),Linux)
SRCS  += src/pci_sysfs.c
endif
OBJS  := $(SRCS:%.c=$(BUILD)/%.o)

.PHONY: all clean
all: $(BUILD)/libtinynv.a

$(BUILD)/libtinynv.a: $(OBJS)
	@mkdir -p $(@D)
	ar rcs $@ $^

$(BUILD)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD)

-include $(shell find $(BUILD) -name '*.d' 2>/dev/null)
