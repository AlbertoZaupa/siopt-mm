PYTHON ?= python
SYSTEM := $(shell uname -s)
MACHINE := $(shell uname -m)

ifneq ($(filter arm64 aarch64,$(MACHINE)),)
TARGET ?= armv8
ARCH_FLAGS = 
else
TARGET ?= avx2
ARCH_FLAGS = -mavx2 -mfma
endif

ifeq ($(SYSTEM),Darwin)
CC = clang
CXX = clang++
TOOLCHAIN ?= clang_macos
ADMM_LDFLAGS = -Wl,-install_name,@rpath/libadmm.so -Wl,-rpath,@loader_path
else ifeq ($(SYSTEM),Linux)
CC = gcc
CXX = g++
TOOLCHAIN ?= gcc_linux
ADMM_LDFLAGS = -Wl,-soname,libadmm.so -Wl,-rpath,'$$ORIGIN'
else
$(error Only macOS and Linux are supported)
endif

BUILD_DIR ?= build
LIB_DIR ?= avisolver/lib
LINALG_SO ?= $(LIB_DIR)/liblinalg.so
ADMM_SO ?= $(LIB_DIR)/libadmm.so

ADMM_SRCS := $(wildcard src/admm/*.c)
ADMM_OBJS := $(patsubst src/admm/%.c,$(BUILD_DIR)/admm/%.o,$(ADMM_SRCS))

COMPILER_FLAGS ?= -O3 -funroll-loops -ffast-math -fPIC
INCLUDE_FLAGS ?= -I. -Iinclude -Ilinalg/include

.PHONY: all python clean

all: python

python: $(ADMM_SO)
	$(PYTHON) setup.py build_ext --inplace

$(ADMM_SO): $(ADMM_OBJS) $(LINALG_SO) Makefile
	$(CC) $(ADMM_LDFLAGS) -o $(ADMM_SO) -shared -fPIC $(ADMM_OBJS) -L$(LIB_DIR) -llinalg

$(LINALG_SO): linalg/lib/liblinalg.so
	@mkdir -p $(LIB_DIR)
	cp $< $@

.PHONY: linalg/lib/liblinalg.so
linalg/lib/liblinalg.so:
	$(MAKE) -C linalg linalg.so TARGET=$(TARGET) TOOLCHAIN=$(TOOLCHAIN)

$(BUILD_DIR)/admm/%.o: src/admm/%.c include/admm/solver.h
	@mkdir -p $(dir $@)
	$(CC) -I include/admm $(INCLUDE_FLAGS) $(COMPILER_FLAGS) $(ARCH_FLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD_DIR) *.egg-info avisolver/admm*.so $(ADMM_SO)
