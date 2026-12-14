# Build GARI-NMS's C decoder (gari-nms/my_decoders/hbp_decoder_v2.c, unchanged)
# into build/libgari.so for run_gari.py:
#
#   make -C baselines/gari                          # gari-nms cloned next to this repo
#   make -C baselines/gari GARI_NMS=/path/to/gari-nms
#
# Linux: gcc with OpenMP -- the batched decoder spreads shots over threads.
# macOS: Apple clang without OpenMP.  gari-nms's own Makefile wants Homebrew's
# libomp, and the .so it ships links to its author's Homebrew path; here
# omp_shim.h stands in for the two OpenMP calls the source makes outside
# #ifdef _OPENMP, and decoding runs on one thread.  Fine for pilots.

GARI_NMS ?= $(abspath $(CURDIR)/../../../gari-nms)
SRC := $(GARI_NMS)/my_decoders/hbp_decoder_v2.c
LIB := build/libgari.so

ifeq ($(shell uname -s),Darwin)
CC = clang
CFLAGS = -O3 -fPIC -include $(CURDIR)/omp_shim.h
else
CC = gcc
CFLAGS = -O3 -fPIC -fopenmp
endif

$(LIB): $(SRC) omp_shim.h
	@mkdir -p build
	$(CC) $(CFLAGS) -shared -o $@ $(SRC)

clean:
	rm -rf build

.PHONY: clean
