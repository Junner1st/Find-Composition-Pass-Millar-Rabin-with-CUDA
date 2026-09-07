NVCC ?= nvcc
ARCH ?= sm_89
NVCCFLAGS ?= -O3 -std=c++17 -Xptxas=-v

.PHONY: all clean
all: miller_rabin

miller_rabin: miller_rabin.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -o $@ $<

test_arithmetic: test_arithmetic.cu miller_rabin.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -o $@ $<

clean:
	rm -f miller_rabin test_arithmetic
