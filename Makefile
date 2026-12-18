SRC := main.cpp io.cpp cpu.cpp
CCBIN := $(shell command -v g++-10 2>/dev/null)
NVCC_FLAGS := -O3 -std=c++17 --fmad=false $(if $(CCBIN),-ccbin $(CCBIN))

.PHONY: all cuda cpu clean

all: cuda

cuda: $(SRC) cuda.cu reinhard.h
	nvcc $(NVCC_FLAGS) -isystem third_party $(SRC) cuda.cu -o reinhard_tm -lz

cpu: $(SRC) reinhard.h
	g++ -O3 -std=c++17 -Wall -Wextra -isystem third_party -DNO_CUDA $(SRC) -o reinhard_tm -lz

clean:
	rm -f reinhard_tm
