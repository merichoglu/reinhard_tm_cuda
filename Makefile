SRC := main.cpp io.cpp cpu.cpp

.PHONY: all cuda cpu clean

all: cuda

cuda: $(SRC) cuda.cu reinhard.h
	nvcc -O3 -std=c++17 -isystem third_party $(SRC) cuda.cu -o reinhard_tm -lz

cpu: $(SRC) reinhard.h
	g++ -O3 -std=c++17 -Wall -Wextra -isystem third_party -DNO_CUDA $(SRC) -o reinhard_tm -lz

clean:
	rm -f reinhard_tm
