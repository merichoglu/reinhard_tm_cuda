CXX := g++
NVCC := nvcc
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -isystem third_party
NVCCFLAGS := -O3 -std=c++17 -isystem third_party
LDFLAGS := -lz

COMMON_SRC := main.cpp io.cpp reinhard_cpu.cpp
TARGET := reinhard_tm

.PHONY: all cuda cpu viewer clean

all: cuda

cuda: $(COMMON_SRC) reinhard_cuda.cu
	$(NVCC) $(NVCCFLAGS) $(COMMON_SRC) reinhard_cuda.cu -o $(TARGET) $(LDFLAGS)

cpu: $(COMMON_SRC)
	$(CXX) $(CXXFLAGS) -DNO_CUDA $(COMMON_SRC) -o $(TARGET) $(LDFLAGS)

viewer: $(COMMON_SRC) reinhard_cuda.cu
	$(NVCC) $(NVCCFLAGS) -DUSE_VIEWER $(COMMON_SRC) reinhard_cuda.cu -o $(TARGET) $(LDFLAGS) -lglfw -lGL

clean:
	rm -f $(TARGET)
