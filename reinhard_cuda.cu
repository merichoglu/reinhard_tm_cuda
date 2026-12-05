#include "reinhard_cuda.h"
#include <cuda_runtime.h>

// TODO:
// - CUDA error check macro
// - __constant__ Gaussian weights for separable 1D kernels
// - Kernel 1: RGB -> luminance L_w + block reduction for log-average & max
// - Kernel 2: Global Reinhard + color reconstruction + sRGB encode
// - Kernel 3: Separable horizontal & vertical shared-memory Gaussian blur
// - Kernel 4: Center-surround V(x,y,s), scale selection (+ soft scale interp & temporal EMA on V1),
//             local tone mapping + color reconstruction + sRGB encode

ReinhardCUDA::~ReinhardCUDA() {
    release();
}

void ReinhardCUDA::init(int w, int h, int num_scales) {
    // TODO: Allocate persistent device buffers + CUDA events
    w_ = w;
    h_ = h;
    num_scales_ = num_scales;
}

void ReinhardCUDA::reset() {
    has_prev_ = false;
    prev_log_avg_ = 0.0f;
    prev_l_white_ = 1.0f;
}

void ReinhardCUDA::process(const Image& in, const Params& p, uint8_t* out_rgb8, FrameStats& stats) {
    // TODO: H2D -> kernels -> D2H + CUDA event timings
    (void)in;
    (void)p;
    (void)out_rgb8;
    (void)stats;
}

void ReinhardCUDA::release() {
    // TODO: cudaFree all buffers
}
