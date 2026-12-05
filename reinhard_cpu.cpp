#include "reinhard_cpu.h"

void ReinhardCPU::reset() {
    has_prev_ = false;
    prev_log_avg_ = 0.0f;
    prev_l_white_ = 1.0f;
    prev_lum_.clear();
    prev_v1_.clear();
}

void ReinhardCPU::process(const Image& in, const Params& p, uint8_t* out_rgb8, FrameStats& stats) {
    // TODO:
    // 1. Compute luminance L_w and log-average luminance L_w_avg (and L_white)
    // 2. Apply temporal EMA on log(L_w_avg) if Mode::GlobalTemporal / LocalTemporal (+ scene-cut reset)
    // 3. Global path: L_d = L * (1 + L / L_white^2) / (1 + L)
    // 4. Local path: separable 1D Gaussian across p.num_scales, center-surround V(x,y,s),
    //    select s_m (or continuous interpolation + motion-aware temporal EMA on V1)
    // 5. Reconstruct color, sRGB gamma, quantize to uint8_t out_rgb8
    // 6. Fill stats (lw_avg, lw_smooth, ms_total, ms_gauss)
    (void)in;
    (void)p;
    (void)out_rgb8;
    (void)stats;
}
