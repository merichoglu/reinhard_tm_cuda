#pragma once

#include "common.h"

class ReinhardCUDA {
public:
    ReinhardCUDA() = default;
    ~ReinhardCUDA();

    void init(int w, int h, int num_scales);
    void reset();
    void process(const Image& in, const Params& p, uint8_t* out_rgb8, FrameStats& stats);

private:
    int w_ = 0;
    int h_ = 0;
    int num_scales_ = 0;
    bool has_prev_ = false;
    bool has_prev_local_ = false;
    float prev_log_avg_ = 0.0f;
    float prev_l_white_ = 1.0f;

    float* d_rgb_in_ = nullptr;
    float* d_lum_ = nullptr;
    float* d_lum_scaled_ = nullptr;
    float* d_temp_ = nullptr;
    float* d_scales_ = nullptr;
    float* d_prev_lum_ = nullptr;
    float* d_prev_v1_ = nullptr;
    double* d_block_sum_ = nullptr;
    float* d_block_max_ = nullptr;
    uint8_t* d_rgb_out_ = nullptr;

    void* ev_start_ = nullptr;
    void* ev_gauss_start_ = nullptr;
    void* ev_gauss_end_ = nullptr;
    void* ev_end_ = nullptr;

    void release();
};
