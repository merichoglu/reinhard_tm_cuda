#pragma once

#include "common.h"
#include <vector>

class ReinhardCPU {
public:
    void reset();
    void process(const Image& in, const Params& p, uint8_t* out_rgb8, FrameStats& stats);

private:
    bool has_prev_ = false;
    size_t prev_n_ = 0;
    float prev_log_avg_ = 0.0f;
    float prev_l_white_ = 1.0f;
    std::vector<float> prev_lum_;
    std::vector<float> prev_v1_;
};
