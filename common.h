#pragma once

#include <cstdint>
#include <vector>

/* Interleaved linear float32 RGB image, length is w * h * 3. */
struct Image {
    int w = 0;
    int h = 0;
    std::vector<float> rgb;
};

enum class Mode {
    Global = 0,
    GlobalTemporal = 1,
    Local = 2,
    LocalTemporal = 3
};

struct Params {
    Mode mode = Mode::LocalTemporal;
    float key = 0.18f;
    float l_white = 0.0f; /* 0 uses scaled scene max luminance */
    float phi = 8.0f;
    float eps = 0.05f;
    float sat = 0.8f;
    int num_scales = 8;
    float fps = 24.0f;
    float tau = 0.5f;
    float cut_thresh = 1.0f; /* log-luminance jump that resets temporal history */
};

struct FrameStats {
    int frame = 0;
    double lw_avg = 0.0;
    double lw_smooth = 0.0;
    double ms_total = 0.0;
    double ms_gauss = 0.0;
    double flicker = 0.0;
};
