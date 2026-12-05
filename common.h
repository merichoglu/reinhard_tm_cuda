#pragma once

#include <cstdint>
#include <vector>

// Interleaved linear float32 RGB image (size = w * h * 3)
struct Image {
    int w = 0;
    int h = 0;
    std::vector<float> rgb;
};

enum class Mode {
    Global = 0,         // Per-frame Reinhard global
    GlobalTemporal = 1, // Temporally smoothed global curve
    Local = 2,          // Global-smoothed (or raw) + per-frame local dodging & burning
    LocalTemporal = 3   // Temporally stabilized local dodging & burning
};

struct Params {
    Mode mode       = Mode::LocalTemporal;
    float key       = 0.18f;  // Key value 'a'
    float l_white   = 0.0f;   // 0 = auto (max or percentile)
    float phi       = 8.0f;   // Sharpening parameter
    float eps       = 0.05f;  // Center-surround threshold
    float sat       = 0.8f;   // Color saturation exponent
    int num_scales  = 8;      // Multi-scale Gaussian levels
    float fps       = 24.0f;  // Source frame rate (for temporal decay)
    float tau       = 0.5f;   // Temporal smoothing time constant (seconds)
    float cut_thresh= 1.0f;   // Log-luminance jump threshold for scene-cut reset
};

struct FrameStats {
    int frame       = 0;
    double lw_avg   = 0.0;
    double lw_smooth= 0.0;
    double ms_total = 0.0;
    double ms_gauss = 0.0;
    double flicker  = 0.0;    // Mean abs frame-to-frame output luminance delta
};
