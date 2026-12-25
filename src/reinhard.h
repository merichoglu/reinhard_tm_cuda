#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static constexpr float kDelta = 1e-4f;
static constexpr float kSigma0 = 0.35f;
static constexpr float kScaleRatio = 1.6f;
static constexpr float kMotionSigma = 0.25f;
static constexpr int kMaxRadius = 64;

struct Image {
    int w = 0;
    int h = 0;
    std::vector<float> rgb;
};

struct Params {
    int mode = 3; /* 0: global, 1: global_t, 2: local, 3: local_t */
    float key = 0.18f;
    float phi = 8.0f;
    float eps = 0.05f;
    float sat = 0.8f;
    int scales = 8;
    float fps = 24.0f;
    float tau = 0.5f;
    float cut_thresh = 1.0f;
};

struct Stats {
    double lw_avg = 0.0;
    double lw_smooth = 0.0;
    double ms_total = 0.0;
    double ms_gauss = 0.0;
    double flicker = 0.0;
};

inline std::vector<float> make_gaussian_1d(float sigma, int& radius) {
    radius = static_cast<int>(std::ceil(3.0f * sigma));
    if (radius < 1) radius = 1;
    if (radius > kMaxRadius) radius = kMaxRadius;

    int len = 2 * radius + 1;
    std::vector<float> k(len);
    float sum = 0.0f;
    float inv2s2 = 1.0f / (2.0f * sigma * sigma);
    for (int d = -radius; d <= radius; ++d) {
        k[d + radius] = std::exp(-static_cast<float>(d * d) * inv2s2);
        sum += k[d + radius];
    }
    for (int i = 0; i < len; ++i) k[i] /= sum;
    return k;
}

std::vector<std::string> list_exr(const std::string& dir);
bool load_exr(const std::string& path, Image& out);

struct VideoReader {
    FILE* pipe = nullptr;
    int w = 0, h = 0;
    float fps = 24.0f;
    bool is_pq = false;
    bool is_bt2020 = false;
    std::vector<uint16_t> raw;

    bool open(const std::string& path);
    bool read(Image& out);
    void close();
};

struct VideoWriter {
    FILE* pipe = nullptr;
    int w = 0, h = 0;

    bool open(const std::string& path, int width, int height, float fps);
    bool write(const uint8_t* rgb8);
    void close();
};

struct CPUState {
    bool has_prev = false;
    size_t prev_n = 0;
    float prev_log_avg = 0.0f;
    float prev_l_white = 1.0f;
    std::vector<float> prev_lum;
    std::vector<float> prev_v1;
};

void run_cpu(const Image& in, const Params& p, CPUState& st, uint8_t* out_rgb8, Stats& stats);

#ifndef NO_CUDA
struct CUDAState {
    int w = 0, h = 0, scales = 0;
    bool has_prev = false;
    bool has_prev_local = false;
    float prev_log_avg = 0.0f;
    float prev_l_white = 1.0f;
    float* d_rgb_in = nullptr;
    float* d_lum = nullptr;
    float* d_lum_scaled = nullptr;
    float* d_tmp = nullptr;
    float* d_scales = nullptr;
    float* d_prev_lum = nullptr;
    float* d_prev_v1 = nullptr;
    double* d_bsum = nullptr;
    float* d_bmax = nullptr;
    uint8_t* d_rgb_out = nullptr;
};

void run_cuda(const Image& in, const Params& p, CUDAState& st, uint8_t* out_rgb8, Stats& stats);
void free_cuda(CUDAState& st);
#endif
