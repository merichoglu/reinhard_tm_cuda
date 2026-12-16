#include "reinhard_cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

static constexpr float kDelta = 1e-4f;
static constexpr float kSigma0 = 0.35f;
static constexpr float kScaleRatio = 1.6f;
static constexpr float kMotionSigma = 0.25f;

static inline float clampf(float x, float lo, float hi) {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

static inline uint8_t linear_to_srgb8(float c) {
    c = clampf(c, 0.0f, 1.0f);
    float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    int v = static_cast<int>(clampf(s, 0.0f, 1.0f) * 255.0f + 0.5f);
    return static_cast<uint8_t>(v);
}

static std::vector<float> make_gaussian_1d(float sigma, int& radius) {
    radius = static_cast<int>(std::ceil(3.0f * sigma));
    if (radius < 1) {
        radius = 1;
    }
    if (radius > 64) {
        radius = 64;
    }

    int len = 2 * radius + 1;
    std::vector<float> k(len);
    float sum = 0.0f;
    float inv2s2 = 1.0f / (2.0f * sigma * sigma);

    for (int d = -radius; d <= radius; ++d) {
        float w = std::exp(-static_cast<float>(d * d) * inv2s2);
        k[d + radius] = w;
        sum += w;
    }
    for (int i = 0; i < len; ++i) {
        k[i] /= sum;
    }
    return k;
}

static void gaussian_blur_separable(
    const std::vector<float>& src,
    std::vector<float>& tmp,
    float* dst,
    int w,
    int h,
    const std::vector<float>& kernel,
    int radius
) {
    for (int y = 0; y < h; ++y) {
        int row = y * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int d = -radius; d <= radius; ++d) {
                int sx = x + d;
                if (sx < 0) {
                    sx = 0;
                } else if (sx >= w) {
                    sx = w - 1;
                }
                acc += src[row + sx] * kernel[d + radius];
            }
            tmp[row + x] = acc;
        }
    }

    for (int y = 0; y < h; ++y) {
        int row = y * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int d = -radius; d <= radius; ++d) {
                int sy = y + d;
                if (sy < 0) {
                    sy = 0;
                } else if (sy >= h) {
                    sy = h - 1;
                }
                acc += tmp[sy * w + x] * kernel[d + radius];
            }
            dst[row + x] = acc;
        }
    }
}

void ReinhardCPU::reset() {
    has_prev_ = false;
    prev_n_ = 0;
    prev_log_avg_ = 0.0f;
    prev_l_white_ = 1.0f;
    prev_lum_.clear();
    prev_v1_.clear();
}

void ReinhardCPU::process(const Image& in, const Params& p, uint8_t* out_rgb8, FrameStats& stats) {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();

    int w = in.w;
    int h = in.h;
    size_t n = static_cast<size_t>(w) * h;

    std::vector<float> lum(n);
    double log_sum = 0.0;
    float lw_max = 0.0f;

    for (size_t i = 0; i < n; ++i) {
        float r = in.rgb[i * 3 + 0];
        float g = in.rgb[i * 3 + 1];
        float b = in.rgb[i * 3 + 2];
        float lw = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        if (lw < 0.0f) {
            lw = 0.0f;
        }
        lum[i] = lw;
        log_sum += std::log(kDelta + lw);
        if (lw > lw_max) {
            lw_max = lw;
        }
    }

    float log_avg = static_cast<float>(log_sum / static_cast<double>(n));
    float lw_avg = std::exp(log_avg);

    bool use_temporal = (p.mode == Mode::GlobalTemporal || p.mode == Mode::LocalTemporal);
    float dt = (p.fps > 0.0f) ? (1.0f / p.fps) : (1.0f / 24.0f);
    float beta = (p.tau > 1e-4f) ? std::exp(-dt / p.tau) : 0.0f;

    bool size_changed = (prev_n_ != n);
    bool scene_cut = !has_prev_ || size_changed || (std::fabs(log_avg - prev_log_avg_) > p.cut_thresh);

    float smooth_log_avg = log_avg;
    if (use_temporal && !scene_cut) {
        smooth_log_avg = beta * prev_log_avg_ + (1.0f - beta) * log_avg;
    }
    float lw_used = std::exp(smooth_log_avg);

    float raw_l_white = (p.l_white > 0.0f) ? p.l_white : std::max((p.key / lw_used) * lw_max, 1e-4f);
    float l_white = raw_l_white;
    if (use_temporal && !scene_cut) {
        l_white = beta * prev_l_white_ + (1.0f - beta) * raw_l_white;
    }

    prev_log_avg_ = smooth_log_avg;
    prev_l_white_ = l_white;

    float scale_factor = p.key / std::max(lw_used, 1e-6f);
    std::vector<float> lum_scaled(n);
    for (size_t i = 0; i < n; ++i) {
        lum_scaled[i] = lum[i] * scale_factor;
    }

    double ms_gauss = 0.0;
    bool is_local = (p.mode == Mode::Local || p.mode == Mode::LocalTemporal);

    if (!is_local) {
        float inv_lw2 = 1.0f / (l_white * l_white);
        for (size_t i = 0; i < n; ++i) {
            float L = lum_scaled[i];
            float ld = (L * (1.0f + L * inv_lw2)) / (1.0f + L);
            float lw = lum[i];

            if (lw > 1e-6f) {
                float r = std::pow(std::max(in.rgb[i * 3 + 0], 0.0f) / lw, p.sat) * ld;
                float g = std::pow(std::max(in.rgb[i * 3 + 1], 0.0f) / lw, p.sat) * ld;
                float b = std::pow(std::max(in.rgb[i * 3 + 2], 0.0f) / lw, p.sat) * ld;
                out_rgb8[i * 3 + 0] = linear_to_srgb8(r);
                out_rgb8[i * 3 + 1] = linear_to_srgb8(g);
                out_rgb8[i * 3 + 2] = linear_to_srgb8(b);
            } else {
                out_rgb8[i * 3 + 0] = 0;
                out_rgb8[i * 3 + 1] = 0;
                out_rgb8[i * 3 + 2] = 0;
            }
        }
        prev_lum_.clear();
    } else {
        int S = std::max(p.num_scales, 1);
        int levels = S + 1; /* V2(k) reuses V1(k + 1) because alpha2 = 1.6 * alpha1. */
        std::vector<float> scales(static_cast<size_t>(levels) * n);
        std::vector<float> tmp(n);

        auto t_g0 = Clock::now();
        for (int k = 0; k < levels; ++k) {
            float sigma = kSigma0 * std::pow(kScaleRatio, static_cast<float>(k));
            int radius = 1;
            std::vector<float> kernel = make_gaussian_1d(sigma, radius);
            gaussian_blur_separable(lum_scaled, tmp, &scales[static_cast<size_t>(k) * n], w, h, kernel, radius);
        }
        auto t_g1 = Clock::now();
        ms_gauss = std::chrono::duration<double, std::milli>(t_g1 - t_g0).count();

        bool local_has_prev = !scene_cut && (prev_lum_.size() == n);
        if (prev_lum_.size() != n) {
            prev_lum_.assign(n, 0.0f);
            prev_v1_.assign(n, 0.0f);
        }

        float pow2_phi_a = std::pow(2.0f, p.phi) * p.key;
        float inv_2ms2 = 1.0f / (2.0f * kMotionSigma * kMotionSigma);
        bool smooth_local = (p.mode == Mode::LocalTemporal);

        for (size_t i = 0; i < n; ++i) {
            float v1_star = scales[static_cast<size_t>(S - 1) * n + i];
            float prev_abs_v = 0.0f;

            for (int k = 0; k < S; ++k) {
                float v1 = scales[static_cast<size_t>(k) * n + i];
                float v2 = scales[static_cast<size_t>(k + 1) * n + i];
                float s = std::pow(kScaleRatio, static_cast<float>(k));
                float denom = pow2_phi_a / (s * s) + v1;
                float abs_v = std::fabs((v1 - v2) / std::max(denom, 1e-6f));

                if (abs_v >= p.eps) {
                    if (k == 0) {
                        v1_star = v1;
                    } else if (smooth_local) {
                        /* Blend adjacent scales so pixels do not snap abruptly across frames. */
                        float t = clampf((p.eps - prev_abs_v) / std::max(abs_v - prev_abs_v, 1e-6f), 0.0f, 1.0f);
                        float v1_prev = scales[static_cast<size_t>(k - 1) * n + i];
                        v1_star = (1.0f - t) * v1_prev + t * v1;
                    } else {
                        v1_star = scales[static_cast<size_t>(k - 1) * n + i];
                    }
                    break;
                }
                prev_abs_v = abs_v;
            }

            float L = lum_scaled[i];
            float v1_used = v1_star;
            if (smooth_local && local_has_prev) {
                /* Downweight temporal blending on moving edges to avoid ghosting. */
                float diff = std::fabs(std::log(kDelta + L) - std::log(kDelta + prev_lum_[i]));
                float w_motion = std::exp(-(diff * diff) * inv_2ms2);
                float alpha_t = beta * w_motion;
                v1_used = alpha_t * prev_v1_[i] + (1.0f - alpha_t) * v1_star;
            }

            prev_lum_[i] = L;
            prev_v1_[i] = v1_used;

            float ld = L / (1.0f + std::max(v1_used, 0.0f));
            float lw = lum[i];

            if (lw > 1e-6f) {
                float r = std::pow(std::max(in.rgb[i * 3 + 0], 0.0f) / lw, p.sat) * ld;
                float g = std::pow(std::max(in.rgb[i * 3 + 1], 0.0f) / lw, p.sat) * ld;
                float b = std::pow(std::max(in.rgb[i * 3 + 2], 0.0f) / lw, p.sat) * ld;
                out_rgb8[i * 3 + 0] = linear_to_srgb8(r);
                out_rgb8[i * 3 + 1] = linear_to_srgb8(g);
                out_rgb8[i * 3 + 2] = linear_to_srgb8(b);
            } else {
                out_rgb8[i * 3 + 0] = 0;
                out_rgb8[i * 3 + 1] = 0;
                out_rgb8[i * 3 + 2] = 0;
            }
        }
    }

    has_prev_ = true;
    prev_n_ = n;

    auto t_end = Clock::now();
    stats.lw_avg = lw_avg;
    stats.lw_smooth = lw_used;
    stats.ms_total = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    stats.ms_gauss = ms_gauss;
}
