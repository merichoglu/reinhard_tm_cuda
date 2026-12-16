#include "reinhard.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline uint8_t to_srgb8(float c) {
    c = clampf(c, 0.0f, 1.0f);
    float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(clampf(s, 0.0f, 1.0f) * 255.0f + 0.5f);
}

static void blur_separable(
    const std::vector<float>& src,
    std::vector<float>& tmp,
    float* dst,
    int w,
    int h,
    const std::vector<float>& k,
    int rad
) {
    for (int y = 0; y < h; ++y) {
        int row = y * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int d = -rad; d <= rad; ++d) {
                int sx = std::min(std::max(x + d, 0), w - 1);
                acc += src[row + sx] * k[d + rad];
            }
            tmp[row + x] = acc;
        }
    }
    for (int y = 0; y < h; ++y) {
        int row = y * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int d = -rad; d <= rad; ++d) {
                int sy = std::min(std::max(y + d, 0), h - 1);
                acc += tmp[sy * w + x] * k[d + rad];
            }
            dst[row + x] = acc;
        }
    }
}

static inline void write_rgb(const float* in_rgb, float lw, float ld, float sat, uint8_t* out_rgb) {
    if (lw > 1e-6f) {
        for (int c = 0; c < 3; ++c) {
            out_rgb[c] = to_srgb8(std::pow(std::max(in_rgb[c], 0.0f) / lw, sat) * ld);
        }
    } else {
        out_rgb[0] = out_rgb[1] = out_rgb[2] = 0;
    }
}

void run_cpu(const Image& in, const Params& p, CPUState& st, uint8_t* out_rgb8, Stats& stats) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    int w = in.w, h = in.h;
    size_t n = static_cast<size_t>(w) * h;
    std::vector<float> lum(n);
    double log_sum = 0.0;
    float lw_max = 0.0f;

    for (size_t i = 0; i < n; ++i) {
        float lw = 0.2126f * in.rgb[i * 3 + 0] + 0.7152f * in.rgb[i * 3 + 1] + 0.0722f * in.rgb[i * 3 + 2];
        if (lw < 0.0f) lw = 0.0f;
        lum[i] = lw;
        log_sum += std::log(kDelta + lw);
        if (lw > lw_max) lw_max = lw;
    }

    float log_avg = static_cast<float>(log_sum / static_cast<double>(n));
    float lw_avg = std::exp(log_avg);
    bool temporal = (p.mode == 1 || p.mode == 3);
    float beta = (p.tau > 1e-4f) ? std::exp(-(1.0f / p.fps) / p.tau) : 0.0f;
    bool cut = !st.has_prev || (st.prev_n != n) || (std::fabs(log_avg - st.prev_log_avg) > p.cut_thresh);

    float smooth_log = (temporal && !cut) ? (beta * st.prev_log_avg + (1.0f - beta) * log_avg) : log_avg;
    float lw_used = std::exp(smooth_log);
    float raw_white = std::max((p.key / lw_used) * lw_max, 1e-4f);
    float l_white = (temporal && !cut) ? (beta * st.prev_l_white + (1.0f - beta) * raw_white) : raw_white;

    st.prev_log_avg = smooth_log;
    st.prev_l_white = l_white;

    float scale = p.key / std::max(lw_used, 1e-6f);
    double ms_gauss = 0.0;

    if (p.mode < 2) {
        float inv_lw2 = 1.0f / (l_white * l_white);
        for (size_t i = 0; i < n; ++i) {
            float L = lum[i] * scale;
            float ld = (L * (1.0f + L * inv_lw2)) / (1.0f + L);
            write_rgb(&in.rgb[i * 3], lum[i], ld, p.sat, &out_rgb8[i * 3]);
        }
        st.prev_lum.clear();
    } else {
        std::vector<float> lum_s(n), tmp(n);
        for (size_t i = 0; i < n; ++i) lum_s[i] = lum[i] * scale;

        /* V2(k) reuses V1(k + 1) because alpha2 = 1.6 * alpha1. */
        int S = p.scales;
        std::vector<float> pyr(static_cast<size_t>(S + 1) * n);

        auto g0 = Clock::now();
        for (int k = 0; k <= S; ++k) {
            int rad = 1;
            float sigma = kSigma0 * std::pow(kScaleRatio, static_cast<float>(k));
            std::vector<float> kern = make_gaussian_1d(sigma, rad);
            blur_separable(lum_s, tmp, &pyr[static_cast<size_t>(k) * n], w, h, kern, rad);
        }
        ms_gauss = std::chrono::duration<double, std::milli>(Clock::now() - g0).count();

        bool local_prev = !cut && (st.prev_lum.size() == n);
        if (st.prev_lum.size() != n) {
            st.prev_lum.assign(n, 0.0f);
            st.prev_v1.assign(n, 0.0f);
        }

        float pow2_phi_a = std::pow(2.0f, p.phi) * p.key;
        float inv_2ms2 = 1.0f / (2.0f * kMotionSigma * kMotionSigma);
        bool smooth_local = (p.mode == 3);

        for (size_t i = 0; i < n; ++i) {
            float v1_star = pyr[static_cast<size_t>(S - 1) * n + i];
            float prev_abs_v = 0.0f;
            float s = 1.0f;

            for (int k = 0; k < S; ++k) {
                float v1 = pyr[static_cast<size_t>(k) * n + i];
                float v2 = pyr[static_cast<size_t>(k + 1) * n + i];
                float abs_v = std::fabs((v1 - v2) / std::max(pow2_phi_a / (s * s) + v1, 1e-6f));
                if (abs_v >= p.eps) {
                    if (k == 0) {
                        v1_star = v1;
                    } else if (smooth_local) {
                        /* Continuous scale blend avoids discrete scale-jump flicker. */
                        float t = clampf((p.eps - prev_abs_v) / std::max(abs_v - prev_abs_v, 1e-6f), 0.0f, 1.0f);
                        v1_star = (1.0f - t) * pyr[static_cast<size_t>(k - 1) * n + i] + t * v1;
                    } else {
                        v1_star = pyr[static_cast<size_t>(k - 1) * n + i];
                    }
                    break;
                }
                prev_abs_v = abs_v;
                s *= kScaleRatio;
            }

            float L = lum_s[i];
            float v1_used = v1_star;
            if (smooth_local && local_prev) {
                /* Motion weight prevents ghosting across moving edges. */
                float diff = std::fabs(std::log(kDelta + L) - std::log(kDelta + st.prev_lum[i]));
                float a_t = beta * std::exp(-(diff * diff) * inv_2ms2);
                v1_used = a_t * st.prev_v1[i] + (1.0f - a_t) * v1_star;
            }
            st.prev_lum[i] = L;
            st.prev_v1[i] = v1_used;

            float ld = L / (1.0f + std::max(v1_used, 0.0f));
            write_rgb(&in.rgb[i * 3], lum[i], ld, p.sat, &out_rgb8[i * 3]);
        }
    }

    st.has_prev = true;
    st.prev_n = n;
    stats.lw_avg = lw_avg;
    stats.lw_smooth = lw_used;
    stats.ms_total = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    stats.ms_gauss = ms_gauss;
}
