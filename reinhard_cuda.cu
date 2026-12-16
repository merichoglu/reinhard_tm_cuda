#include "reinhard_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static constexpr float kDelta = 1e-4f;
static constexpr float kSigma0 = 0.35f;
static constexpr float kScaleRatio = 1.6f;
static constexpr float kMotionSigma = 0.25f;
static constexpr int kReduceBlocks = 256;
static constexpr int kReduceThreads = 256;
static constexpr int kMaxRadius = 64;

__constant__ float c_kernel[2 * kMaxRadius + 1];

static void check_cuda(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", file, line, cudaGetErrorString(err));
        std::exit(1);
    }
}

#define CUDA_CHECK(call) check_cuda((call), __FILE__, __LINE__)

__device__ static inline float d_clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ static inline uint8_t d_linear_to_srgb8(float c) {
    c = d_clampf(c, 0.0f, 1.0f);
    float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
    int v = static_cast<int>(d_clampf(s, 0.0f, 1.0f) * 255.0f + 0.5f);
    return static_cast<uint8_t>(v);
}

__global__ static void rgb_to_lum_reduce_kernel(
    const float* rgb_in,
    float* lum,
    double* block_sum,
    float* block_max,
    int n
) {
    __shared__ double s_sum[kReduceThreads];
    __shared__ float s_max[kReduceThreads];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    double local_sum = 0.0;
    float local_max = 0.0f;

    for (int i = idx; i < n; i += stride) {
        float r = rgb_in[i * 3 + 0];
        float g = rgb_in[i * 3 + 1];
        float b = rgb_in[i * 3 + 2];
        float lw = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        if (lw < 0.0f) {
            lw = 0.0f;
        }
        lum[i] = lw;
        local_sum += static_cast<double>(logf(kDelta + lw));
        if (lw > local_max) {
            local_max = lw;
        }
    }

    s_sum[tid] = local_sum;
    s_max[tid] = local_max;
    __syncthreads();

    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step) {
            s_sum[tid] += s_sum[tid + step];
            if (s_max[tid + step] > s_max[tid]) {
                s_max[tid] = s_max[tid + step];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_sum[blockIdx.x] = s_sum[0];
        block_max[blockIdx.x] = s_max[0];
    }
}

__global__ static void scale_lum_kernel(const float* lum, float* lum_scaled, float scale_factor, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        lum_scaled[i] = lum[i] * scale_factor;
    }
}

__global__ static void global_tm_kernel(
    const float* rgb_in,
    const float* lum,
    const float* lum_scaled,
    uint8_t* rgb_out,
    float inv_lw2,
    float sat,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }

    float L = lum_scaled[i];
    float ld = (L * (1.0f + L * inv_lw2)) / (1.0f + L);
    float lw = lum[i];

    if (lw > 1e-6f) {
        float r = powf(fmaxf(rgb_in[i * 3 + 0], 0.0f) / lw, sat) * ld;
        float g = powf(fmaxf(rgb_in[i * 3 + 1], 0.0f) / lw, sat) * ld;
        float b = powf(fmaxf(rgb_in[i * 3 + 2], 0.0f) / lw, sat) * ld;
        rgb_out[i * 3 + 0] = d_linear_to_srgb8(r);
        rgb_out[i * 3 + 1] = d_linear_to_srgb8(g);
        rgb_out[i * 3 + 2] = d_linear_to_srgb8(b);
    } else {
        rgb_out[i * 3 + 0] = 0;
        rgb_out[i * 3 + 1] = 0;
        rgb_out[i * 3 + 2] = 0;
    }
}

__global__ static void gauss_h_kernel(const float* src, float* dst, int w, int h, int radius) {
    extern __shared__ float smem[];

    int y = blockIdx.y;
    if (y >= h) {
        return;
    }

    int base_x = blockIdx.x * blockDim.x;
    int tile_len = blockDim.x + 2 * radius;
    int row = y * w;

    for (int s = threadIdx.x; s < tile_len; s += blockDim.x) {
        int gx = base_x + s - radius;
        if (gx < 0) {
            gx = 0;
        } else if (gx >= w) {
            gx = w - 1;
        }
        smem[s] = src[row + gx];
    }
    __syncthreads();

    int x = base_x + threadIdx.x;
    if (x < w) {
        float acc = 0.0f;
        int center = threadIdx.x + radius;
        for (int d = -radius; d <= radius; ++d) {
            acc += smem[center + d] * c_kernel[d + radius];
        }
        dst[row + x] = acc;
    }
}

__global__ static void gauss_v_kernel(const float* src, float* dst, int w, int h, int radius) {
    extern __shared__ float smem[];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int base_y = blockIdx.y * blockDim.y;
    int tile_h = blockDim.y + 2 * radius;
    int gx = (x < w) ? x : (w - 1);

    for (int sy = threadIdx.y; sy < tile_h; sy += blockDim.y) {
        int gy = base_y + sy - radius;
        if (gy < 0) {
            gy = 0;
        } else if (gy >= h) {
            gy = h - 1;
        }
        smem[sy * blockDim.x + threadIdx.x] = src[gy * w + gx];
    }
    __syncthreads();

    int y = base_y + threadIdx.y;
    if (x < w && y < h) {
        float acc = 0.0f;
        int center_y = threadIdx.y + radius;
        for (int d = -radius; d <= radius; ++d) {
            acc += smem[(center_y + d) * blockDim.x + threadIdx.x] * c_kernel[d + radius];
        }
        dst[y * w + x] = acc;
    }
}

__global__ static void local_tm_kernel(
    const float* rgb_in,
    const float* lum,
    const float* lum_scaled,
    const float* scales,
    float* prev_lum,
    float* prev_v1,
    uint8_t* rgb_out,
    int n,
    int num_scales,
    float pow2_phi_a,
    float eps,
    float sat,
    float beta,
    int smooth_local,
    int local_has_prev
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }

    size_t stride = static_cast<size_t>(n);
    float v1_star = scales[static_cast<size_t>(num_scales - 1) * stride + i];
    float prev_abs_v = 0.0f;
    float s = 1.0f;

    for (int k = 0; k < num_scales; ++k) {
        float v1 = scales[static_cast<size_t>(k) * stride + i];
        float v2 = scales[static_cast<size_t>(k + 1) * stride + i];
        float denom = pow2_phi_a / (s * s) + v1;
        float abs_v = fabsf((v1 - v2) / fmaxf(denom, 1e-6f));

        if (abs_v >= eps) {
            if (k == 0) {
                v1_star = v1;
            } else if (smooth_local) {
                float t = d_clampf((eps - prev_abs_v) / fmaxf(abs_v - prev_abs_v, 1e-6f), 0.0f, 1.0f);
                float v1_prev = scales[static_cast<size_t>(k - 1) * stride + i];
                v1_star = (1.0f - t) * v1_prev + t * v1;
            } else {
                v1_star = scales[static_cast<size_t>(k - 1) * stride + i];
            }
            break;
        }
        prev_abs_v = abs_v;
        s *= kScaleRatio;
    }

    float L = lum_scaled[i];
    float v1_used = v1_star;
    if (smooth_local && local_has_prev) {
        float diff = fabsf(logf(kDelta + L) - logf(kDelta + prev_lum[i]));
        float inv_2ms2 = 1.0f / (2.0f * kMotionSigma * kMotionSigma);
        float w_motion = expf(-(diff * diff) * inv_2ms2);
        float alpha_t = beta * w_motion;
        v1_used = alpha_t * prev_v1[i] + (1.0f - alpha_t) * v1_star;
    }

    prev_lum[i] = L;
    prev_v1[i] = v1_used;

    float ld = L / (1.0f + fmaxf(v1_used, 0.0f));
    float lw = lum[i];

    if (lw > 1e-6f) {
        float r = powf(fmaxf(rgb_in[i * 3 + 0], 0.0f) / lw, sat) * ld;
        float g = powf(fmaxf(rgb_in[i * 3 + 1], 0.0f) / lw, sat) * ld;
        float b = powf(fmaxf(rgb_in[i * 3 + 2], 0.0f) / lw, sat) * ld;
        rgb_out[i * 3 + 0] = d_linear_to_srgb8(r);
        rgb_out[i * 3 + 1] = d_linear_to_srgb8(g);
        rgb_out[i * 3 + 2] = d_linear_to_srgb8(b);
    } else {
        rgb_out[i * 3 + 0] = 0;
        rgb_out[i * 3 + 1] = 0;
        rgb_out[i * 3 + 2] = 0;
    }
}

static std::vector<float> build_gaussian_1d(float sigma, int& radius) {
    radius = static_cast<int>(std::ceil(3.0f * sigma));
    if (radius < 1) {
        radius = 1;
    }
    if (radius > kMaxRadius) {
        radius = kMaxRadius;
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

ReinhardCUDA::~ReinhardCUDA() {
    release();
}

void ReinhardCUDA::init(int w, int h, int num_scales) {
    release();

    w_ = w;
    h_ = h;
    num_scales_ = std::max(num_scales, 1);

    size_t n = static_cast<size_t>(w_) * h_;
    size_t levels = static_cast<size_t>(num_scales_ + 1);

    CUDA_CHECK(cudaMalloc(&d_rgb_in_, n * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lum_, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lum_scaled_, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_temp_, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scales_, levels * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_prev_lum_, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_prev_v1_, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_block_sum_, kReduceBlocks * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_block_max_, kReduceBlocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rgb_out_, n * 3 * sizeof(uint8_t)));

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));
    CUDA_CHECK(cudaEventCreate(&e3));
    ev_start_ = e0;
    ev_gauss_start_ = e1;
    ev_gauss_end_ = e2;
    ev_end_ = e3;

    reset();
}

void ReinhardCUDA::reset() {
    has_prev_ = false;
    has_prev_local_ = false;
    prev_log_avg_ = 0.0f;
    prev_l_white_ = 1.0f;
}

void ReinhardCUDA::process(const Image& in, const Params& p, uint8_t* out_rgb8, FrameStats& stats) {
    int S = std::max(p.num_scales, 1);
    if (in.w != w_ || in.h != h_ || S != num_scales_ || !d_rgb_in_) {
        init(in.w, in.h, S);
    }

    int n = w_ * h_;
    size_t n_sz = static_cast<size_t>(n);

    cudaEvent_t e_start = static_cast<cudaEvent_t>(ev_start_);
    cudaEvent_t e_g0 = static_cast<cudaEvent_t>(ev_gauss_start_);
    cudaEvent_t e_g1 = static_cast<cudaEvent_t>(ev_gauss_end_);
    cudaEvent_t e_end = static_cast<cudaEvent_t>(ev_end_);

    CUDA_CHECK(cudaEventRecord(e_start));
    CUDA_CHECK(cudaMemcpy(d_rgb_in_, in.rgb.data(), n_sz * 3 * sizeof(float), cudaMemcpyHostToDevice));

    rgb_to_lum_reduce_kernel<<<kReduceBlocks, kReduceThreads>>>(d_rgb_in_, d_lum_, d_block_sum_, d_block_max_, n);
    CUDA_CHECK(cudaGetLastError());

    double h_sum[kReduceBlocks];
    float h_max[kReduceBlocks];
    CUDA_CHECK(cudaMemcpy(h_sum, d_block_sum_, sizeof(h_sum), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_max, d_block_max_, sizeof(h_max), cudaMemcpyDeviceToHost));

    double log_sum = 0.0;
    float lw_max = 0.0f;
    for (int i = 0; i < kReduceBlocks; ++i) {
        log_sum += h_sum[i];
        if (h_max[i] > lw_max) {
            lw_max = h_max[i];
        }
    }

    float log_avg = static_cast<float>(log_sum / static_cast<double>(n));
    float lw_avg = std::exp(log_avg);

    bool use_temporal = (p.mode == Mode::GlobalTemporal || p.mode == Mode::LocalTemporal);
    float dt = (p.fps > 0.0f) ? (1.0f / p.fps) : (1.0f / 24.0f);
    float beta = (p.tau > 1e-4f) ? std::exp(-dt / p.tau) : 0.0f;

    bool scene_cut = !has_prev_ || (std::fabs(log_avg - prev_log_avg_) > p.cut_thresh);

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

    int threads_1d = 256;
    int blocks_1d = (n + threads_1d - 1) / threads_1d;
    float scale_factor = p.key / std::max(lw_used, 1e-6f);
    scale_lum_kernel<<<blocks_1d, threads_1d>>>(d_lum_, d_lum_scaled_, scale_factor, n);
    CUDA_CHECK(cudaGetLastError());

    float ms_gauss = 0.0f;
    bool is_local = (p.mode == Mode::Local || p.mode == Mode::LocalTemporal);

    if (!is_local) {
        float inv_lw2 = 1.0f / (l_white * l_white);
        global_tm_kernel<<<blocks_1d, threads_1d>>>(d_rgb_in_, d_lum_, d_lum_scaled_, d_rgb_out_, inv_lw2, p.sat, n);
        CUDA_CHECK(cudaGetLastError());
        has_prev_local_ = false;
    } else {
        int levels = S + 1;
        dim3 block_h(128, 1);
        dim3 grid_h((w_ + block_h.x - 1) / block_h.x, h_);
        dim3 block_v(16, 16);
        dim3 grid_v((w_ + block_v.x - 1) / block_v.x, (h_ + block_v.y - 1) / block_v.y);

        CUDA_CHECK(cudaEventRecord(e_g0));
        for (int k = 0; k < levels; ++k) {
            float sigma = kSigma0 * std::pow(kScaleRatio, static_cast<float>(k));
            int radius = 1;
            std::vector<float> kernel = build_gaussian_1d(sigma, radius);
            CUDA_CHECK(cudaMemcpyToSymbol(c_kernel, kernel.data(), kernel.size() * sizeof(float)));

            size_t smem_h = static_cast<size_t>(block_h.x + 2 * radius) * sizeof(float);
            gauss_h_kernel<<<grid_h, block_h, smem_h>>>(d_lum_scaled_, d_temp_, w_, h_, radius);

            size_t smem_v = static_cast<size_t>(block_v.x * (block_v.y + 2 * radius)) * sizeof(float);
            float* dst_level = d_scales_ + static_cast<size_t>(k) * n_sz;
            gauss_v_kernel<<<grid_v, block_v, smem_v>>>(d_temp_, dst_level, w_, h_, radius);
        }
        CUDA_CHECK(cudaEventRecord(e_g1));
        CUDA_CHECK(cudaGetLastError());

        float pow2_phi_a = std::pow(2.0f, p.phi) * p.key;
        int smooth_local = (p.mode == Mode::LocalTemporal) ? 1 : 0;
        int local_has_prev = (!scene_cut && has_prev_local_) ? 1 : 0;

        local_tm_kernel<<<blocks_1d, threads_1d>>>(
            d_rgb_in_, d_lum_, d_lum_scaled_, d_scales_,
            d_prev_lum_, d_prev_v1_, d_rgb_out_,
            n, S, pow2_phi_a, p.eps, p.sat, beta, smooth_local, local_has_prev
        );
        CUDA_CHECK(cudaGetLastError());
        has_prev_local_ = true;
    }

    CUDA_CHECK(cudaMemcpy(out_rgb8, d_rgb_out_, n_sz * 3 * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e_end));
    CUDA_CHECK(cudaEventSynchronize(e_end));

    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, e_start, e_end));
    if (is_local) {
        CUDA_CHECK(cudaEventElapsedTime(&ms_gauss, e_g0, e_g1));
    }

    has_prev_ = true;

    stats.lw_avg = lw_avg;
    stats.lw_smooth = lw_used;
    stats.ms_total = ms_total;
    stats.ms_gauss = ms_gauss;
}

void ReinhardCUDA::release() {
    if (d_rgb_in_) { cudaFree(d_rgb_in_); d_rgb_in_ = nullptr; }
    if (d_lum_) { cudaFree(d_lum_); d_lum_ = nullptr; }
    if (d_lum_scaled_) { cudaFree(d_lum_scaled_); d_lum_scaled_ = nullptr; }
    if (d_temp_) { cudaFree(d_temp_); d_temp_ = nullptr; }
    if (d_scales_) { cudaFree(d_scales_); d_scales_ = nullptr; }
    if (d_prev_lum_) { cudaFree(d_prev_lum_); d_prev_lum_ = nullptr; }
    if (d_prev_v1_) { cudaFree(d_prev_v1_); d_prev_v1_ = nullptr; }
    if (d_block_sum_) { cudaFree(d_block_sum_); d_block_sum_ = nullptr; }
    if (d_block_max_) { cudaFree(d_block_max_); d_block_max_ = nullptr; }
    if (d_rgb_out_) { cudaFree(d_rgb_out_); d_rgb_out_ = nullptr; }

    if (ev_start_) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_start_)); ev_start_ = nullptr; }
    if (ev_gauss_start_) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_gauss_start_)); ev_gauss_start_ = nullptr; }
    if (ev_gauss_end_) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_gauss_end_)); ev_gauss_end_ = nullptr; }
    if (ev_end_) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_end_)); ev_end_ = nullptr; }

    w_ = 0;
    h_ = 0;
    num_scales_ = 0;
}
