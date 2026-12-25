#include "reinhard.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static constexpr int kRedBlocks = 256;
static constexpr int kRedThreads = 256;

__constant__ float c_kernel[2 * kMaxRadius + 1];

#define CUDA_CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        std::exit(1); \
    } \
} while (0)

__device__ static inline uint8_t d_to_srgb8(float c) {
    c = fminf(fmaxf(c, 0.0f), 1.0f);
    float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(fminf(fmaxf(s, 0.0f), 1.0f) * 255.0f + 0.5f);
}

__device__ static inline void d_write_rgb(const float* in_rgb, float lw, float ld, float sat, uint8_t* out) {
    if (lw > 1e-6f) {
        out[0] = d_to_srgb8(powf(fmaxf(in_rgb[0], 0.0f) / lw, sat) * ld);
        out[1] = d_to_srgb8(powf(fmaxf(in_rgb[1], 0.0f) / lw, sat) * ld);
        out[2] = d_to_srgb8(powf(fmaxf(in_rgb[2], 0.0f) / lw, sat) * ld);
    } else {
        out[0] = out[1] = out[2] = 0;
    }
}

__global__ static void lum_reduce_kernel(const float* rgb, float* lum, double* bsum, float* bmax, int n) {
    __shared__ double s_sum[kRedThreads];
    __shared__ float s_max[kRedThreads];

    int tid = threadIdx.x;
    double lsum = 0.0;
    float lmax = 0.0f;

    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
        float lw = 0.2126f * rgb[i * 3 + 0] + 0.7152f * rgb[i * 3 + 1] + 0.0722f * rgb[i * 3 + 2];
        if (lw < 0.0f) lw = 0.0f;
        lum[i] = lw;
        lsum += static_cast<double>(logf(kDelta + lw));
        if (lw > lmax) lmax = lw;
    }
    s_sum[tid] = lsum;
    s_max[tid] = lmax;
    __syncthreads();

    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step) {
            s_sum[tid] += s_sum[tid + step];
            if (s_max[tid + step] > s_max[tid]) s_max[tid] = s_max[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        bsum[blockIdx.x] = s_sum[0];
        bmax[blockIdx.x] = s_max[0];
    }
}

__global__ static void scale_lum_kernel(const float* lum, float* out, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = lum[i] * scale;
}

__global__ static void global_tm_kernel(const float* rgb, const float* lum, uint8_t* out, float scale, float inv_lw2, float sat, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lw = lum[i];
    float L = lw * scale;
    float ld = (L * (1.0f + L * inv_lw2)) / (1.0f + L);
    d_write_rgb(&rgb[i * 3], lw, ld, sat, &out[i * 3]);
}

__global__ static void gauss_h_kernel(const float* src, float* dst, int w, int h, int rad) {
    extern __shared__ float smem[];
    int y = blockIdx.y;
    if (y >= h) return;

    int bx = blockIdx.x * blockDim.x;
    int tile = blockDim.x + 2 * rad;
    int row = y * w;
    for (int s = threadIdx.x; s < tile; s += blockDim.x) {
        int gx = min(max(bx + s - rad, 0), w - 1);
        smem[s] = src[row + gx];
    }
    __syncthreads();

    int x = bx + threadIdx.x;
    if (x < w) {
        float acc = 0.0f;
        int c = threadIdx.x + rad;
        for (int d = -rad; d <= rad; ++d) acc += smem[c + d] * c_kernel[d + rad];
        dst[row + x] = acc;
    }
}

__global__ static void gauss_v_kernel(const float* src, float* dst, int w, int h, int rad) {
    extern __shared__ float smem[];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int by = blockIdx.y * blockDim.y;
    int tile_h = blockDim.y + 2 * rad;
    int gx = min(x, w - 1);

    for (int sy = threadIdx.y; sy < tile_h; sy += blockDim.y) {
        int gy = min(max(by + sy - rad, 0), h - 1);
        smem[sy * blockDim.x + threadIdx.x] = src[gy * w + gx];
    }
    __syncthreads();

    int y = by + threadIdx.y;
    if (x < w && y < h) {
        float acc = 0.0f;
        int cy = threadIdx.y + rad;
        for (int d = -rad; d <= rad; ++d) acc += smem[(cy + d) * blockDim.x + threadIdx.x] * c_kernel[d + rad];
        dst[y * w + x] = acc;
    }
}

__global__ static void local_tm_kernel(
    const float* rgb, const float* lum, const float* lum_s, const float* pyr,
    float* prev_lum, float* prev_v1, uint8_t* out,
    int n, int S, float pow2_phi_a, float eps, float sat, float beta, int smooth_local, int local_prev
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    size_t st = static_cast<size_t>(n);
    float v1_star = pyr[static_cast<size_t>(S - 1) * st + i];
    float prev_abs_v = 0.0f;
    float s = 1.0f;

    for (int k = 0; k < S; ++k) {
        float v1 = pyr[static_cast<size_t>(k) * st + i];
        float v2 = pyr[static_cast<size_t>(k + 1) * st + i];
        float abs_v = fabsf((v1 - v2) / fmaxf(pow2_phi_a / (s * s) + v1, 1e-6f));
        if (abs_v >= eps) {
            if (k == 0) {
                v1_star = v1;
            } else if (smooth_local) {
                float t = fminf(fmaxf((eps - prev_abs_v) / fmaxf(abs_v - prev_abs_v, 1e-6f), 0.0f), 1.0f);
                v1_star = (1.0f - t) * pyr[static_cast<size_t>(k - 1) * st + i] + t * v1;
            } else {
                v1_star = pyr[static_cast<size_t>(k - 1) * st + i];
            }
            break;
        }
        prev_abs_v = abs_v;
        s *= kScaleRatio;
    }

    float L = lum_s[i];
    float v1_used = v1_star;
    if (smooth_local && local_prev) {
        float diff = fabsf(logf(kDelta + L) - logf(kDelta + prev_lum[i]));
        float a_t = beta * expf(-(diff * diff) / (2.0f * kMotionSigma * kMotionSigma));
        v1_used = a_t * prev_v1[i] + (1.0f - a_t) * v1_star;
    }
    prev_lum[i] = L;
    prev_v1[i] = v1_used;

    float ld = L / (1.0f + fmaxf(v1_used, 0.0f));
    d_write_rgb(&rgb[i * 3], lum[i], ld, sat, &out[i * 3]);
}

void free_cuda(CUDAState& st) {
    cudaFree(st.d_rgb_in);
    cudaFree(st.d_lum);
    cudaFree(st.d_lum_scaled);
    cudaFree(st.d_tmp);
    cudaFree(st.d_scales);
    cudaFree(st.d_prev_lum);
    cudaFree(st.d_prev_v1);
    cudaFree(st.d_bsum);
    cudaFree(st.d_bmax);
    cudaFree(st.d_rgb_out);
    st = CUDAState{};
}

static void ensure_buffers(CUDAState& st, int w, int h, int S) {
    if (st.d_rgb_in && st.w == w && st.h == h && st.scales == S) return;
    free_cuda(st);
    st.w = w;
    st.h = h;
    st.scales = S;
    size_t n = static_cast<size_t>(w) * h;
    CUDA_CHECK(cudaMalloc(&st.d_rgb_in, n * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.d_lum, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.d_lum_scaled, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.d_tmp, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.d_scales, static_cast<size_t>(S + 1) * n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.d_prev_lum, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.d_prev_v1, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.d_bsum, kRedBlocks * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&st.d_bmax, kRedBlocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st.d_rgb_out, n * 3 * sizeof(uint8_t)));
}

void run_cuda(const Image& in, const Params& p, CUDAState& st, uint8_t* out_rgb8, Stats& stats) {
    ensure_buffers(st, in.w, in.h, p.scales);
    int n = in.w * in.h;
    size_t n_sz = static_cast<size_t>(n);

    cudaEvent_t e0, g0, g1, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&g0));
    CUDA_CHECK(cudaEventCreate(&g1));
    CUDA_CHECK(cudaEventCreate(&e1));

    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(st.d_rgb_in, in.rgb.data(), n_sz * 3 * sizeof(float), cudaMemcpyHostToDevice));
    lum_reduce_kernel<<<kRedBlocks, kRedThreads>>>(st.d_rgb_in, st.d_lum, st.d_bsum, st.d_bmax, n);

    double h_sum[kRedBlocks];
    float h_max[kRedBlocks];
    CUDA_CHECK(cudaMemcpy(h_sum, st.d_bsum, sizeof(h_sum), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_max, st.d_bmax, sizeof(h_max), cudaMemcpyDeviceToHost));

    double log_sum = 0.0;
    float lw_max = 0.0f;
    for (int i = 0; i < kRedBlocks; ++i) {
        log_sum += h_sum[i];
        if (h_max[i] > lw_max) lw_max = h_max[i];
    }

    float log_avg = static_cast<float>(log_sum / static_cast<double>(n));
    float lw_avg = std::exp(log_avg);
    bool temporal = (p.mode == 1 || p.mode == 3);
    float beta = (p.tau > 1e-4f) ? std::exp(-(1.0f / p.fps) / p.tau) : 0.0f;
    bool cut = !st.has_prev || (std::fabs(log_avg - st.prev_log_avg) > p.cut_thresh);

    float smooth_log = (temporal && !cut) ? (beta * st.prev_log_avg + (1.0f - beta) * log_avg) : log_avg;
    float lw_used = std::exp(smooth_log);
    float raw_white = std::max((p.key / lw_used) * lw_max, 1e-4f);
    float l_white = (temporal && !cut) ? (beta * st.prev_l_white + (1.0f - beta) * raw_white) : raw_white;

    st.prev_log_avg = smooth_log;
    st.prev_l_white = l_white;

    float scale = p.key / std::max(lw_used, 1e-6f);
    int blocks = (n + 255) / 256;
    float ms_gauss = 0.0f;

    if (p.mode < 2) {
        global_tm_kernel<<<blocks, 256>>>(st.d_rgb_in, st.d_lum, st.d_rgb_out, scale, 1.0f / (l_white * l_white), p.sat, n);
        st.has_prev_local = false;
    } else {
        scale_lum_kernel<<<blocks, 256>>>(st.d_lum, st.d_lum_scaled, scale, n);

        dim3 bh(128, 1), gh((in.w + 127) / 128, in.h);
        dim3 bv(16, 16), gv((in.w + 15) / 16, (in.h + 15) / 16);

        CUDA_CHECK(cudaEventRecord(g0));
        for (int k = 0; k <= p.scales; ++k) {
            int rad = 1;
            float sigma = kSigma0 * std::pow(kScaleRatio, static_cast<float>(k));
            std::vector<float> kern = make_gaussian_1d(sigma, rad);
            CUDA_CHECK(cudaMemcpyToSymbol(c_kernel, kern.data(), kern.size() * sizeof(float)));
            gauss_h_kernel<<<gh, bh, static_cast<size_t>(bh.x + 2 * rad) * sizeof(float)>>>(st.d_lum_scaled, st.d_tmp, in.w, in.h, rad);
            gauss_v_kernel<<<gv, bv, static_cast<size_t>(bv.x * (bv.y + 2 * rad)) * sizeof(float)>>>(
                st.d_tmp, st.d_scales + static_cast<size_t>(k) * n_sz, in.w, in.h, rad);
        }
        CUDA_CHECK(cudaEventRecord(g1));

        float pow2_phi_a = std::pow(2.0f, p.phi) * p.key;
        local_tm_kernel<<<blocks, 256>>>(
            st.d_rgb_in, st.d_lum, st.d_lum_scaled, st.d_scales, st.d_prev_lum, st.d_prev_v1, st.d_rgb_out,
            n, p.scales, pow2_phi_a, p.eps, p.sat, beta, (p.mode == 3) ? 1 : 0, (!cut && st.has_prev_local) ? 1 : 0
        );
        st.has_prev_local = true;
    }

    CUDA_CHECK(cudaMemcpy(out_rgb8, st.d_rgb_out, n_sz * 3 * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));

    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, e0, e1));
    if (p.mode >= 2) CUDA_CHECK(cudaEventElapsedTime(&ms_gauss, g0, g1));
    cudaEventDestroy(e0);
    cudaEventDestroy(g0);
    cudaEventDestroy(g1);
    cudaEventDestroy(e1);

    st.has_prev = true;
    stats.lw_avg = lw_avg;
    stats.lw_smooth = lw_used;
    stats.ms_total = ms_total;
    stats.ms_gauss = ms_gauss;
}
