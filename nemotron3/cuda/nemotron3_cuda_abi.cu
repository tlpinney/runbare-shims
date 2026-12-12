// nemotron3_cuda_abi.cu - Native sm_121 CUDA kernels for NVIDIA Nemotron-3 Super (120B-A12B NVFP4/FP8/BF16)
#include "runbare_nemotron3_kernels.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <dlfcn.h>
#include <mma.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NEM3_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            fprintf(stderr, "[nemotron3_cuda] CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                                              \
        }                                                                                    \
    } while (0)

__device__ __constant__ float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_storage_t s = b;
    __half_raw hr = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ float2 fp8x2_e4m3_to_f32x2(uint16_t b2) {
    __nv_fp8x2_storage_t s = b2;
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(s, __NV_E4M3);
    return __half22float2(__half2(hr));
}

__device__ __forceinline__ float2 fp4x2_e2m1_to_f32x2(uint8_t byte) {
    // Hardware-native E2M1x2 -> FP16x2 decode (zero constant-cache serialization!)
    __nv_fp4x2_storage_t s = byte;
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(s, __NV_E2M1);
    return __half22float2(__half2(hr));
}

__device__ __forceinline__ void decode16_nvfp4_f32x2(uint32_t w0, uint32_t w1, float2 wf[8]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) wf[i]     = fp4x2_e2m1_to_f32x2((w0 >> (i * 8)) & 0xFF);
    #pragma unroll
    for (int i = 0; i < 4; ++i) wf[i + 4] = fp4x2_e2m1_to_f32x2((w1 >> (i * 8)) & 0xFF);
}

__device__ __forceinline__ float dot16_decoded_bf16(const float2 wf[8], const __nv_bfloat16* x) {
    uint4 xv0 = *reinterpret_cast<const uint4*>(x);
    uint4 xv1 = *reinterpret_cast<const uint4*>(x + 8);
    const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(x2_0[i]);
        acc = fmaf(wf[i].x, xf.x, acc);
        acc = fmaf(wf[i].y, xf.y, acc);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(x2_1[i]);
        acc = fmaf(wf[i + 4].x, xf.x, acc);
        acc = fmaf(wf[i + 4].y, xf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot16_nvfp4_bf16(uint32_t w0, uint32_t w1, const __nv_bfloat16* x) {
    float2 wf[8];
    decode16_nvfp4_f32x2(w0, w1, wf);
    return dot16_decoded_bf16(wf, x);
}

__device__ __forceinline__ void decode16_nvfp4_bf16x2(uint32_t w0, uint32_t w1, __nv_bfloat162 wb[8]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) wb[i]     = __float22bfloat162_rn(fp4x2_e2m1_to_f32x2((w0 >> (i * 8)) & 0xFF));
    #pragma unroll
    for (int i = 0; i < 4; ++i) wb[i + 4] = __float22bfloat162_rn(fp4x2_e2m1_to_f32x2((w1 >> (i * 8)) & 0xFF));
}

__device__ __forceinline__ float dot16_decoded_bf16x2(const __nv_bfloat162 wb[8], const __nv_bfloat16* x) {
    uint4 xv0 = *reinterpret_cast<const uint4*>(x);
    uint4 xv1 = *reinterpret_cast<const uint4*>(x + 8);
    const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    __nv_bfloat162 acc0 = __hmul2(wb[0], x2_0[0]);
    __nv_bfloat162 acc1 = __hmul2(wb[4], x2_1[0]);
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        acc0 = __hfma2(wb[i],     x2_0[i], acc0);
        acc1 = __hfma2(wb[i + 4], x2_1[i], acc1);
    }
    float2 f0 = __bfloat1622float2(acc0);
    float2 f1 = __bfloat1622float2(acc1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__global__ void k_dequant_nvfp4_to_bf16(const uint8_t* __restrict__ W,
                                        const uint8_t* __restrict__ W_scale,
                                        __nv_bfloat16* __restrict__ out_bf16,
                                        size_t num_blocks16) {
    size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= num_blocks16) return;
    uint2 wv = *reinterpret_cast<const uint2*>(W + blk * 8);
    float sc = fp8_e4m3_to_f32(W_scale[blk]);
    uint4 o0, o1;
    __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = fp4x2_e2m1_to_f32x2((wv.x >> (i * 8)) & 0xFF);
        b0[i] = __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = fp4x2_e2m1_to_f32x2((wv.y >> (i * 8)) & 0xFF);
        b1[i] = __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
    }
    *reinterpret_cast<uint4*>(out_bf16 + blk * 16)     = o0;
    *reinterpret_cast<uint4*>(out_bf16 + blk * 16 + 8) = o1;
}

__global__ void k_dequant_fp8_to_bf16(const uint8_t* __restrict__ W,
                                      __nv_bfloat16* __restrict__ out_bf16,
                                      size_t num_blocks16) {
    size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= num_blocks16) return;
    uint4 wv = *reinterpret_cast<const uint4*>(W + blk * 16);
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv);
    uint4 o0, o1;
    __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) b0[i] = __float22bfloat162_rn(fp8x2_e4m3_to_f32x2(w16[i]));
    #pragma unroll
    for (int i = 0; i < 4; ++i) b1[i] = __float22bfloat162_rn(fp8x2_e4m3_to_f32x2(w16[i + 4]));
    *reinterpret_cast<uint4*>(out_bf16 + blk * 16)     = o0;
    *reinterpret_cast<uint4*>(out_bf16 + blk * 16 + 8) = o1;
}

// ============================================================================
// 1. Embedding, RMSNorm, Residual Add, ReLU^2
// ============================================================================

__global__ void k_embed_bf16(const __nv_bfloat16* __restrict__ embed,
                             const int32_t* __restrict__ ids,
                             __nv_bfloat16* __restrict__ out,
                             uint32_t B, uint32_t D) {
    uint32_t b = blockIdx.y;
    uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (b >= B || idx >= D) return;
    int32_t tid = ids[b];
    const uint4* src = reinterpret_cast<const uint4*>(embed + (size_t)tid * D + idx);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)b * D + idx);
    *dst = *src;
}

__global__ void k_rmsnorm_bf16(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               uint32_t B, uint32_t D, float eps) {
    uint32_t b = blockIdx.x;
    if (b >= B) return;
    const __nv_bfloat16* xb = x + (size_t)b * D;
    __nv_bfloat16* ob = out + (size_t)b * D;

    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x * 8; i < D; i += blockDim.x * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(xb + i);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(v2[j]);
            sum_sq = fmaf(f.x, f.x, sum_sq);
            sum_sq = fmaf(f.y, f.y, sum_sq);
        }
    }
    sum_sq = warp_sum(sum_sq);
    __shared__ float smem[32];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (int)(blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (uint32_t i = threadIdx.x * 8; i < D; i += blockDim.x * 8) {
        uint4 xv = *reinterpret_cast<const uint4*>(xb + i);
        uint4 wv = *reinterpret_cast<const uint4*>(w + i);
        uint4 ov;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            o2[j] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
        }
        *reinterpret_cast<uint4*>(ob + i) = ov;
    }
}

__global__ void k_residual_add_bf16(__nv_bfloat16* __restrict__ res,
                                    const __nv_bfloat16* __restrict__ delta,
                                    uint32_t n) {
    uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= n) return;
    uint4 rv = *reinterpret_cast<const uint4*>(res + i);
    uint4 dv = *reinterpret_cast<const uint4*>(delta + i);
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&rv);
    const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 rf = __bfloat1622float2(r2[j]);
        float2 df = __bfloat1622float2(d2[j]);
        r2[j] = __floats2bfloat162_rn(rf.x + df.x, rf.y + df.y);
    }
    *reinterpret_cast<uint4*>(res + i) = rv;
}

__global__ void k_relu2_bf16(__nv_bfloat16* __restrict__ x, uint32_t n) {
    uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= n) return;
    uint4 xv = *reinterpret_cast<const uint4*>(x + i);
    __nv_bfloat162* x2 = reinterpret_cast<__nv_bfloat162*>(&xv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(x2[j]);
        float a = xf.x > 0.0f ? xf.x * xf.x : 0.0f;
        float b = xf.y > 0.0f ? xf.y * xf.y : 0.0f;
        x2[j] = __floats2bfloat162_rn(a, b);
    }
    *reinterpret_cast<uint4*>(x + i) = xv;
}

// ============================================================================
// 2. Unified Linear Kernels (BF16 / FP8 E4M3 / NVFP4)
//    4 warps per block = 4 output rows per block, vectorized uint4 loads.
//    For B > 1, weight-shared across up to 4 tokens per block for 4x bandwidth reuse!
// ============================================================================

template <int BM>
__global__ void k_linear_bf16_ws(const __nv_bfloat16* __restrict__ W,
                                 const __nv_bfloat16* __restrict__ X,
                                 __nv_bfloat16* __restrict__ Y,
                                 uint32_t B, uint32_t N, uint32_t K) {
    uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5);
    uint32_t b0  = blockIdx.y * BM;
    if (row >= N || b0 >= B) return;
    uint32_t lane = threadIdx.x & 31;
    const __nv_bfloat16* wr = W + (size_t)row * K;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (uint32_t k = lane * 8; k < K; k += 256) {
        uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (b0 + m < B) {
                uint4 xv = *reinterpret_cast<const uint4*>(X + (size_t)(b0 + m) * K + k);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[m] = fmaf(wf[j].x, xf.x, acc[m]);
                    acc[m] = fmaf(wf[j].y, xf.y, acc[m]);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (b0 + m < B) {
            float s = warp_sum(acc[m]);
            if (lane == 0) Y[(size_t)(b0 + m) * N + row] = __float2bfloat16(s);
        }
    }
}

template <int BM>
__global__ void k_linear_fp8_ws(const uint8_t* __restrict__ W, float w_scale,
                                const __nv_bfloat16* __restrict__ X,
                                __nv_bfloat16* __restrict__ Y,
                                uint32_t B, uint32_t N, uint32_t K) {
    uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5);
    uint32_t b0  = blockIdx.y * BM;
    if (row >= N || b0 >= B) return;
    uint32_t lane = threadIdx.x & 31;
    const uint8_t* wr = W + (size_t)row * K;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    // 16 FP8 weights per lane per iter (512 elements per warp iter)
    for (uint32_t k = lane * 16; k < K; k += 512) {
        uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv);
        float2 wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = fp8x2_e4m3_to_f32x2(w16[j]);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (b0 + m < B) {
                const __nv_bfloat16* xm = X + (size_t)(b0 + m) * K + k;
                uint4 xv0 = *reinterpret_cast<const uint4*>(xm);
                uint4 xv1 = *reinterpret_cast<const uint4*>(xm + 8);
                const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2_0[j]);
                    acc[m] = fmaf(wf[j].x, xf.x, acc[m]);
                    acc[m] = fmaf(wf[j].y, xf.y, acc[m]);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2_1[j]);
                    acc[m] = fmaf(wf[j + 4].x, xf.x, acc[m]);
                    acc[m] = fmaf(wf[j + 4].y, xf.y, acc[m]);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (b0 + m < B) {
            float s = warp_sum(acc[m]) * w_scale;
            if (lane == 0) Y[(size_t)(b0 + m) * N + row] = __float2bfloat16(s);
        }
    }
}

template <int BM>
__global__ void k_linear_nvfp4_ws(const uint8_t* __restrict__ W,
                                  const uint8_t* __restrict__ W_scale,
                                  float w_scale2,
                                  const __nv_bfloat16* __restrict__ X,
                                  __nv_bfloat16* __restrict__ Y,
                                  uint32_t B, uint32_t N, uint32_t K) {
    uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5);
    uint32_t b0  = blockIdx.y * BM;
    if (row >= N || b0 >= B) return;
    uint32_t lane = threadIdx.x & 31;
    const uint8_t* wr = W + (size_t)row * (K >> 1);
    const uint8_t* sr = W_scale + (size_t)row * (K >> 4);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    // 32 E2M1 weights = 16 bytes (1 uint4) + 2 FP8 scales (1 uint16_t) per lane per iter!
    // Decode each 16-weight half ONCE and reuse across all BM tokens.
    for (uint32_t k = lane * 32; k < K; k += 1024) {
        uint4 wv = *reinterpret_cast<const uint4*>(wr + (k >> 1));
        uint16_t sc16 = *reinterpret_cast<const uint16_t*>(sr + (k >> 4));
        float2 sc = fp8x2_e4m3_to_f32x2(sc16);
        float2 wf[8];
        decode16_nvfp4_f32x2(wv.x, wv.y, wf);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (b0 + m < B) {
                const __nv_bfloat16* xm = X + (size_t)(b0 + m) * K + k;
                acc[m] = fmaf(sc.x, dot16_decoded_bf16(wf, xm), acc[m]);
            }
        }
        decode16_nvfp4_f32x2(wv.z, wv.w, wf);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (b0 + m < B) {
                const __nv_bfloat16* xm = X + (size_t)(b0 + m) * K + k + 16;
                acc[m] = fmaf(sc.y, dot16_decoded_bf16(wf, xm), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (b0 + m < B) {
            float s = warp_sum(acc[m]) * w_scale2;
            if (lane == 0) Y[(size_t)(b0 + m) * N + row] = __float2bfloat16(s);
        }
    }
}

// ============================================================================
// 3. LatentMoE Router (512 experts -> top-22 with sigmoid + correction bias)
// ============================================================================

__global__ void k_router_topk(const __nv_bfloat16* __restrict__ gate_w,
                              const float* __restrict__ corr_bias,
                              const __nv_bfloat16* __restrict__ X,
                              int32_t* __restrict__ out_ids,
                              float* __restrict__ out_wts,
                              uint32_t B, uint32_t E, uint32_t D,
                              uint32_t topK, float scaling_factor) {
    uint32_t b = blockIdx.x;
    if (b >= B) return;
    const __nv_bfloat16* xb = X + (size_t)b * D;

    __shared__ float s_scores[512];
    __shared__ float s_choice[512];

    // 8 warps = 256 threads; each warp computes E/8 = 64 experts
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t nwarps = blockDim.x >> 5;

    for (uint32_t e = wid; e < E; e += nwarps) {
        const __nv_bfloat16* wr = gate_w + (size_t)e * D;
        float acc = 0.0f;
        for (uint32_t k = lane * 8; k < D; k += 256) {
            uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            uint4 xv = *reinterpret_cast<const uint4*>(xb + k);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(w2[j]);
                float2 xf = __bfloat1622float2(x2[j]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float sc = 1.0f / (1.0f + expf(-acc));
            s_scores[e] = sc;
            s_choice[e] = sc + corr_bias[e];
        }
    }
    __syncthreads();

    // Thread 0 selects topK (22 of 512) - tiny O(22 * 512) in shared memory (~3 us)
    if (threadIdx.x == 0) {
        int32_t* ids_b = out_ids + (size_t)b * topK;
        float*   wts_b = out_wts + (size_t)b * topK;
        float wsum = 0.0f;
        for (uint32_t k = 0; k < topK; ++k) {
            float best_v = -1e30f;
            int32_t best_i = 0;
            for (uint32_t e = 0; e < E; ++e) {
                float v = s_choice[e];
                if (v > best_v) { best_v = v; best_i = (int32_t)e; }
            }
            s_choice[best_i] = -1e30f;
            ids_b[k] = best_i;
            float w = s_scores[best_i];
            wts_b[k] = w;
            wsum += w;
        }
        float inv = scaling_factor / (wsum + 1e-20f);
        for (uint32_t k = 0; k < topK; ++k) {
            wts_b[k] *= inv;
        }
    }
}

// ============================================================================
// 4. Fused LatentMoE NVFP4 Up+ReLU^2 (1024 -> 2688, ONE uint4 load per lane!)
//    and Down+WeightedAccum (2688 -> 1024, ZERO atomics!)
// ============================================================================

__global__ void k_moe_up_relu2_nvfp4(
    const uint8_t* __restrict__ up_w,
    const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2,
    const __nv_bfloat16* __restrict__ Z,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ inter,
    uint32_t B, uint32_t topK, uint32_t I, uint32_t L)
{
    // Grid: (ceil(I/4), topK, B), Block: 128 (4 warps)
    // Cache Z[b, 0..L-1] (2 KB for L=1024) in shared memory!
    extern __shared__ __nv_bfloat16 s_z[];
    uint32_t b = blockIdx.z;
    uint32_t slot = blockIdx.y;
    uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b >= B || slot >= topK) return;

    const __nv_bfloat16* zb = Z + (size_t)b * L;
    for (uint32_t i = threadIdx.x * 8; i < L; i += blockDim.x * 8) {
        *reinterpret_cast<uint4*>(s_z + i) = *reinterpret_cast<const uint4*>(zb + i);
    }
    __syncthreads();
    if (row >= I) return;

    int32_t e = topk_ids[(size_t)b * topK + slot];
    uint32_t lane = threadIdx.x & 31;
    const size_t w_stride = (size_t)I * (L >> 1);
    const size_t s_stride = (size_t)I * (L >> 4);
    const uint8_t* wr = up_w + (size_t)e * w_stride + (size_t)row * (L >> 1);
    const uint8_t* sr = up_s + (size_t)e * s_stride + (size_t)row * (L >> 4);

    float acc = 0.0f;
    for (uint32_t k = lane * 32; k < L; k += 1024) {
        uint4 wv = *reinterpret_cast<const uint4*>(wr + (k >> 1));
        uint16_t sc16 = *reinterpret_cast<const uint16_t*>(sr + (k >> 4));
        float2 sc = fp8x2_e4m3_to_f32x2(sc16);
        float d0 = dot16_nvfp4_bf16(wv.x, wv.y, s_z + k);
        float d1 = dot16_nvfp4_bf16(wv.z, wv.w, s_z + k + 16);
        acc = fmaf(sc.x, d0, fmaf(sc.y, d1, acc));
    }
    acc = warp_sum(acc) * up_s2[e];
    if (lane == 0) {
        float v = acc > 0.0f ? acc * acc : 0.0f;
        inter[((size_t)b * topK + slot) * I + row] = __float2bfloat16(v);
    }
}

__global__ void k_moe_down_accum_nvfp4(
    const uint8_t* __restrict__ dn_w,
    const uint8_t* __restrict__ dn_s,
    const float* __restrict__ dn_s2,
    const __nv_bfloat16* __restrict__ inter,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    float* __restrict__ out_latent_f32,
    uint32_t B, uint32_t topK, uint32_t L, uint32_t I)
{
    // Grid: (ceil(L/4), topK, B), Block: 128 (4 warps) -> 22x parallelism + shared inter[] in smem!
    extern __shared__ __nv_bfloat16 s_inter[];
    uint32_t b = blockIdx.z;
    uint32_t slot = blockIdx.y;
    uint32_t row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b >= B || slot >= topK) return;

    const __nv_bfloat16* xb = inter + ((size_t)b * topK + slot) * I;
    for (uint32_t i = threadIdx.x * 8; i < I; i += blockDim.x * 8) {
        *reinterpret_cast<uint4*>(s_inter + i) = *reinterpret_cast<const uint4*>(xb + i);
    }
    __syncthreads();
    if (row >= L) return;

    uint32_t lane = threadIdx.x & 31;
    int32_t e = topk_ids[(size_t)b * topK + slot];
    float wt = topk_wts[(size_t)b * topK + slot] * dn_s2[e];

    const size_t w_stride = (size_t)L * (I >> 1);
    const size_t s_stride = (size_t)L * (I >> 4);
    const uint8_t* wr = dn_w + (size_t)e * w_stride + (size_t)row * (I >> 1);
    const uint8_t* sr = dn_s + (size_t)e * s_stride + (size_t)row * (I >> 4);

    float acc = 0.0f;
    for (uint32_t k = lane * 32; k < I; k += 1024) {
        uint4 wv = *reinterpret_cast<const uint4*>(wr + (k >> 1));
        uint16_t sc16 = *reinterpret_cast<const uint16_t*>(sr + (k >> 4));
        float2 sc = fp8x2_e4m3_to_f32x2(sc16);
        float d0 = dot16_nvfp4_bf16(wv.x, wv.y, s_inter + k);
        float d1 = dot16_nvfp4_bf16(wv.z, wv.w, s_inter + k + 16);
        acc = fmaf(sc.x, d0, fmaf(sc.y, d1, acc));
    }
    acc = warp_sum(acc) * wt;
    if (lane == 0) {
        atomicAdd(out_latent_f32 + (size_t)b * L + row, acc);
    }
}

__global__ void k_moe_up_relu2_nvfp4_grouped(
    const uint8_t* __restrict__ up_w,
    const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2,
    const __nv_bfloat16* __restrict__ Z,
    const uint32_t* __restrict__ d_num_u,
    const int32_t* __restrict__ unique_e,
    const uint8_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    __nv_bfloat16* __restrict__ inter,
    uint32_t B, uint32_t topK, uint32_t I, uint32_t L)
{
    uint32_t u = blockIdx.y;
    if (u >= *d_num_u) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t row = blockIdx.x * 8 + wid;
    if (row >= I) return;

    int32_t e = unique_e[u];
    uint8_t mask = unique_mask[u];
    uint32_t lane = threadIdx.x & 31;
    const size_t w_stride = (size_t)I * (L >> 1);
    const size_t s_stride = (size_t)I * (L >> 4);
    const uint8_t* wr = up_w + (size_t)e * w_stride + (size_t)row * (L >> 1);
    const uint8_t* sr = up_s + (size_t)e * s_stride + (size_t)row * (L >> 4);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = lane * 32; k < L; k += 1024) {
        uint4 wv = *reinterpret_cast<const uint4*>(wr + (k >> 1));
        uint16_t sc16 = *reinterpret_cast<const uint16_t*>(sr + (k >> 4));
        float2 sc = fp8x2_e4m3_to_f32x2(sc16);
        float2 wf[8];
        decode16_nvfp4_f32x2(wv.x, wv.y, wf);
        #pragma unroll
        for (uint32_t b = 0; b < 8; ++b) {
            if (mask & (1u << b)) {
                acc[b] = fmaf(sc.x, dot16_decoded_bf16(wf, Z + (size_t)b * L + k), acc[b]);
            }
        }
        decode16_nvfp4_f32x2(wv.z, wv.w, wf);
        #pragma unroll
        for (uint32_t b = 0; b < 8; ++b) {
            if (mask & (1u << b)) {
                acc[b] = fmaf(sc.y, dot16_decoded_bf16(wf, Z + (size_t)b * L + k + 16), acc[b]);
            }
        }
    }
    float s2 = up_s2[e];
    #pragma unroll
    for (uint32_t b = 0; b < 8; ++b) {
        if (mask & (1u << b)) {
            float a = warp_sum(acc[b]) * s2;
            if (lane == 0) {
                float v = a > 0.0f ? a * a : 0.0f;
                uint8_t slot = unique_slot[u * 8 + b];
                inter[((size_t)b * topK + slot) * I + row] = __float2bfloat16(v);
            }
        }
    }
}

__global__ void k_moe_down_accum_nvfp4_grouped(
    const uint8_t* __restrict__ dn_w,
    const uint8_t* __restrict__ dn_s,
    const float* __restrict__ dn_s2,
    const __nv_bfloat16* __restrict__ inter,
    const float* __restrict__ topk_wts,
    const uint32_t* __restrict__ d_num_u,
    const int32_t* __restrict__ unique_e,
    const uint8_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    float* __restrict__ out_latent_f32,
    uint32_t B, uint32_t topK, uint32_t L, uint32_t I)
{
    uint32_t u = blockIdx.y;
    if (u >= *d_num_u) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t row = blockIdx.x * 8 + wid;
    if (row >= L) return;

    int32_t e = unique_e[u];
    uint8_t mask = unique_mask[u];
    uint32_t lane = threadIdx.x & 31;
    const size_t w_stride = (size_t)L * (I >> 1);
    const size_t s_stride = (size_t)L * (I >> 4);
    const uint8_t* wr = dn_w + (size_t)e * w_stride + (size_t)row * (I >> 1);
    const uint8_t* sr = dn_s + (size_t)e * s_stride + (size_t)row * (I >> 4);

    uint8_t slots[8];
    #pragma unroll
    for (uint32_t b = 0; b < 8; ++b) slots[b] = unique_slot[u * 8 + b];

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = lane * 32; k < I; k += 1024) {
        uint4 wv = *reinterpret_cast<const uint4*>(wr + (k >> 1));
        uint16_t sc16 = *reinterpret_cast<const uint16_t*>(sr + (k >> 4));
        float2 sc = fp8x2_e4m3_to_f32x2(sc16);
        float2 wf[8];
        decode16_nvfp4_f32x2(wv.x, wv.y, wf);
        #pragma unroll
        for (uint32_t b = 0; b < 8; ++b) {
            if (mask & (1u << b)) {
                const __nv_bfloat16* xb = inter + ((size_t)b * topK + slots[b]) * I + k;
                acc[b] = fmaf(sc.x, dot16_decoded_bf16(wf, xb), acc[b]);
            }
        }
        decode16_nvfp4_f32x2(wv.z, wv.w, wf);
        #pragma unroll
        for (uint32_t b = 0; b < 8; ++b) {
            if (mask & (1u << b)) {
                const __nv_bfloat16* xb = inter + ((size_t)b * topK + slots[b]) * I + k + 16;
                acc[b] = fmaf(sc.y, dot16_decoded_bf16(wf, xb), acc[b]);
            }
        }
    }
    float s2 = dn_s2[e];
    #pragma unroll
    for (uint32_t b = 0; b < 8; ++b) {
        if (mask & (1u << b)) {
            float wt = topk_wts[(size_t)b * topK + slots[b]] * s2;
            float a = warp_sum(acc[b]) * wt;
            if (lane == 0) {
                atomicAdd(out_latent_f32 + (size_t)b * L + row, a);
            }
        }
    }
}

__device__ __forceinline__ float dot32_q3_bf16(uint32_t b0, uint32_t b1, uint32_t b2, const __nv_bfloat16* x) {
    // Bit-plane factored Q3_32 (ZERO I2F casts, ZERO bit-combining, 100% exact!):
    // sum((b0 + 2*b1 + 4*b2 - 3.5) * x) = s0 + 2*s1 + 4*s2 - 3.5*sx
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, sx = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint4 xv = *reinterpret_cast<const uint4*>(x + g * 8);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            sx += xf.x + xf.y;
            if (b0 & 1u) s0 += xf.x;
            if (b1 & 1u) s1 += xf.x;
            if (b2 & 1u) s2 += xf.x;
            if (b0 & 2u) s0 += xf.y;
            if (b1 & 2u) s1 += xf.y;
            if (b2 & 2u) s2 += xf.y;
            b0 >>= 2; b1 >>= 2; b2 >>= 2;
        }
    }
    return fmaf(4.0f, s2, fmaf(2.0f, s1, fmaf(-3.5f, sx, s0)));
}

__global__ void k_moe_up_relu2_q3(
    const uint32_t* __restrict__ up_w, // [E, I, (L/32)*3]
    const uint8_t* __restrict__ up_s,  // [E, I, L/32]
    const float* __restrict__ up_s2,   // [E]
    const __nv_bfloat16* __restrict__ Z,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ inter,
    uint32_t B, uint32_t topK, uint32_t I, uint32_t L)
{
    __shared__ uint32_t s_w[8][96];
    uint32_t b = blockIdx.z;
    uint32_t slot = blockIdx.y;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t row = blockIdx.x * 8 + wid;
    if (b >= B || slot >= topK || row >= I) return;

    const __nv_bfloat16* zb = Z + (size_t)b * L;
    int32_t e = topk_ids[(size_t)b * topK + slot];
    uint32_t lane = threadIdx.x & 31;
    uint32_t nblk = L >> 5;
    const uint32_t* wr = up_w + ((size_t)e * I + row) * (size_t)(nblk * 3);
    const uint8_t*  sr = up_s + ((size_t)e * I + row) * (size_t)nblk;

    float acc = 0.0f;
    for (uint32_t blk_base = 0; blk_base < nblk; blk_base += 32) {
        uint32_t cnt = (nblk - blk_base < 32) ? (nblk - blk_base) : 32;
        uint32_t nvec4 = (cnt * 3) >> 2;
        const uint4* wv = reinterpret_cast<const uint4*>(wr + blk_base * 3);
        uint4* sv = reinterpret_cast<uint4*>(s_w[wid]);
        if (lane < nvec4) sv[lane] = wv[lane];
        __syncwarp();
        if (lane < cnt) {
            uint32_t b0 = s_w[wid][lane * 3 + 0];
            uint32_t b1 = s_w[wid][lane * 3 + 1];
            uint32_t b2 = s_w[wid][lane * 3 + 2];
            float sc = fp8_e4m3_to_f32(sr[blk_base + lane]);
            acc = fmaf(sc, dot32_q3_bf16(b0, b1, b2, zb + ((blk_base + lane) << 5)), acc);
        }
        __syncwarp();
    }
    acc = warp_sum(acc) * up_s2[e];
    if (lane == 0) {
        float v = acc > 0.0f ? acc * acc : 0.0f;
        inter[((size_t)b * topK + slot) * I + row] = __float2bfloat16(v);
    }
}

__global__ void k_moe_down_accum_q3(
    const uint32_t* __restrict__ dn_w, // [E, L, (I/32)*3]
    const uint8_t* __restrict__ dn_s,  // [E, L, I/32]
    const float* __restrict__ dn_s2,   // [E]
    const __nv_bfloat16* __restrict__ inter,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    float* __restrict__ out_latent_f32,
    uint32_t B, uint32_t topK, uint32_t L, uint32_t I)
{
    __shared__ uint32_t s_w[8][96];
    uint32_t b = blockIdx.z;
    uint32_t slot = blockIdx.y;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t row = blockIdx.x * 8 + wid;
    if (b >= B || slot >= topK || row >= L) return;

    const __nv_bfloat16* xb = inter + ((size_t)b * topK + slot) * I;
    uint32_t lane = threadIdx.x & 31;
    int32_t e = topk_ids[(size_t)b * topK + slot];
    float wt = topk_wts[(size_t)b * topK + slot] * dn_s2[e];
    uint32_t nblk = I >> 5;
    const uint32_t* wr = dn_w + ((size_t)e * L + row) * (size_t)(nblk * 3);
    const uint8_t*  sr = dn_s + ((size_t)e * L + row) * (size_t)nblk;

    float acc = 0.0f;
    for (uint32_t blk_base = 0; blk_base < nblk; blk_base += 32) {
        uint32_t cnt = (nblk - blk_base < 32) ? (nblk - blk_base) : 32;
        uint32_t nvec4 = (cnt * 3) >> 2;
        const uint4* wv = reinterpret_cast<const uint4*>(wr + blk_base * 3);
        uint4* sv = reinterpret_cast<uint4*>(s_w[wid]);
        if (lane < nvec4) sv[lane] = wv[lane];
        __syncwarp();
        if (lane < cnt) {
            uint32_t b0 = s_w[wid][lane * 3 + 0];
            uint32_t b1 = s_w[wid][lane * 3 + 1];
            uint32_t b2 = s_w[wid][lane * 3 + 2];
            float sc = fp8_e4m3_to_f32(sr[blk_base + lane]);
            acc = fmaf(sc, dot32_q3_bf16(b0, b1, b2, xb + ((blk_base + lane) << 5)), acc);
        }
        __syncwarp();
    }
    acc = warp_sum(acc) * wt;
    if (lane == 0) {
        atomicAdd(out_latent_f32 + (size_t)b * L + row, acc);
    }
}

// GPU-only expert deduplicator for speculative verify (B = 2..4):
// Groups (b, slot) pairs by expert ID so each unique expert's Q3_32 weights are read ONCE!
__global__ void k_moe_group_experts(
    const int32_t* __restrict__ topk_ids,
    uint32_t B, uint32_t topK,
    uint32_t* __restrict__ out_num_u,
    int32_t* __restrict__ out_e,
    uint8_t* __restrict__ out_mask,
    uint8_t* __restrict__ out_slot)
{
    __shared__ int16_t e_to_u[512];
    for (uint32_t i = threadIdx.x; i < 512; i += blockDim.x) e_to_u[i] = -1;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t num_u = 0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t s = 0; s < topK; ++s) {
                int32_t e = topk_ids[b * topK + s];
                int16_t u = e_to_u[e];
                if (u < 0) {
                    u = (int16_t)num_u++;
                    e_to_u[e] = u;
                    out_e[u] = e;
                    out_mask[u] = 0;
                }
                out_mask[u] |= (uint8_t)(1u << b);
                out_slot[u * 8 + b] = (uint8_t)s;
            }
        }
        *out_num_u = num_u;
    }
}

// Standard CUDA WMMA (16x16x16 BF16 Tensor Cores) tiled MoE for B >= 16 (prefill & datacenter decode)
__global__ void k_moe_group_experts_tiled16(
    const int32_t* __restrict__ topk_ids,
    uint32_t B, uint32_t topK,
    uint32_t* __restrict__ out_num_t,
    int32_t* __restrict__ out_e,
    uint8_t* __restrict__ out_cnt,
    uint8_t* __restrict__ out_b,
    uint8_t* __restrict__ out_slot)
{
    __shared__ int16_t e_cur_t[512];
    for (uint32_t i = threadIdx.x; i < 512; i += blockDim.x) e_cur_t[i] = -1;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t num_t = 0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t s = 0; s < topK; ++s) {
                int32_t e = topk_ids[(size_t)b * topK + s];
                int16_t t = e_cur_t[e];
                if (t < 0 || out_cnt[t] >= 16) {
                    t = (int16_t)num_t++;
                    e_cur_t[e] = t;
                    out_e[t] = e;
                    out_cnt[t] = 0;
                }
                uint8_t j = out_cnt[t]++;
                out_b[(size_t)t * 16 + j] = (uint8_t)b;
                out_slot[(size_t)t * 16 + j] = (uint8_t)s;
            }
        }
        *out_num_t = num_t;
    }
}

__global__ void k_moe_up_relu2_nvfp4_wmma(
    const uint8_t* __restrict__ up_w,
    const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2,
    const __nv_bfloat16* __restrict__ Z,
    const uint32_t* __restrict__ d_num_t,
    const int32_t* __restrict__ tile_e,
    const uint8_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ tile_b,
    const uint8_t* __restrict__ tile_slot,
    __nv_bfloat16* __restrict__ inter,
    uint32_t B, uint32_t topK, uint32_t I, uint32_t L)
{
    using namespace nvcuda;
    uint32_t t = blockIdx.y;
    if (t >= *d_num_t) return;
    uint32_t row_base = blockIdx.x * 64;
    if (row_base >= I) return;

    int32_t e = tile_e[t];
    uint32_t cnt = tile_cnt[t];
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31;

    __shared__ uint8_t s_bs[16];
    __shared__ uint8_t s_ss[16];
    __shared__ __nv_bfloat16 s_X[16][32];
    __shared__ __nv_bfloat16 s_W[64][32];
    __shared__ float s_C[4][16][16];

    if (tid < 16) {
        s_bs[tid] = (tid < cnt) ? tile_b[(size_t)t * 16 + tid] : 0;
        s_ss[tid] = (tid < cnt) ? tile_slot[(size_t)t * 16 + tid] : 0;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);

    uint32_t r_sub = tid >> 1;
    uint32_t h_sub = tid & 1;
    uint32_t r_glob = row_base + r_sub;
    const uint8_t* wr = up_w + ((size_t)e * I + r_glob) * (size_t)(L >> 1);
    const uint8_t* sr = up_s + ((size_t)e * I + r_glob) * (size_t)(L >> 4);

    for (uint32_t k = 0; k < L; k += 32) {
        if (tid < 64) {
            uint32_t m = tid >> 2;
            uint32_t k4 = (tid & 3) * 8;
            if (m < cnt) {
                *reinterpret_cast<uint4*>(&s_X[m][k4]) = *reinterpret_cast<const uint4*>(Z + (size_t)s_bs[m] * L + k + k4);
            } else {
                *reinterpret_cast<uint4*>(&s_X[m][k4]) = make_uint4(0, 0, 0, 0);
            }
        }
        uint32_t k_blk = k + h_sub * 16;
        uint2 wv = *reinterpret_cast<const uint2*>(wr + (k_blk >> 1));
        float sc = fp8_e4m3_to_f32(sr[k_blk >> 4]);
        uint4 o0, o1;
        __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = fp4x2_e2m1_to_f32x2((wv.x >> (i * 8)) & 0xFF);
            b0[i] = __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = fp4x2_e2m1_to_f32x2((wv.y >> (i * 8)) & 0xFF);
            b1[i] = __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
        }
        *reinterpret_cast<uint4*>(&s_W[r_sub][h_sub * 16])     = o0;
        *reinterpret_cast<uint4*>(&s_W[r_sub][h_sub * 16 + 8]) = o1;
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa0, fa1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb0, fb1;
        wmma::load_matrix_sync(fa0, &s_X[0][0], 32);
        wmma::load_matrix_sync(fb0, &s_W[wid * 16][0], 32);
        wmma::mma_sync(frag_c, fa0, fb0, frag_c);
        wmma::load_matrix_sync(fa1, &s_X[0][16], 32);
        wmma::load_matrix_sync(fb1, &s_W[wid * 16][16], 32);
        wmma::mma_sync(frag_c, fa1, fb1, frag_c);
        __syncthreads();
    }

    wmma::store_matrix_sync(&s_C[wid][0][0], frag_c, 16, wmma::mem_row_major);
    __syncwarp();
    float s2 = up_s2[e];
    for (uint32_t idx = lane; idx < cnt * 16; idx += 32) {
        uint32_t m = idx >> 4;
        uint32_t n = idx & 15;
        float a = s_C[wid][m][n] * s2;
        float v = a > 0.0f ? a * a : 0.0f;
        inter[((size_t)s_bs[m] * topK + s_ss[m]) * I + row_base + wid * 16 + n] = __float2bfloat16(v);
    }
}

__global__ void k_moe_down_accum_nvfp4_wmma(
    const uint8_t* __restrict__ dn_w,
    const uint8_t* __restrict__ dn_s,
    const float* __restrict__ dn_s2,
    const __nv_bfloat16* __restrict__ inter,
    const float* __restrict__ topk_wts,
    const uint32_t* __restrict__ d_num_t,
    const int32_t* __restrict__ tile_e,
    const uint8_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ tile_b,
    const uint8_t* __restrict__ tile_slot,
    float* __restrict__ out_latent_f32,
    uint32_t B, uint32_t topK, uint32_t L, uint32_t I)
{
    using namespace nvcuda;
    uint32_t t = blockIdx.y;
    if (t >= *d_num_t) return;
    uint32_t row_base = blockIdx.x * 64;
    if (row_base >= L) return;

    int32_t e = tile_e[t];
    uint32_t cnt = tile_cnt[t];
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31;

    __shared__ uint8_t s_bs[16];
    __shared__ uint8_t s_ss[16];
    __shared__ __nv_bfloat16 s_X[16][32];
    __shared__ __nv_bfloat16 s_W[64][32];
    __shared__ float s_C[4][16][16];

    if (tid < 16) {
        s_bs[tid] = (tid < cnt) ? tile_b[(size_t)t * 16 + tid] : 0;
        s_ss[tid] = (tid < cnt) ? tile_slot[(size_t)t * 16 + tid] : 0;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);

    uint32_t r_sub = tid >> 1;
    uint32_t h_sub = tid & 1;
    uint32_t r_glob = row_base + r_sub;
    const uint8_t* wr = dn_w + ((size_t)e * L + r_glob) * (size_t)(I >> 1);
    const uint8_t* sr = dn_s + ((size_t)e * L + r_glob) * (size_t)(I >> 4);

    for (uint32_t k = 0; k < I; k += 32) {
        if (tid < 64) {
            uint32_t m = tid >> 2;
            uint32_t k4 = (tid & 3) * 8;
            if (m < cnt) {
                *reinterpret_cast<uint4*>(&s_X[m][k4]) = *reinterpret_cast<const uint4*>(inter + ((size_t)s_bs[m] * topK + s_ss[m]) * I + k + k4);
            } else {
                *reinterpret_cast<uint4*>(&s_X[m][k4]) = make_uint4(0, 0, 0, 0);
            }
        }
        uint32_t k_blk = k + h_sub * 16;
        uint2 wv = *reinterpret_cast<const uint2*>(wr + (k_blk >> 1));
        float sc = fp8_e4m3_to_f32(sr[k_blk >> 4]);
        uint4 o0, o1;
        __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = fp4x2_e2m1_to_f32x2((wv.x >> (i * 8)) & 0xFF);
            b0[i] = __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = fp4x2_e2m1_to_f32x2((wv.y >> (i * 8)) & 0xFF);
            b1[i] = __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
        }
        *reinterpret_cast<uint4*>(&s_W[r_sub][h_sub * 16])     = o0;
        *reinterpret_cast<uint4*>(&s_W[r_sub][h_sub * 16 + 8]) = o1;
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa0, fa1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb0, fb1;
        wmma::load_matrix_sync(fa0, &s_X[0][0], 32);
        wmma::load_matrix_sync(fb0, &s_W[wid * 16][0], 32);
        wmma::mma_sync(frag_c, fa0, fb0, frag_c);
        wmma::load_matrix_sync(fa1, &s_X[0][16], 32);
        wmma::load_matrix_sync(fb1, &s_W[wid * 16][16], 32);
        wmma::mma_sync(frag_c, fa1, fb1, frag_c);
        __syncthreads();
    }

    wmma::store_matrix_sync(&s_C[wid][0][0], frag_c, 16, wmma::mem_row_major);
    __syncwarp();
    float s2 = dn_s2[e];
    for (uint32_t idx = lane; idx < cnt * 16; idx += 32) {
        uint32_t m = idx >> 4;
        uint32_t n = idx & 15;
        float wt = topk_wts[(size_t)s_bs[m] * topK + s_ss[m]] * s2;
        atomicAdd(out_latent_f32 + (size_t)s_bs[m] * L + row_base + wid * 16 + n, s_C[wid][m][n] * wt);
    }
}

// GPU-only tiled expert deduplicator for B > 8 (up to B <= 128, e.g. batched prefill & datacenter decode):
// Chunks each active expert's token list into work tiles of <= 8 tokens so every tile uses zero-spill acc[8]!
__global__ void k_moe_group_experts_tiled(
    const int32_t* __restrict__ topk_ids,
    uint32_t B, uint32_t topK,
    uint32_t* __restrict__ out_num_t,
    int32_t* __restrict__ out_e,
    uint8_t* __restrict__ out_cnt,
    uint8_t* __restrict__ out_b,
    uint8_t* __restrict__ out_slot)
{
    __shared__ int16_t e_cur_t[512];
    for (uint32_t i = threadIdx.x; i < 512; i += blockDim.x) e_cur_t[i] = -1;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t num_t = 0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t s = 0; s < topK; ++s) {
                int32_t e = topk_ids[(size_t)b * topK + s];
                int16_t t = e_cur_t[e];
                if (t < 0 || out_cnt[t] >= 8) {
                    t = (int16_t)num_t++;
                    e_cur_t[e] = t;
                    out_e[t] = e;
                    out_cnt[t] = 0;
                }
                uint8_t j = out_cnt[t]++;
                out_b[(size_t)t * 8 + j] = (uint8_t)b;
                out_slot[(size_t)t * 8 + j] = (uint8_t)s;
            }
        }
        *out_num_t = num_t;
    }
}

__global__ void k_moe_up_relu2_nvfp4_tiled(
    const uint8_t* __restrict__ up_w,
    const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2,
    const __nv_bfloat16* __restrict__ Z,
    const uint32_t* __restrict__ d_num_t,
    const int32_t* __restrict__ tile_e,
    const uint8_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ tile_b,
    const uint8_t* __restrict__ tile_slot,
    __nv_bfloat16* __restrict__ inter,
    uint32_t B, uint32_t topK, uint32_t I, uint32_t L)
{
    uint32_t t = blockIdx.y;
    if (t >= *d_num_t) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t row = blockIdx.x * 8 + wid;
    if (row >= I) return;

    int32_t e = tile_e[t];
    uint8_t cnt = tile_cnt[t];
    uint32_t lane = threadIdx.x & 31;
    uint8_t bs[8], ss[8];
    #pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        bs[j] = (j < cnt) ? tile_b[(size_t)t * 8 + j] : 0;
        ss[j] = (j < cnt) ? tile_slot[(size_t)t * 8 + j] : 0;
    }

    const uint8_t* wr = up_w + ((size_t)e * I + row) * (size_t)(L >> 1);
    const uint8_t* sr = up_s + ((size_t)e * I + row) * (size_t)(L >> 4);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = lane * 32; k < L; k += 1024) {
        uint4 wv = *reinterpret_cast<const uint4*>(wr + (k >> 1));
        uint16_t sc16 = *reinterpret_cast<const uint16_t*>(sr + (k >> 4));
        float2 sc = fp8x2_e4m3_to_f32x2(sc16);
        __nv_bfloat162 wb[8];
        decode16_nvfp4_bf16x2(wv.x, wv.y, wb);
        for (uint32_t j = 0; j < cnt; ++j) {
            const __nv_bfloat16* zb = Z + (size_t)bs[j] * L + k;
            acc[j] = fmaf(sc.x, dot16_decoded_bf16x2(wb, zb), acc[j]);
        }
        decode16_nvfp4_bf16x2(wv.z, wv.w, wb);
        for (uint32_t j = 0; j < cnt; ++j) {
            const __nv_bfloat16* zb = Z + (size_t)bs[j] * L + k + 16;
            acc[j] = fmaf(sc.y, dot16_decoded_bf16x2(wb, zb), acc[j]);
        }
    }
    float s2 = up_s2[e];
    for (uint32_t j = 0; j < cnt; ++j) {
        float a = warp_sum(acc[j]) * s2;
        if (lane == 0) {
            float v = a > 0.0f ? a * a : 0.0f;
            inter[((size_t)bs[j] * topK + ss[j]) * I + row] = __float2bfloat16(v);
        }
    }
}

__global__ void k_moe_down_accum_nvfp4_tiled(
    const uint8_t* __restrict__ dn_w,
    const uint8_t* __restrict__ dn_s,
    const float* __restrict__ dn_s2,
    const __nv_bfloat16* __restrict__ inter,
    const float* __restrict__ topk_wts,
    const uint32_t* __restrict__ d_num_t,
    const int32_t* __restrict__ tile_e,
    const uint8_t* __restrict__ tile_cnt,
    const uint8_t* __restrict__ tile_b,
    const uint8_t* __restrict__ tile_slot,
    float* __restrict__ out_latent_f32,
    uint32_t B, uint32_t topK, uint32_t L, uint32_t I)
{
    uint32_t t = blockIdx.y;
    if (t >= *d_num_t) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t row = blockIdx.x * 8 + wid;
    if (row >= L) return;

    int32_t e = tile_e[t];
    uint8_t cnt = tile_cnt[t];
    uint32_t lane = threadIdx.x & 31;
    uint8_t bs[8], ss[8];
    #pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        bs[j] = (j < cnt) ? tile_b[(size_t)t * 8 + j] : 0;
        ss[j] = (j < cnt) ? tile_slot[(size_t)t * 8 + j] : 0;
    }

    const uint8_t* wr = dn_w + ((size_t)e * L + row) * (size_t)(I >> 1);
    const uint8_t* sr = dn_s + ((size_t)e * L + row) * (size_t)(I >> 4);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = lane * 32; k < I; k += 1024) {
        uint4 wv = *reinterpret_cast<const uint4*>(wr + (k >> 1));
        uint16_t sc16 = *reinterpret_cast<const uint16_t*>(sr + (k >> 4));
        float2 sc = fp8x2_e4m3_to_f32x2(sc16);
        __nv_bfloat162 wb[8];
        decode16_nvfp4_bf16x2(wv.x, wv.y, wb);
        for (uint32_t j = 0; j < cnt; ++j) {
            const __nv_bfloat16* xb = inter + ((size_t)bs[j] * topK + ss[j]) * I + k;
            acc[j] = fmaf(sc.x, dot16_decoded_bf16x2(wb, xb), acc[j]);
        }
        decode16_nvfp4_bf16x2(wv.z, wv.w, wb);
        for (uint32_t j = 0; j < cnt; ++j) {
            const __nv_bfloat16* xb = inter + ((size_t)bs[j] * topK + ss[j]) * I + k + 16;
            acc[j] = fmaf(sc.y, dot16_decoded_bf16x2(wb, xb), acc[j]);
        }
    }
    float s2 = dn_s2[e];
    for (uint32_t j = 0; j < cnt; ++j) {
        float wt = topk_wts[(size_t)bs[j] * topK + ss[j]] * s2;
        float a = warp_sum(acc[j]) * wt;
        if (lane == 0) {
            atomicAdd(out_latent_f32 + (size_t)bs[j] * L + row, a);
        }
    }
}

__global__ void k_moe_up_relu2_q3_grouped(
    const uint32_t* __restrict__ up_w,
    const uint8_t* __restrict__ up_s,
    const float* __restrict__ up_s2,
    const __nv_bfloat16* __restrict__ Z,
    const uint32_t* __restrict__ d_num_u,
    const int32_t* __restrict__ unique_e,
    const uint8_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    __nv_bfloat16* __restrict__ inter,
    uint32_t B, uint32_t topK, uint32_t I, uint32_t L)
{
    uint32_t u = blockIdx.y;
    if (u >= *d_num_u) return;
    __shared__ uint32_t s_w[8][96];
    uint32_t wid = threadIdx.x >> 5;
    uint32_t row = blockIdx.x * 8 + wid;
    if (row >= I) return;

    int32_t e = unique_e[u];
    uint8_t mask = unique_mask[u];
    uint32_t lane = threadIdx.x & 31;
    uint32_t nblk = L >> 5;
    const uint32_t* wr = up_w + ((size_t)e * I + row) * (size_t)(nblk * 3);
    const uint8_t*  sr = up_s + ((size_t)e * I + row) * (size_t)nblk;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk_base = 0; blk_base < nblk; blk_base += 32) {
        uint32_t cnt = (nblk - blk_base < 32) ? (nblk - blk_base) : 32;
        uint32_t nvec4 = (cnt * 3) >> 2;
        const uint4* wv = reinterpret_cast<const uint4*>(wr + blk_base * 3);
        uint4* sv = reinterpret_cast<uint4*>(s_w[wid]);
        if (lane < nvec4) sv[lane] = wv[lane];
        __syncwarp();
        if (lane < cnt) {
            uint32_t b0 = s_w[wid][lane * 3 + 0];
            uint32_t b1 = s_w[wid][lane * 3 + 1];
            uint32_t b2 = s_w[wid][lane * 3 + 2];
            float sc = fp8_e4m3_to_f32(sr[blk_base + lane]);
            uint32_t koff = (blk_base + lane) << 5;
            #pragma unroll
            for (uint32_t b = 0; b < 8; ++b) {
                if (mask & (1u << b)) {
                    acc[b] = fmaf(sc, dot32_q3_bf16(b0, b1, b2, Z + (size_t)b * L + koff), acc[b]);
                }
            }
        }
        __syncwarp();
    }
    float s2 = up_s2[e];
    #pragma unroll
    for (uint32_t b = 0; b < 8; ++b) {
        if (mask & (1u << b)) {
            float a = warp_sum(acc[b]) * s2;
            if (lane == 0) {
                float v = a > 0.0f ? a * a : 0.0f;
                uint8_t slot = unique_slot[u * 8 + b];
                inter[((size_t)b * topK + slot) * I + row] = __float2bfloat16(v);
            }
        }
    }
}

__global__ void k_moe_down_accum_q3_grouped(
    const uint32_t* __restrict__ dn_w,
    const uint8_t* __restrict__ dn_s,
    const float* __restrict__ dn_s2,
    const __nv_bfloat16* __restrict__ inter,
    const float* __restrict__ topk_wts,
    const uint32_t* __restrict__ d_num_u,
    const int32_t* __restrict__ unique_e,
    const uint8_t* __restrict__ unique_mask,
    const uint8_t* __restrict__ unique_slot,
    float* __restrict__ out_latent_f32,
    uint32_t B, uint32_t topK, uint32_t L, uint32_t I)
{
    uint32_t u = blockIdx.y;
    if (u >= *d_num_u) return;
    __shared__ uint32_t s_w[8][96];
    uint32_t wid = threadIdx.x >> 5;
    uint32_t row = blockIdx.x * 8 + wid;
    if (row >= L) return;

    int32_t e = unique_e[u];
    uint8_t mask = unique_mask[u];
    uint32_t lane = threadIdx.x & 31;
    uint32_t nblk = I >> 5;
    const uint32_t* wr = dn_w + ((size_t)e * L + row) * (size_t)(nblk * 3);
    const uint8_t*  sr = dn_s + ((size_t)e * L + row) * (size_t)nblk;

    uint8_t slots[8];
    #pragma unroll
    for (uint32_t b = 0; b < 8; ++b) slots[b] = unique_slot[u * 8 + b];

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk_base = 0; blk_base < nblk; blk_base += 32) {
        uint32_t cnt = (nblk - blk_base < 32) ? (nblk - blk_base) : 32;
        uint32_t nvec4 = (cnt * 3) >> 2;
        const uint4* wv = reinterpret_cast<const uint4*>(wr + blk_base * 3);
        uint4* sv = reinterpret_cast<uint4*>(s_w[wid]);
        if (lane < nvec4) sv[lane] = wv[lane];
        __syncwarp();
        if (lane < cnt) {
            uint32_t b0 = s_w[wid][lane * 3 + 0];
            uint32_t b1 = s_w[wid][lane * 3 + 1];
            uint32_t b2 = s_w[wid][lane * 3 + 2];
            float sc = fp8_e4m3_to_f32(sr[blk_base + lane]);
            uint32_t koff = (blk_base + lane) << 5;
            #pragma unroll
            for (uint32_t b = 0; b < 8; ++b) {
                if (mask & (1u << b)) {
                    const __nv_bfloat16* xb = inter + ((size_t)b * topK + slots[b]) * I + koff;
                    acc[b] = fmaf(sc, dot32_q3_bf16(b0, b1, b2, xb), acc[b]);
                }
            }
        }
        __syncwarp();
    }
    float s2 = dn_s2[e];
    #pragma unroll
    for (uint32_t b = 0; b < 8; ++b) {
        if (mask & (1u << b)) {
            float wt = topk_wts[(size_t)b * topK + slots[b]] * s2;
            float a = warp_sum(acc[b]) * wt;
            if (lane == 0) {
                atomicAdd(out_latent_f32 + (size_t)b * L + row, a);
            }
        }
    }
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// ============================================================================
// 5. Mamba-2 Conv1d+SiLU + Register-Resident SSM + Gated Group RMSNorm
// ============================================================================

__global__ void k_mamba2_conv1d_silu(
    const __nv_bfloat16* __restrict__ in_proj,
    const __nv_bfloat16* __restrict__ conv_w, // [conv_dim, conv_k]
    const __nv_bfloat16* __restrict__ conv_b, // [conv_dim]
    __nv_bfloat16* __restrict__ conv_state,   // [conv_dim, conv_k - 1]
    __nv_bfloat16* __restrict__ xbc_out,      // [B, conv_dim]
    uint32_t B, uint32_t total_in_dim, uint32_t d_inner,
    uint32_t conv_dim, uint32_t conv_k)
{
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    // conv_k == 4 -> state holds last 3 inputs [s0, s1, s2]
    const uint32_t st_len = conv_k - 1; // 3
    float s0 = __bfloat162float(conv_state[(size_t)c * st_len + 0]);
    float s1 = __bfloat162float(conv_state[(size_t)c * st_len + 1]);
    float s2 = __bfloat162float(conv_state[(size_t)c * st_len + 2]);

    float w0 = __bfloat162float(conv_w[(size_t)c * conv_k + 0]);
    float w1 = __bfloat162float(conv_w[(size_t)c * conv_k + 1]);
    float w2 = __bfloat162float(conv_w[(size_t)c * conv_k + 2]);
    float w3 = __bfloat162float(conv_w[(size_t)c * conv_k + 3]);
    float bias = __bfloat162float(conv_b[c]);

    for (uint32_t t = 0; t < B; ++t) {
        float x = __bfloat162float(in_proj[(size_t)t * total_in_dim + d_inner + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, bias))));
        float silu = y / (1.0f + expf(-y));
        xbc_out[(size_t)t * conv_dim + c] = __float2bfloat16(silu);
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[(size_t)c * st_len + 0] = __float2bfloat16(s0);
    conv_state[(size_t)c * st_len + 1] = __float2bfloat16(s1);
    conv_state[(size_t)c * st_len + 2] = __float2bfloat16(s2);
}

__global__ void k_mamba2_ssm_reg(
    const __nv_bfloat16* __restrict__ in_proj, // [B, total_in_dim] (dt at d_inner + conv_dim)
    const __nv_bfloat16* __restrict__ xbc,     // [B, conv_dim] (x: d_inner, B: G*N, C: G*N)
    const __nv_bfloat16* __restrict__ A_log,   // [H]
    const __nv_bfloat16* __restrict__ D_vec,   // [H]
    const __nv_bfloat16* __restrict__ dt_bias, // [H]
    float* __restrict__ ssm_state,             // [H, P, N] FP32
    float* __restrict__ y_tmp,                 // [B, H*P] FP32
    uint32_t B, uint32_t total_in_dim,
    uint32_t H, uint32_t P, uint32_t N, uint32_t G, float dt_min)
{
    // 1 warp per (h, p)! For N=128, each lane owns 4 contiguous FP32 state elems (1 float4)!
    // State stays 100% in registers across ALL B timesteps!
    uint32_t hp = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (hp >= H * P) return;
    uint32_t h = hp / P;
    uint32_t g = h / (H / G);
    uint32_t lane = threadIdx.x & 31;

    uint32_t d_inner = H * P;
    uint32_t conv_dim = d_inner + 2 * G * N;

    float a_val = -expf(__bfloat162float(A_log[h]));
    float d_val = __bfloat162float(D_vec[h]);
    float dt_b  = __bfloat162float(dt_bias[h]);

    float4* st_ptr = reinterpret_cast<float4*>(ssm_state + ((size_t)hp * N)) + lane;
    float4 s = *st_ptr;

    for (uint32_t t = 0; t < B; ++t) {
        float dt_raw = __bfloat162float(in_proj[(size_t)t * total_in_dim + d_inner + conv_dim + h]) + dt_b;
        float dt = (dt_raw > 20.0f) ? dt_raw : log1pf(expf(dt_raw));
        if (dt < dt_min) dt = dt_min;
        float dA = expf(dt * a_val);

        const __nv_bfloat16* xbc_t = xbc + (size_t)t * conv_dim;
        float x_val = __bfloat162float(xbc_t[hp]);
        float dt_x = dt * x_val;

        const __nv_bfloat16* bp = xbc_t + d_inner + g * N + lane * 4;
        const __nv_bfloat16* cp = xbc_t + d_inner + G * N + g * N + lane * 4;
        float b0 = __bfloat162float(bp[0]), b1 = __bfloat162float(bp[1]);
        float b2 = __bfloat162float(bp[2]), b3 = __bfloat162float(bp[3]);
        float c0 = __bfloat162float(cp[0]), c1 = __bfloat162float(cp[1]);
        float c2 = __bfloat162float(cp[2]), c3 = __bfloat162float(cp[3]);

        s.x = fmaf(s.x, dA, dt_x * b0);
        s.y = fmaf(s.y, dA, dt_x * b1);
        s.z = fmaf(s.z, dA, dt_x * b2);
        s.w = fmaf(s.w, dA, dt_x * b3);

        float acc = fmaf(s.x, c0, fmaf(s.y, c1, fmaf(s.z, c2, s.w * c3)));
        acc = warp_sum(acc);
        if (lane == 0) {
            y_tmp[(size_t)t * d_inner + hp] = acc + d_val * x_val;
        }
    }
    *st_ptr = s;
}

__global__ void k_mamba2_gated_group_rmsnorm(
    const float* __restrict__ y_tmp,           // [B, d_inner]
    const __nv_bfloat16* __restrict__ in_proj, // [B, total_in_dim] (gate at [0..d_inner))
    const __nv_bfloat16* __restrict__ norm_w,  // [d_inner]
    __nv_bfloat16* __restrict__ y_out,         // [B, d_inner]
    uint32_t B, uint32_t total_in_dim, uint32_t d_inner, uint32_t G, float eps)
{
    // Grid: (G, B), Block: 256 -> each block handles 1 group of size d_inner/G = 1024
    uint32_t g = blockIdx.x;
    uint32_t t = blockIdx.y;
    if (g >= G || t >= B) return;
    uint32_t gsize = d_inner / G;
    uint32_t off = g * gsize;

    const float* yt = y_tmp + (size_t)t * d_inner + off;
    const __nv_bfloat16* gt = in_proj + (size_t)t * total_in_dim + off;
    const __nv_bfloat16* nw = norm_w + off;
    __nv_bfloat16* ot = y_out + (size_t)t * d_inner + off;

    // norm_before_gate = False: rms_norm(y * silu(gate)) * norm_w
    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < gsize; i += blockDim.x) {
        float gval = __bfloat162float(gt[i]);
        float v = yt[i] * (gval / (1.0f + expf(-gval)));
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_sum(sum_sq);
    __shared__ float smem[32];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (int)(blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)gsize + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (uint32_t i = threadIdx.x; i < gsize; i += blockDim.x) {
        float gval = __bfloat162float(gt[i]);
        float v = yt[i] * (gval / (1.0f + expf(-gval)));
        ot[i] = __float2bfloat16(v * inv * __bfloat162float(nw[i]));
    }
}

__global__ void k_mamba2_conv1d_silu_roll(
    const __nv_bfloat16* __restrict__ in_proj,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_b,
    const __nv_bfloat16* __restrict__ conv_state_in,
    __nv_bfloat16* out0, __nv_bfloat16* out1, __nv_bfloat16* out2,
    __nv_bfloat16* out3, __nv_bfloat16* out4, __nv_bfloat16* out5,
    __nv_bfloat16* __restrict__ xbc_out,
    uint32_t B, uint32_t total_in_dim, uint32_t d_inner,
    uint32_t conv_dim, uint32_t conv_k)
{
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const uint32_t st_len = conv_k - 1;
    float s0 = __bfloat162float(conv_state_in[(size_t)c * st_len + 0]);
    float s1 = __bfloat162float(conv_state_in[(size_t)c * st_len + 1]);
    float s2 = __bfloat162float(conv_state_in[(size_t)c * st_len + 2]);

    float w0 = __bfloat162float(conv_w[(size_t)c * conv_k + 0]);
    float w1 = __bfloat162float(conv_w[(size_t)c * conv_k + 1]);
    float w2 = __bfloat162float(conv_w[(size_t)c * conv_k + 2]);
    float w3 = __bfloat162float(conv_w[(size_t)c * conv_k + 3]);
    float bias = __bfloat162float(conv_b[c]);

    __nv_bfloat16* outs[6] = {out0, out1, out2, out3, out4, out5};
    for (uint32_t t = 0; t < B; ++t) {
        float x = __bfloat162float(in_proj[(size_t)t * total_in_dim + d_inner + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, bias))));
        float silu = y / (1.0f + expf(-y));
        xbc_out[(size_t)t * conv_dim + c] = __float2bfloat16(silu);
        s0 = s1; s1 = s2; s2 = x;
        if (t < 6 && outs[t]) {
            outs[t][(size_t)c * st_len + 0] = __float2bfloat16(s0);
            outs[t][(size_t)c * st_len + 1] = __float2bfloat16(s1);
            outs[t][(size_t)c * st_len + 2] = __float2bfloat16(s2);
        }
    }
}

__global__ void k_mamba2_ssm_reg_roll(
    const __nv_bfloat16* __restrict__ in_proj,
    const __nv_bfloat16* __restrict__ xbc,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ D_vec,
    const __nv_bfloat16* __restrict__ dt_bias,
    const float* __restrict__ ssm_state_in,
    float* out0, float* out1, float* out2,
    float* out3, float* out4, float* out5,
    float* __restrict__ y_tmp,
    uint32_t B, uint32_t total_in_dim,
    uint32_t H, uint32_t P, uint32_t N, uint32_t G, float dt_min)
{
    uint32_t hp = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (hp >= H * P) return;
    uint32_t h = hp / P;
    uint32_t g = h / (H / G);
    uint32_t lane = threadIdx.x & 31;

    uint32_t d_inner = H * P;
    uint32_t conv_dim = d_inner + 2 * G * N;

    float a_val = -expf(__bfloat162float(A_log[h]));
    float d_val = __bfloat162float(D_vec[h]);
    float dt_b  = __bfloat162float(dt_bias[h]);

    float4 s = *(reinterpret_cast<const float4*>(ssm_state_in + ((size_t)hp * N)) + lane);
    float* outs[6] = {out0, out1, out2, out3, out4, out5};

    for (uint32_t t = 0; t < B; ++t) {
        float dt_raw = __bfloat162float(in_proj[(size_t)t * total_in_dim + d_inner + conv_dim + h]) + dt_b;
        float dt = (dt_raw > 20.0f) ? dt_raw : log1pf(expf(dt_raw));
        if (dt < dt_min) dt = dt_min;
        float dA = expf(dt * a_val);

        const __nv_bfloat16* xbc_t = xbc + (size_t)t * conv_dim;
        float x_val = __bfloat162float(xbc_t[hp]);
        float dt_x = dt * x_val;

        const __nv_bfloat16* bp = xbc_t + d_inner + g * N + lane * 4;
        const __nv_bfloat16* cp = xbc_t + d_inner + G * N + g * N + lane * 4;
        float b0 = __bfloat162float(bp[0]), b1 = __bfloat162float(bp[1]);
        float b2 = __bfloat162float(bp[2]), b3 = __bfloat162float(bp[3]);
        float c0 = __bfloat162float(cp[0]), c1 = __bfloat162float(cp[1]);
        float c2 = __bfloat162float(cp[2]), c3 = __bfloat162float(cp[3]);

        s.x = fmaf(s.x, dA, dt_x * b0);
        s.y = fmaf(s.y, dA, dt_x * b1);
        s.z = fmaf(s.z, dA, dt_x * b2);
        s.w = fmaf(s.w, dA, dt_x * b3);

        if (t < 6 && outs[t]) {
            *(reinterpret_cast<float4*>(outs[t] + ((size_t)hp * N)) + lane) = s;
        }

        float acc = fmaf(s.x, c0, fmaf(s.y, c1, fmaf(s.z, c2, s.w * c3)));
        acc = warp_sum(acc);
        if (lane == 0) {
            y_tmp[(size_t)t * d_inner + hp] = acc + d_val * x_val;
        }
    }
}

__global__ void k_concat_bf16(const __nv_bfloat16* __restrict__ a,
                              const __nv_bfloat16* __restrict__ b,
                              __nv_bfloat16* __restrict__ out,
                              uint32_t B, uint32_t D) {
    uint32_t row = blockIdx.y;
    uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (row >= B || i >= D) return;
    *reinterpret_cast<uint4*>(out + (size_t)row * (2 * D) + i)     = *reinterpret_cast<const uint4*>(a + (size_t)row * D + i);
    *reinterpret_cast<uint4*>(out + (size_t)row * (2 * D) + D + i) = *reinterpret_cast<const uint4*>(b + (size_t)row * D + i);
}

// Multi-sequence independent batched Mamba-2 & NoPE GQA Attention (B <= 8 concurrent streams)
__global__ void k_mamba2_conv1d_silu_batched(
    const __nv_bfloat16* __restrict__ in_proj,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_b,
    __nv_bfloat16* __restrict__ conv_state_pool,
    __nv_bfloat16* __restrict__ xbc_out,
    uint32_t B, uint32_t total_in_dim, uint32_t d_inner,
    uint32_t conv_dim, uint32_t conv_k)
{
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (c >= conv_dim || b >= B) return;
    const uint32_t st_len = conv_k - 1;
    __nv_bfloat16* st = conv_state_pool + ((size_t)b * conv_dim + c) * st_len;
    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);
    float x  = __bfloat162float(in_proj[(size_t)b * total_in_dim + d_inner + c]);
    float w0 = __bfloat162float(conv_w[(size_t)c * conv_k + 0]);
    float w1 = __bfloat162float(conv_w[(size_t)c * conv_k + 1]);
    float w2 = __bfloat162float(conv_w[(size_t)c * conv_k + 2]);
    float w3 = __bfloat162float(conv_w[(size_t)c * conv_k + 3]);
    float bias = __bfloat162float(conv_b[c]);
    float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, bias))));
    xbc_out[(size_t)b * conv_dim + c] = __float2bfloat16(y / (1.0f + expf(-y)));
    st[0] = __float2bfloat16(s1);
    st[1] = __float2bfloat16(s2);
    st[2] = __float2bfloat16(x);
}

__global__ void k_mamba2_ssm_reg_batched(
    const __nv_bfloat16* __restrict__ in_proj,
    const __nv_bfloat16* __restrict__ xbc,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ D_vec,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ ssm_state_pool,
    float* __restrict__ y_tmp,
    uint32_t B, uint32_t total_in_dim,
    uint32_t H, uint32_t P, uint32_t N, uint32_t G, float dt_min)
{
    uint32_t hp = blockIdx.x * 4 + (threadIdx.x >> 5);
    uint32_t b  = blockIdx.y;
    uint32_t d_inner = H * P;
    if (hp >= d_inner || b >= B) return;
    uint32_t h = hp / P;
    uint32_t g = h / (H / G);
    uint32_t lane = threadIdx.x & 31;
    uint32_t conv_dim = d_inner + 2 * G * N;

    float a_val = -expf(__bfloat162float(A_log[h]));
    float d_val = __bfloat162float(D_vec[h]);
    float dt_b  = __bfloat162float(dt_bias[h]);

    float4* st_ptr = reinterpret_cast<float4*>(ssm_state_pool + ((size_t)b * d_inner + hp) * N) + lane;
    float4 s = *st_ptr;

    float dt_raw = __bfloat162float(in_proj[(size_t)b * total_in_dim + d_inner + conv_dim + h]) + dt_b;
    float dt = (dt_raw > 20.0f) ? dt_raw : log1pf(expf(dt_raw));
    if (dt < dt_min) dt = dt_min;
    float dA = expf(dt * a_val);

    const __nv_bfloat16* xbc_t = xbc + (size_t)b * conv_dim;
    float x_val = __bfloat162float(xbc_t[hp]);
    float dt_x = dt * x_val;
    const __nv_bfloat16* bp = xbc_t + d_inner + g * N + lane * 4;
    const __nv_bfloat16* cp = xbc_t + d_inner + G * N + g * N + lane * 4;

    s.x = fmaf(s.x, dA, dt_x * __bfloat162float(bp[0]));
    s.y = fmaf(s.y, dA, dt_x * __bfloat162float(bp[1]));
    s.z = fmaf(s.z, dA, dt_x * __bfloat162float(bp[2]));
    s.w = fmaf(s.w, dA, dt_x * __bfloat162float(bp[3]));

    float acc = fmaf(s.x, __bfloat162float(cp[0]),
                fmaf(s.y, __bfloat162float(cp[1]),
                fmaf(s.z, __bfloat162float(cp[2]),
                     s.w * __bfloat162float(cp[3]))));
    acc = warp_sum(acc);
    if (lane == 0) y_tmp[(size_t)b * d_inner + hp] = acc + d_val * x_val;
    *st_ptr = s;
}

__global__ void k_kv_append_batched(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache_pool,
    __nv_bfloat16* __restrict__ v_cache_pool,
    uint32_t pos, uint32_t B, uint32_t ctx_len, uint32_t Hkv, uint32_t Hd)
{
    uint32_t b = blockIdx.y;
    uint32_t kv_dim = Hkv * Hd;
    uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (b >= B || i >= kv_dim) return;
    size_t dst_off = ((size_t)b * ctx_len + pos) * kv_dim + i;
    size_t src_off = (size_t)b * kv_dim + i;
    *reinterpret_cast<uint4*>(k_cache_pool + dst_off) = *reinterpret_cast<const uint4*>(k_in + src_off);
    *reinterpret_cast<uint4*>(v_cache_pool + dst_off) = *reinterpret_cast<const uint4*>(v_in + src_off);
}

__global__ void k_attn_nope_gqa_batched(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache_pool,
    const __nv_bfloat16* __restrict__ V_cache_pool,
    __nv_bfloat16* __restrict__ O,
    uint32_t pos, uint32_t B, uint32_t ctx_len,
    uint32_t Hq, uint32_t Hkv, uint32_t Hd)
{
    uint32_t hq = blockIdx.x;
    uint32_t b  = blockIdx.y;
    if (hq >= Hq || b >= B) return;
    uint32_t lane = threadIdx.x & 31;
    uint32_t hkv = hq / (Hq / Hkv);
    uint32_t kv_dim = Hkv * Hd;
    uint32_t seq_len = pos + 1;
    float scale = rsqrtf((float)Hd);

    const __nv_bfloat16* qp = Q + ((size_t)b * Hq + hq) * Hd + lane * 4;
    float q0 = __bfloat162float(qp[0]), q1 = __bfloat162float(qp[1]);
    float q2 = __bfloat162float(qp[2]), q3 = __bfloat162float(qp[3]);

    const __nv_bfloat16* K_seq = K_cache_pool + (size_t)b * ctx_len * kv_dim;
    const __nv_bfloat16* V_seq = V_cache_pool + (size_t)b * ctx_len * kv_dim;

    float m = -1e30f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t t = 0; t < seq_len; ++t) {
        const __nv_bfloat16* kp = K_seq + (size_t)t * kv_dim + hkv * Hd + lane * 4;
        const __nv_bfloat16* vp = V_seq + (size_t)t * kv_dim + hkv * Hd + lane * 4;
        float dot = fmaf(q0, __bfloat162float(kp[0]),
                    fmaf(q1, __bfloat162float(kp[1]),
                    fmaf(q2, __bfloat162float(kp[2]),
                         q3 * __bfloat162float(kp[3]))));
        dot = warp_sum(dot) * scale;
        dot = __shfl_sync(0xffffffff, dot, 0);
        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * alpha + p;
        o0 = o0 * alpha + p * __bfloat162float(vp[0]);
        o1 = o1 * alpha + p * __bfloat162float(vp[1]);
        o2 = o2 * alpha + p * __bfloat162float(vp[2]);
        o3 = o3 * alpha + p * __bfloat162float(vp[3]);
        m = m_new;
    }
    float inv_l = 1.0f / l;
    __nv_bfloat16* op = O + ((size_t)b * Hq + hq) * Hd + lane * 4;
    op[0] = __float2bfloat16(o0 * inv_l);
    op[1] = __float2bfloat16(o1 * inv_l);
    op[2] = __float2bfloat16(o2 * inv_l);
    op[3] = __float2bfloat16(o3 * inv_l);
}

// Device-pos variants for zero-overhead CUDA Graph capture
__global__ void k_kv_append_batched_dpos(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache_pool,
    __nv_bfloat16* __restrict__ v_cache_pool,
    const uint32_t* __restrict__ d_pos, uint32_t B, uint32_t ctx_len, uint32_t Hkv, uint32_t Hd)
{
    uint32_t pos = *d_pos;
    uint32_t b = blockIdx.y;
    uint32_t kv_dim = Hkv * Hd;
    uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (b >= B || i >= kv_dim) return;
    size_t dst_off = ((size_t)b * ctx_len + pos) * kv_dim + i;
    size_t src_off = (size_t)b * kv_dim + i;
    *reinterpret_cast<uint4*>(k_cache_pool + dst_off) = *reinterpret_cast<const uint4*>(k_in + src_off);
    *reinterpret_cast<uint4*>(v_cache_pool + dst_off) = *reinterpret_cast<const uint4*>(v_in + src_off);
}

__global__ void k_attn_nope_gqa_batched_dpos(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache_pool,
    const __nv_bfloat16* __restrict__ V_cache_pool,
    __nv_bfloat16* __restrict__ O,
    const uint32_t* __restrict__ d_pos, uint32_t B, uint32_t ctx_len,
    uint32_t Hq, uint32_t Hkv, uint32_t Hd)
{
    uint32_t pos = *d_pos;
    uint32_t hq = blockIdx.x;
    uint32_t b  = blockIdx.y;
    if (hq >= Hq || b >= B) return;
    uint32_t lane = threadIdx.x & 31;
    uint32_t hkv = hq / (Hq / Hkv);
    uint32_t kv_dim = Hkv * Hd;
    uint32_t seq_len = pos + 1;
    float scale = rsqrtf((float)Hd);

    const __nv_bfloat16* qp = Q + ((size_t)b * Hq + hq) * Hd + lane * 4;
    float q0 = __bfloat162float(qp[0]), q1 = __bfloat162float(qp[1]);
    float q2 = __bfloat162float(qp[2]), q3 = __bfloat162float(qp[3]);

    const __nv_bfloat16* K_seq = K_cache_pool + (size_t)b * ctx_len * kv_dim;
    const __nv_bfloat16* V_seq = V_cache_pool + (size_t)b * ctx_len * kv_dim;

    float m = -1e30f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t t = 0; t < seq_len; ++t) {
        const __nv_bfloat16* kp = K_seq + (size_t)t * kv_dim + hkv * Hd + lane * 4;
        const __nv_bfloat16* vp = V_seq + (size_t)t * kv_dim + hkv * Hd + lane * 4;
        float dot = fmaf(q0, __bfloat162float(kp[0]),
                    fmaf(q1, __bfloat162float(kp[1]),
                    fmaf(q2, __bfloat162float(kp[2]),
                         q3 * __bfloat162float(kp[3]))));
        dot = warp_sum(dot) * scale;
        dot = __shfl_sync(0xffffffff, dot, 0);
        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * alpha + p;
        o0 = o0 * alpha + p * __bfloat162float(vp[0]);
        o1 = o1 * alpha + p * __bfloat162float(vp[1]);
        o2 = o2 * alpha + p * __bfloat162float(vp[2]);
        o3 = o3 * alpha + p * __bfloat162float(vp[3]);
        m = m_new;
    }
    float inv_l = 1.0f / l;
    __nv_bfloat16* op = O + ((size_t)b * Hq + hq) * Hd + lane * 4;
    op[0] = __float2bfloat16(o0 * inv_l);
    op[1] = __float2bfloat16(o1 * inv_l);
    op[2] = __float2bfloat16(o2 * inv_l);
    op[3] = __float2bfloat16(o3 * inv_l);
}

// ============================================================================
// 6. NoPE GQA Attention (Hq=32, Hkv=2, Hd=128, NO RoPE)
// ============================================================================

__global__ void k_kv_append_bf16(const __nv_bfloat16* __restrict__ k_in,
                                 const __nv_bfloat16* __restrict__ v_in,
                                 __nv_bfloat16* __restrict__ k_cache,
                                 __nv_bfloat16* __restrict__ v_cache,
                                 uint32_t pos, uint32_t B, uint32_t Hkv, uint32_t Hd) {
    uint32_t b = blockIdx.y;
    uint32_t kv_dim = Hkv * Hd;
    uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (b >= B || i >= kv_dim) return;
    uint32_t dst_off = (pos + b) * kv_dim + i;
    uint32_t src_off = b * kv_dim + i;
    *reinterpret_cast<uint4*>(k_cache + dst_off) = *reinterpret_cast<const uint4*>(k_in + src_off);
    *reinterpret_cast<uint4*>(v_cache + dst_off) = *reinterpret_cast<const uint4*>(v_in + src_off);
}

__global__ void k_attn_nope_gqa_bf16(const __nv_bfloat16* __restrict__ Q,
                                     const __nv_bfloat16* __restrict__ K_cache,
                                     const __nv_bfloat16* __restrict__ V_cache,
                                     __nv_bfloat16* __restrict__ O,
                                     uint32_t pos, uint32_t B,
                                     uint32_t Hq, uint32_t Hkv, uint32_t Hd) {
    // 1 warp per (q_head, token), Hd=128 -> 4 dims per lane!
    uint32_t hq = blockIdx.x;
    uint32_t b  = blockIdx.y;
    if (hq >= Hq || b >= B) return;
    uint32_t lane = threadIdx.x & 31;
    uint32_t hkv = hq / (Hq / Hkv);
    uint32_t kv_dim = Hkv * Hd;
    uint32_t seq_len = pos + b + 1;
    float scale = rsqrtf((float)Hd);

    const __nv_bfloat16* qp = Q + ((size_t)b * Hq + hq) * Hd + lane * 4;
    float q0 = __bfloat162float(qp[0]), q1 = __bfloat162float(qp[1]);
    float q2 = __bfloat162float(qp[2]), q3 = __bfloat162float(qp[3]);

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint32_t t = 0; t < seq_len; ++t) {
        const __nv_bfloat16* kp = K_cache + (size_t)t * kv_dim + hkv * Hd + lane * 4;
        const __nv_bfloat16* vp = V_cache + (size_t)t * kv_dim + hkv * Hd + lane * 4;
        float dot = fmaf(q0, __bfloat162float(kp[0]),
                    fmaf(q1, __bfloat162float(kp[1]),
                    fmaf(q2, __bfloat162float(kp[2]),
                         q3 * __bfloat162float(kp[3]))));
        dot = warp_sum(dot) * scale;
        dot = __shfl_sync(0xffffffff, dot, 0);

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * alpha + p;
        o0 = o0 * alpha + p * __bfloat162float(vp[0]);
        o1 = o1 * alpha + p * __bfloat162float(vp[1]);
        o2 = o2 * alpha + p * __bfloat162float(vp[2]);
        o3 = o3 * alpha + p * __bfloat162float(vp[3]);
        m = m_new;
    }
    float inv_l = 1.0f / (l + 1e-20f);
    __nv_bfloat16* op = O + ((size_t)b * Hq + hq) * Hd + lane * 4;
    op[0] = __float2bfloat16(o0 * inv_l);
    op[1] = __float2bfloat16(o1 * inv_l);
    op[2] = __float2bfloat16(o2 * inv_l);
    op[3] = __float2bfloat16(o3 * inv_l);
}

__global__ void k_kv_append_bf16_dpos(const __nv_bfloat16* __restrict__ k_in,
                                      const __nv_bfloat16* __restrict__ v_in,
                                      __nv_bfloat16* __restrict__ k_cache,
                                      __nv_bfloat16* __restrict__ v_cache,
                                      const uint32_t* __restrict__ d_pos, uint32_t B, uint32_t Hkv, uint32_t Hd) {
    uint32_t pos = *d_pos;
    uint32_t b = blockIdx.y;
    uint32_t kv_dim = Hkv * Hd;
    uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (b >= B || i >= kv_dim) return;
    uint32_t dst_off = (pos + b) * kv_dim + i;
    uint32_t src_off = b * kv_dim + i;
    *reinterpret_cast<uint4*>(k_cache + dst_off) = *reinterpret_cast<const uint4*>(k_in + src_off);
    *reinterpret_cast<uint4*>(v_cache + dst_off) = *reinterpret_cast<const uint4*>(v_in + src_off);
}

__global__ void k_attn_nope_gqa_bf16_dpos(const __nv_bfloat16* __restrict__ Q,
                                          const __nv_bfloat16* __restrict__ K_cache,
                                          const __nv_bfloat16* __restrict__ V_cache,
                                          __nv_bfloat16* __restrict__ O,
                                          const uint32_t* __restrict__ d_pos, uint32_t B,
                                          uint32_t Hq, uint32_t Hkv, uint32_t Hd) {
    uint32_t pos = *d_pos;
    uint32_t hq = blockIdx.x;
    uint32_t b  = blockIdx.y;
    if (hq >= Hq || b >= B) return;
    uint32_t lane = threadIdx.x & 31;
    uint32_t hkv = hq / (Hq / Hkv);
    uint32_t kv_dim = Hkv * Hd;
    uint32_t seq_len = pos + b + 1;
    float scale = rsqrtf((float)Hd);

    const __nv_bfloat16* qp = Q + ((size_t)b * Hq + hq) * Hd + lane * 4;
    float q0 = __bfloat162float(qp[0]), q1 = __bfloat162float(qp[1]);
    float q2 = __bfloat162float(qp[2]), q3 = __bfloat162float(qp[3]);

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint32_t t = 0; t < seq_len; ++t) {
        const __nv_bfloat16* kp = K_cache + (size_t)t * kv_dim + hkv * Hd + lane * 4;
        const __nv_bfloat16* vp = V_cache + (size_t)t * kv_dim + hkv * Hd + lane * 4;
        float dot = fmaf(q0, __bfloat162float(kp[0]),
                    fmaf(q1, __bfloat162float(kp[1]),
                    fmaf(q2, __bfloat162float(kp[2]),
                         q3 * __bfloat162float(kp[3]))));
        dot = warp_sum(dot) * scale;
        dot = __shfl_sync(0xffffffff, dot, 0);

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * alpha + p;
        o0 = o0 * alpha + p * __bfloat162float(vp[0]);
        o1 = o1 * alpha + p * __bfloat162float(vp[1]);
        o2 = o2 * alpha + p * __bfloat162float(vp[2]);
        o3 = o3 * alpha + p * __bfloat162float(vp[3]);
        m = m_new;
    }
    float inv_l = 1.0f / (l + 1e-20f);
    __nv_bfloat16* op = O + ((size_t)b * Hq + hq) * Hd + lane * 4;
    op[0] = __float2bfloat16(o0 * inv_l);
    op[1] = __float2bfloat16(o1 * inv_l);
    op[2] = __float2bfloat16(o2 * inv_l);
    op[3] = __float2bfloat16(o3 * inv_l);
}

// ============================================================================
// 7. LM Head Fused Argmax (BF16 & FP8 E4M3)
// ============================================================================

__global__ void k_rep_update(uint8_t* __restrict__ bitmap, int32_t add_tok, int32_t del_tok, uint32_t V) {
    if (del_tok >= 0 && (uint32_t)del_tok < V) {
        bitmap[(uint32_t)del_tok >> 3] &= (uint8_t)~(1u << ((uint32_t)del_tok & 7));
    }
    if (add_tok >= 0 && (uint32_t)add_tok < V) {
        bitmap[(uint32_t)add_tok >> 3] |= (uint8_t)(1u << ((uint32_t)add_tok & 7));
    }
}

__global__ void k_lm_head_bf16_partmax(const __nv_bfloat16* __restrict__ W,
                                       const __nv_bfloat16* __restrict__ X,
                                       const uint8_t* __restrict__ rep_bitmap, float rep_penalty,
                                       float* __restrict__ part_val,
                                       int32_t* __restrict__ part_idx,
                                       uint32_t B, uint32_t V, uint32_t D) {
    uint32_t b = blockIdx.y;
    if (b >= B) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t nwarps = blockDim.x >> 5;
    uint32_t stride = gridDim.x * nwarps;
    uint32_t start = blockIdx.x * nwarps + wid;
    const __nv_bfloat16* xb = X + (size_t)b * D;

    float best_v = -1e30f;
    int32_t best_i = 0;

    for (uint32_t row = start; row < V; row += stride) {
        const __nv_bfloat16* wr = W + (size_t)row * D;
        float acc = 0.0f;
        for (uint32_t k = lane * 8; k < D; k += 256) {
            uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            uint4 xv = *reinterpret_cast<const uint4*>(xb + k);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(w2[j]);
                float2 xf = __bfloat1622float2(x2[j]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            if (rep_bitmap && rep_penalty > 1.0f && (rep_bitmap[row >> 3] & (1u << (row & 7)))) {
                acc = (acc > 0.0f) ? (acc / rep_penalty) : (acc * rep_penalty);
            }
            if (acc > best_v) {
                best_v = acc;
                best_i = (int32_t)row;
            }
        }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0]; int32_t bi = si[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (sv[w] > bv) { bv = sv[w]; bi = si[w]; }
        }
        part_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        part_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

template <int BM>
__global__ void k_lm_head_fp8_partmax_ws(const uint8_t* __restrict__ W, float w_scale,
                                         const __nv_bfloat16* __restrict__ X,
                                         const uint8_t* __restrict__ rep_bitmap, float rep_penalty,
                                         float* __restrict__ part_val,
                                         int32_t* __restrict__ part_idx,
                                         uint32_t B, uint32_t V, uint32_t D) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t nwarps = blockDim.x >> 5;
    uint32_t stride = gridDim.x * nwarps;
    uint32_t start = blockIdx.x * nwarps + wid;
    uint32_t b0 = blockIdx.y * BM;
    if (b0 >= B) return;

    float best_v[BM];
    int32_t best_i[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { best_v[m] = -1e30f; best_i[m] = 0; }

    for (uint32_t row = start; row < V; row += stride) {
        const uint8_t* wr = W + (size_t)row * D;
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        for (uint32_t k = lane * 16; k < D; k += 512) {
            uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv);
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = fp8x2_e4m3_to_f32x2(w16[j]);

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (b0 + (uint32_t)m < B) {
                    const __nv_bfloat16* xb = X + (size_t)(b0 + m) * D + k;
                    uint4 xv0 = *reinterpret_cast<const uint4*>(xb);
                    uint4 xv1 = *reinterpret_cast<const uint4*>(xb + 8);
                    const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2_0[j]);
                        acc[m] = fmaf(wf[j].x, xf.x, acc[m]);
                        acc[m] = fmaf(wf[j].y, xf.y, acc[m]);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2_1[j]);
                        acc[m] = fmaf(wf[j + 4].x, xf.x, acc[m]);
                        acc[m] = fmaf(wf[j + 4].y, xf.y, acc[m]);
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (b0 + (uint32_t)m < B) {
                float s = warp_sum(acc[m]) * w_scale;
                if (lane == 0) {
                    if (rep_bitmap && rep_penalty > 1.0f && (rep_bitmap[row >> 3] & (1u << (row & 7)))) {
                        s = (s > 0.0f) ? (s / rep_penalty) : (s * rep_penalty);
                    }
                    if (s > best_v[m]) { best_v[m] = s; best_i[m] = (int32_t)row; }
                }
            }
        }
    }

    __shared__ float sv[BM][8];
    __shared__ int32_t si[BM][8];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) { sv[m][wid] = best_v[m]; si[m][wid] = best_i[m]; }
    }
    __syncthreads();
    if (threadIdx.x < BM && b0 + threadIdx.x < B) {
        uint32_t m = threadIdx.x;
        float bv = sv[m][0]; int32_t bi = si[m][0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (sv[m][w] > bv) { bv = sv[m][w]; bi = si[m][w]; }
        }
        part_val[(size_t)(b0 + m) * gridDim.x + blockIdx.x] = bv;
        part_idx[(size_t)(b0 + m) * gridDim.x + blockIdx.x] = bi;
    }
}

__global__ void k_lm_head_fp8_partmax(const uint8_t* __restrict__ W, float w_scale,
                                      const __nv_bfloat16* __restrict__ X,
                                      const uint8_t* __restrict__ rep_bitmap, float rep_penalty,
                                      float* __restrict__ part_val,
                                      int32_t* __restrict__ part_idx,
                                      uint32_t B, uint32_t V, uint32_t D) {
    uint32_t b = blockIdx.y;
    if (b >= B) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t nwarps = blockDim.x >> 5;
    uint32_t stride = gridDim.x * nwarps;
    uint32_t start = blockIdx.x * nwarps + wid;
    const __nv_bfloat16* xb = X + (size_t)b * D;

    float best_v = -1e30f;
    int32_t best_i = 0;

    for (uint32_t row = start; row < V; row += stride) {
        const uint8_t* wr = W + (size_t)row * D;
        float acc = 0.0f;
        for (uint32_t k = lane * 16; k < D; k += 512) {
            uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wv);
            uint4 xv0 = *reinterpret_cast<const uint4*>(xb + k);
            uint4 xv1 = *reinterpret_cast<const uint4*>(xb + k + 8);
            const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = fp8x2_e4m3_to_f32x2(w16[j]);
                float2 xf = __bfloat1622float2(x2_0[j]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = fp8x2_e4m3_to_f32x2(w16[j + 4]);
                float2 xf = __bfloat1622float2(x2_1[j]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
        acc = warp_sum(acc) * w_scale;
        if (lane == 0) {
            if (rep_bitmap && rep_penalty > 1.0f && (rep_bitmap[row >> 3] & (1u << (row & 7)))) {
                acc = (acc > 0.0f) ? (acc / rep_penalty) : (acc * rep_penalty);
            }
            if (acc > best_v) {
                best_v = acc;
                best_i = (int32_t)row;
            }
        }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0]; int32_t bi = si[0];
        for (uint32_t w = 1; w < nwarps; ++w) {
            if (sv[w] > bv) { bv = sv[w]; bi = si[w]; }
        }
        part_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        part_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

__global__ void k_argmax_final(const float* __restrict__ part_val,
                               const int32_t* __restrict__ part_idx,
                               int32_t* __restrict__ out_ids,
                               uint32_t B, uint32_t num_tg) {
    uint32_t b = blockIdx.x;
    if (b >= B || threadIdx.x != 0) return;
    const float* pv = part_val + (size_t)b * num_tg;
    const int32_t* pi = part_idx + (size_t)b * num_tg;
    float bv = pv[0];
    int32_t bi = pi[0];
    for (uint32_t i = 1; i < num_tg; ++i) {
        if (pv[i] > bv) { bv = pv[i]; bi = pi[i]; }
    }
    out_ids[b] = bi;
}

// ============================================================================
// C-ABI Exports
// ============================================================================

extern "C" {

void* rb_nem3_alloc_managed(size_t bytes) {
    void* p = nullptr;
    NEM3_CHECK(cudaMallocManaged(&p, bytes));
    return p;
}
void* rb_nem3_alloc_device(size_t bytes) {
    void* p = nullptr;
    NEM3_CHECK(cudaMalloc(&p, bytes));
    return p;
}
void rb_nem3_prefetch_gpu(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeDevice;
    loc.id = 0;
    cudaMemAdvise(ptr, bytes, cudaMemAdviseSetPreferredLocation, loc);
    cudaMemAdvise(ptr, bytes, cudaMemAdviseSetReadMostly, loc);
    cudaMemPrefetchAsync(ptr, bytes, loc, 0, cudaStreamPerThread);
    cudaStreamSynchronize(cudaStreamPerThread);
    cudaGetLastError();
}
void* rb_nem3_register_host(void* host_ptr, size_t bytes) {
    // On Grace-Blackwell (GB10) with HMM/ATS, file-backed mmap pointers are directly GPU-accessible!
    // Hint ReadMostly + AccessedBy(GPU 0) so the driver maps 2 MiB page-table entries cleanly without mlock OOM.
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeDevice;
    loc.id = 0;
    cudaMemAdvise(host_ptr, bytes, cudaMemAdviseSetReadMostly, loc);
    cudaMemAdvise(host_ptr, bytes, cudaMemAdviseSetAccessedBy, loc);
    cudaGetLastError();
    return host_ptr;
}
void rb_nem3_unregister_host(void* host_ptr) {
    if (host_ptr) {
        cudaHostUnregister(host_ptr);
        cudaGetLastError();
    }
}
void rb_nem3_free(void* ptr) { if (ptr) NEM3_CHECK(cudaFree(ptr)); }
void rb_nem3_memset(void* ptr, int value, size_t bytes) { NEM3_CHECK(cudaMemset(ptr, value, bytes)); }
void rb_nem3_memcpy_h2d(void* dst, const void* src, size_t bytes) { NEM3_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice)); }
void rb_nem3_memcpy_d2h(void* dst, const void* src, size_t bytes) { NEM3_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost)); }
void rb_nem3_memcpy_d2d(void* dst, const void* src, size_t bytes) { NEM3_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice)); }
void rb_nem3_sync(void) { NEM3_CHECK(cudaDeviceSynchronize()); }
void rb_nem3_device_name(char* buf, size_t buf_len) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        snprintf(buf, buf_len, "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
    } else {
        snprintf(buf, buf_len, "CUDA GPU");
    }
}

void rb_nem3_embed_bf16(const void* embed_bf16, const int32_t* ids, void* out_bf16, uint32_t B, uint32_t D) {
    dim3 grid((D / 8 + 255) / 256, B);
    k_embed_bf16<<<grid, 256>>>((const __nv_bfloat16*)embed_bf16, ids, (__nv_bfloat16*)out_bf16, B, D);
}

void rb_nem3_rmsnorm_bf16(const void* x_bf16, const void* w_bf16, void* out_bf16, uint32_t B, uint32_t D, float eps) {
    k_rmsnorm_bf16<<<B, 256>>>((const __nv_bfloat16*)x_bf16, (const __nv_bfloat16*)w_bf16, (__nv_bfloat16*)out_bf16, B, D, eps);
}

void rb_nem3_residual_add_bf16(void* res_bf16, const void* delta_bf16, uint32_t n) {
    uint32_t blocks = (n / 8 + 255) / 256;
    k_residual_add_bf16<<<blocks, 256>>>((__nv_bfloat16*)res_bf16, (const __nv_bfloat16*)delta_bf16, n);
}

void rb_nem3_relu2_bf16(void* x_bf16, uint32_t n) {
    uint32_t blocks = (n / 8 + 255) / 256;
    k_relu2_bf16<<<blocks, 256>>>((__nv_bfloat16*)x_bf16, n);
}

static cublasHandle_t s_cublas = nullptr;
static __nv_bfloat16* s_deq_bf16 = nullptr;
static size_t s_deq_bf16_cap = 0;

using pfn_cublasCreate = cublasStatus_t (*)(cublasHandle_t*);
using pfn_cublasSetStream = cublasStatus_t (*)(cublasHandle_t, cudaStream_t);
using pfn_cublasGemmEx = cublasStatus_t (*)(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*,
    const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int,
    const void*, void*, cudaDataType_t, int,
    cublasComputeType_t, cublasGemmAlgo_t);
static pfn_cublasCreate s_cublasCreate = nullptr;
static pfn_cublasSetStream s_cublasSetStream = nullptr;
static pfn_cublasGemmEx s_cublasGemmEx = nullptr;
static bool s_cublas_tried = false;

static bool ensure_cublas_and_deq(size_t need_elems) {
    if (!s_cublas_tried) {
        s_cublas_tried = true;
        const char* names[] = {"libcublas.so.13", "libcublas.so.12", "libcublas.so"};
        void* lib = nullptr;
        for (const char* n : names) {
            lib = dlopen(n, RTLD_LAZY | RTLD_LOCAL);
            if (lib) break;
        }
        if (lib) {
            s_cublasCreate = (pfn_cublasCreate)dlsym(lib, "cublasCreate_v2");
            s_cublasSetStream = (pfn_cublasSetStream)dlsym(lib, "cublasSetStream_v2");
            s_cublasGemmEx = (pfn_cublasGemmEx)dlsym(lib, "cublasGemmEx");
            if (s_cublasCreate && s_cublasSetStream && s_cublasGemmEx) {
                if (s_cublasCreate(&s_cublas) == CUBLAS_STATUS_SUCCESS) {
                    s_cublasSetStream(s_cublas, cudaStreamPerThread);
                } else {
                    s_cublas = nullptr;
                }
            }
        }
    }
    if (!s_cublas) return false;
    if (need_elems > s_deq_bf16_cap) {
        if (s_deq_bf16) cudaFree(s_deq_bf16);
        cudaMalloc(&s_deq_bf16, need_elems * sizeof(__nv_bfloat16));
        s_deq_bf16_cap = need_elems;
    }
    return true;
}

void rb_nem3_linear_bf16(const void* W_bf16, const void* x_bf16, void* y_bf16, uint32_t B, uint32_t N, uint32_t K) {
    if (B >= 16 && ensure_cublas_and_deq(0)) {
        float alpha = 1.0f, beta = 0.0f;
        s_cublasGemmEx(s_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                       (int)N, (int)B, (int)K,
                       &alpha,
                       W_bf16, CUDA_R_16BF, (int)K,
                       x_bf16, CUDA_R_16BF, (int)K,
                       &beta,
                       y_bf16, CUDA_R_16BF, (int)N,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return;
    }
    if (B == 1) {
        dim3 grid((N + 3) / 4, 1);
        k_linear_bf16_ws<1><<<grid, 128>>>((const __nv_bfloat16*)W_bf16, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    } else if (B <= 4) {
        dim3 grid((N + 3) / 4, (B + 3) / 4);
        k_linear_bf16_ws<4><<<grid, 128>>>((const __nv_bfloat16*)W_bf16, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    } else if (B <= 8) {
        dim3 grid((N + 3) / 4, (B + 7) / 8);
        k_linear_bf16_ws<8><<<grid, 128>>>((const __nv_bfloat16*)W_bf16, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    } else {
        dim3 grid((N + 3) / 4, (B + 15) / 16);
        k_linear_bf16_ws<16><<<grid, 128>>>((const __nv_bfloat16*)W_bf16, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    }
}

void rb_nem3_linear_fp8(const void* W_fp8, float w_scale, const void* x_bf16, void* y_bf16, uint32_t B, uint32_t N, uint32_t K) {
    if (B >= 16 && (K & 15) == 0 && ensure_cublas_and_deq((size_t)N * K)) {
        size_t nblk = ((size_t)N * K) >> 4;
        k_dequant_fp8_to_bf16<<<(uint32_t)((nblk + 255) / 256), 256>>>((const uint8_t*)W_fp8, s_deq_bf16, nblk);
        float alpha = w_scale, beta = 0.0f;
        s_cublasGemmEx(s_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                       (int)N, (int)B, (int)K,
                       &alpha,
                       s_deq_bf16, CUDA_R_16BF, (int)K,
                       x_bf16, CUDA_R_16BF, (int)K,
                       &beta,
                       y_bf16, CUDA_R_16BF, (int)N,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return;
    }
    if (B == 1) {
        dim3 grid((N + 3) / 4, 1);
        k_linear_fp8_ws<1><<<grid, 128>>>((const uint8_t*)W_fp8, w_scale, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    } else if (B <= 4) {
        dim3 grid((N + 3) / 4, (B + 3) / 4);
        k_linear_fp8_ws<4><<<grid, 128>>>((const uint8_t*)W_fp8, w_scale, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    } else if (B <= 8) {
        dim3 grid((N + 3) / 4, (B + 7) / 8);
        k_linear_fp8_ws<8><<<grid, 128>>>((const uint8_t*)W_fp8, w_scale, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    } else {
        dim3 grid((N + 3) / 4, (B + 15) / 16);
        k_linear_fp8_ws<16><<<grid, 128>>>((const uint8_t*)W_fp8, w_scale, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    }
}

void rb_nem3_linear_nvfp4(const void* W_u8, const void* W_scale_fp8, float w_scale2, const void* x_bf16, void* y_bf16, uint32_t B, uint32_t N, uint32_t K) {
    if (B >= 16 && (K & 15) == 0 && ensure_cublas_and_deq((size_t)N * K)) {
        size_t nblk = ((size_t)N * K) >> 4;
        k_dequant_nvfp4_to_bf16<<<(uint32_t)((nblk + 255) / 256), 256>>>((const uint8_t*)W_u8, (const uint8_t*)W_scale_fp8, s_deq_bf16, nblk);
        float alpha = w_scale2, beta = 0.0f;
        s_cublasGemmEx(s_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                       (int)N, (int)B, (int)K,
                       &alpha,
                       s_deq_bf16, CUDA_R_16BF, (int)K,
                       x_bf16, CUDA_R_16BF, (int)K,
                       &beta,
                       y_bf16, CUDA_R_16BF, (int)N,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return;
    }
    if (B == 1) {
        dim3 grid((N + 3) / 4, 1);
        k_linear_nvfp4_ws<1><<<grid, 128>>>((const uint8_t*)W_u8, (const uint8_t*)W_scale_fp8, w_scale2, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    } else if (B <= 4) {
        dim3 grid((N + 3) / 4, (B + 3) / 4);
        k_linear_nvfp4_ws<4><<<grid, 128>>>((const uint8_t*)W_u8, (const uint8_t*)W_scale_fp8, w_scale2, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    } else if (B <= 8) {
        dim3 grid((N + 3) / 4, (B + 7) / 8);
        k_linear_nvfp4_ws<8><<<grid, 128>>>((const uint8_t*)W_u8, (const uint8_t*)W_scale_fp8, w_scale2, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    } else {
        dim3 grid((N + 3) / 4, (B + 15) / 16);
        k_linear_nvfp4_ws<16><<<grid, 128>>>((const uint8_t*)W_u8, (const uint8_t*)W_scale_fp8, w_scale2, (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)y_bf16, B, N, K);
    }
}

void rb_nem3_router_topk(
    const void* gate_w_bf16, const float* corr_bias_f32, const void* x_bf16,
    int32_t* out_ids, float* out_wts,
    uint32_t B, uint32_t E, uint32_t D, uint32_t topK, float scaling_factor)
{
    k_router_topk<<<B, 256>>>((const __nv_bfloat16*)gate_w_bf16, corr_bias_f32,
                              (const __nv_bfloat16*)x_bf16, out_ids, out_wts,
                              B, E, D, topK, scaling_factor);
}

static uint32_t* s_grp_num_u = nullptr;
static int32_t*  s_grp_e = nullptr;
static uint8_t*  s_grp_mask = nullptr;
static uint8_t*  s_grp_slot = nullptr;

static uint32_t* s_tile_num = nullptr;
static int32_t*  s_tile_e = nullptr;
static uint8_t*  s_tile_cnt = nullptr;
static uint8_t*  s_tile_b = nullptr;
static uint8_t*  s_tile_slot = nullptr;
static float*    s_moe_accum = nullptr;
static size_t    s_moe_accum_cap = 0;
static uint32_t* s_d_pos = nullptr;

static void ensure_moe_group_bufs() {
    if (!s_grp_num_u) {
        cudaMalloc(&s_grp_num_u, sizeof(uint32_t));
        cudaMalloc(&s_grp_e, 256 * sizeof(int32_t));
        cudaMalloc(&s_grp_mask, 256 * sizeof(uint8_t));
        cudaMalloc(&s_grp_slot, 256 * 8 * sizeof(uint8_t));
    }
}

static void ensure_moe_tile_bufs() {
    if (!s_tile_num) {
        cudaMalloc(&s_tile_num, sizeof(uint32_t));
        cudaMalloc(&s_tile_e, 1024 * sizeof(int32_t));
        cudaMalloc(&s_tile_cnt, 1024 * sizeof(uint8_t));
        cudaMalloc(&s_tile_b, 1024 * 16 * sizeof(uint8_t));
        cudaMalloc(&s_tile_slot, 1024 * 16 * sizeof(uint8_t));
    }
}

static void ensure_moe_accum(size_t need) {
    if (need > s_moe_accum_cap) {
        if (s_moe_accum) cudaFree(s_moe_accum);
        cudaMalloc(&s_moe_accum, need);
        s_moe_accum_cap = need;
    }
}

void rb_nem3_ensure_scratch(uint32_t maxB, uint32_t L) {
    ensure_moe_group_bufs();
    ensure_moe_tile_bufs();
    ensure_moe_accum((size_t)maxB * L * sizeof(float));
    ensure_cublas_and_deq((size_t)18560 * 4096);
    if (!s_d_pos) cudaMalloc(&s_d_pos, sizeof(uint32_t));
}

void rb_nem3_set_pos(uint32_t pos) {
    if (!s_d_pos) cudaMalloc(&s_d_pos, sizeof(uint32_t));
    cudaMemcpyAsync(s_d_pos, &pos, sizeof(uint32_t), cudaMemcpyHostToDevice, cudaStreamPerThread);
}

void rb_nem3_memcpy_d2d_async(void* dst, const void* src, size_t bytes) {
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread);
}

void rb_nem3_graph_begin(void) {
    NEM3_CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal));
}

void* rb_nem3_graph_end(void) {
    cudaGraph_t graph = nullptr;
    NEM3_CHECK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    cudaGraphExec_t exec = nullptr;
    if (graph) {
        NEM3_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
    }
    return (void*)exec;
}

void rb_nem3_graph_launch(void* exec) {
    if (exec) NEM3_CHECK(cudaGraphLaunch((cudaGraphExec_t)exec, cudaStreamPerThread));
}

void rb_nem3_graph_destroy(void* exec) {
    if (exec) cudaGraphExecDestroy((cudaGraphExec_t)exec);
}

void rb_nem3_moe_up_relu2_nvfp4(
    const void* up_w_u8, const void* up_s_fp8, const float* up_s2_f32,
    const void* z_bf16, const int32_t* topk_ids, void* inter_bf16,
    uint32_t B, uint32_t topK, uint32_t I, uint32_t L)
{
    if (B > 1 && B <= 8) {
        ensure_moe_group_bufs();
        k_moe_group_experts<<<1, 32>>>(topk_ids, B, topK, s_grp_num_u, s_grp_e, s_grp_mask, s_grp_slot);
        dim3 grid((I + 7) / 8, B * topK, 1);
        k_moe_up_relu2_nvfp4_grouped<<<grid, 256>>>(
            (const uint8_t*)up_w_u8, (const uint8_t*)up_s_fp8, up_s2_f32,
            (const __nv_bfloat16*)z_bf16, s_grp_num_u, s_grp_e, s_grp_mask, s_grp_slot,
            (__nv_bfloat16*)inter_bf16, B, topK, I, L);
        return;
    }
    if (B >= 16 && B <= 128 && (I & 63) == 0 && (L & 31) == 0) {
        ensure_moe_tile_bufs();
        k_moe_group_experts_tiled16<<<1, 32>>>(topk_ids, B, topK, s_tile_num, s_tile_e, s_tile_cnt, s_tile_b, s_tile_slot);
        uint32_t max_tiles = 512 + (B * topK) / 16 + 1;
        if (max_tiles > B * topK) max_tiles = B * topK;
        if (max_tiles > 1024) max_tiles = 1024;
        dim3 grid(I / 64, max_tiles, 1);
        k_moe_up_relu2_nvfp4_wmma<<<grid, 128>>>(
            (const uint8_t*)up_w_u8, (const uint8_t*)up_s_fp8, up_s2_f32,
            (const __nv_bfloat16*)z_bf16, s_tile_num, s_tile_e, s_tile_cnt, s_tile_b, s_tile_slot,
            (__nv_bfloat16*)inter_bf16, B, topK, I, L);
        return;
    }
    if (B > 8 && B <= 128) {
        ensure_moe_tile_bufs();
        k_moe_group_experts_tiled<<<1, 32>>>(topk_ids, B, topK, s_tile_num, s_tile_e, s_tile_cnt, s_tile_b, s_tile_slot);
        uint32_t max_tiles = 512 + (B * topK) / 8 + 1;
        if (max_tiles > B * topK) max_tiles = B * topK;
        if (max_tiles > 1024) max_tiles = 1024;
        dim3 grid((I + 7) / 8, max_tiles, 1);
        k_moe_up_relu2_nvfp4_tiled<<<grid, 256>>>(
            (const uint8_t*)up_w_u8, (const uint8_t*)up_s_fp8, up_s2_f32,
            (const __nv_bfloat16*)z_bf16, s_tile_num, s_tile_e, s_tile_cnt, s_tile_b, s_tile_slot,
            (__nv_bfloat16*)inter_bf16, B, topK, I, L);
        return;
    }
    dim3 grid((I + 3) / 4, topK, B);
    size_t smem = (size_t)L * sizeof(__nv_bfloat16);
    k_moe_up_relu2_nvfp4<<<grid, 128, smem>>>(
        (const uint8_t*)up_w_u8, (const uint8_t*)up_s_fp8, up_s2_f32,
        (const __nv_bfloat16*)z_bf16, topk_ids, (__nv_bfloat16*)inter_bf16,
        B, topK, I, L);
}

void rb_nem3_moe_down_accum_nvfp4(
    const void* dn_w_u8, const void* dn_s_fp8, const float* dn_s2_f32,
    const void* inter_bf16, const int32_t* topk_ids, const float* topk_wts,
    void* out_latent_bf16,
    uint32_t B, uint32_t topK, uint32_t L, uint32_t I)
{
    size_t need = (size_t)B * L * sizeof(float);
    ensure_moe_accum(need);
    cudaMemsetAsync(s_moe_accum, 0, need, cudaStreamPerThread);
    if (B > 1 && B <= 8) {
        dim3 grid((L + 7) / 8, B * topK, 1);
        k_moe_down_accum_nvfp4_grouped<<<grid, 256>>>(
            (const uint8_t*)dn_w_u8, (const uint8_t*)dn_s_fp8, dn_s2_f32,
            (const __nv_bfloat16*)inter_bf16, topk_wts,
            s_grp_num_u, s_grp_e, s_grp_mask, s_grp_slot,
            s_moe_accum, B, topK, L, I);
    } else if (B >= 16 && B <= 128 && (L & 63) == 0 && (I & 31) == 0) {
        uint32_t max_tiles = 512 + (B * topK) / 16 + 1;
        if (max_tiles > B * topK) max_tiles = B * topK;
        if (max_tiles > 1024) max_tiles = 1024;
        dim3 grid(L / 64, max_tiles, 1);
        k_moe_down_accum_nvfp4_wmma<<<grid, 128>>>(
            (const uint8_t*)dn_w_u8, (const uint8_t*)dn_s_fp8, dn_s2_f32,
            (const __nv_bfloat16*)inter_bf16, topk_wts,
            s_tile_num, s_tile_e, s_tile_cnt, s_tile_b, s_tile_slot,
            s_moe_accum, B, topK, L, I);
    } else if (B > 8 && B <= 128) {
        uint32_t max_tiles = 512 + (B * topK) / 8 + 1;
        if (max_tiles > B * topK) max_tiles = B * topK;
        if (max_tiles > 1024) max_tiles = 1024;
        dim3 grid((L + 7) / 8, max_tiles, 1);
        k_moe_down_accum_nvfp4_tiled<<<grid, 256>>>(
            (const uint8_t*)dn_w_u8, (const uint8_t*)dn_s_fp8, dn_s2_f32,
            (const __nv_bfloat16*)inter_bf16, topk_wts,
            s_tile_num, s_tile_e, s_tile_cnt, s_tile_b, s_tile_slot,
            s_moe_accum, B, topK, L, I);
    } else {
        dim3 grid((L + 3) / 4, topK, B);
        size_t smem = (size_t)I * sizeof(__nv_bfloat16);
        k_moe_down_accum_nvfp4<<<grid, 128, smem>>>(
            (const uint8_t*)dn_w_u8, (const uint8_t*)dn_s_fp8, dn_s2_f32,
            (const __nv_bfloat16*)inter_bf16, topk_ids, topk_wts,
            s_moe_accum, B, topK, L, I);
    }
    uint32_t total = B * L;
    k_f32_to_bf16<<<(total + 255) / 256, 256>>>(s_moe_accum, (__nv_bfloat16*)out_latent_bf16, total);
}

void rb_nem3_moe_up_relu2_q3(
    const void* up_w_u32, const void* up_s_fp8, const float* up_s2_f32,
    const void* z_bf16, const int32_t* topk_ids, void* inter_bf16,
    uint32_t B, uint32_t topK, uint32_t I, uint32_t L)
{
    if (B > 1 && B <= 6) {
        ensure_moe_group_bufs();
        k_moe_group_experts<<<1, 32>>>(topk_ids, B, topK, s_grp_num_u, s_grp_e, s_grp_mask, s_grp_slot);
        dim3 grid((I + 7) / 8, B * topK, 1);
        k_moe_up_relu2_q3_grouped<<<grid, 256>>>(
            (const uint32_t*)up_w_u32, (const uint8_t*)up_s_fp8, up_s2_f32,
            (const __nv_bfloat16*)z_bf16, s_grp_num_u, s_grp_e, s_grp_mask, s_grp_slot,
            (__nv_bfloat16*)inter_bf16, B, topK, I, L);
        return;
    }
    dim3 grid((I + 7) / 8, topK, B);
    k_moe_up_relu2_q3<<<grid, 256>>>(
        (const uint32_t*)up_w_u32, (const uint8_t*)up_s_fp8, up_s2_f32,
        (const __nv_bfloat16*)z_bf16, topk_ids, (__nv_bfloat16*)inter_bf16,
        B, topK, I, L);
}

void rb_nem3_moe_down_accum_q3(
    const void* dn_w_u32, const void* dn_s_fp8, const float* dn_s2_f32,
    const void* inter_bf16, const int32_t* topk_ids, const float* topk_wts,
    void* out_latent_bf16,
    uint32_t B, uint32_t topK, uint32_t L, uint32_t I)
{
    static float* s_accum = nullptr;
    static size_t s_cap = 0;
    size_t need = (size_t)B * L * sizeof(float);
    if (need > s_cap) {
        if (s_accum) cudaFree(s_accum);
        cudaMalloc(&s_accum, need);
        s_cap = need;
    }
    cudaMemsetAsync(s_accum, 0, need);
    if (B > 1 && B <= 6) {
        ensure_moe_group_bufs();
        dim3 grid((L + 7) / 8, B * topK, 1);
        k_moe_down_accum_q3_grouped<<<grid, 256>>>(
            (const uint32_t*)dn_w_u32, (const uint8_t*)dn_s_fp8, dn_s2_f32,
            (const __nv_bfloat16*)inter_bf16, topk_wts,
            s_grp_num_u, s_grp_e, s_grp_mask, s_grp_slot,
            s_accum, B, topK, L, I);
    } else {
        dim3 grid((L + 7) / 8, topK, B);
        k_moe_down_accum_q3<<<grid, 256>>>(
            (const uint32_t*)dn_w_u32, (const uint8_t*)dn_s_fp8, dn_s2_f32,
            (const __nv_bfloat16*)inter_bf16, topk_ids, topk_wts,
            s_accum, B, topK, L, I);
    }
    uint32_t total = B * L;
    k_f32_to_bf16<<<(total + 255) / 256, 256>>>(s_accum, (__nv_bfloat16*)out_latent_bf16, total);
}

void rb_nem3_mamba2_conv1d_silu(
    const void* in_proj_bf16, const void* conv_w_bf16, const void* conv_b_bf16,
    void* conv_state_bf16, void* xbc_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t d_inner, uint32_t conv_dim, uint32_t conv_k)
{
    uint32_t blocks = (conv_dim + 255) / 256;
    k_mamba2_conv1d_silu<<<blocks, 256>>>(
        (const __nv_bfloat16*)in_proj_bf16, (const __nv_bfloat16*)conv_w_bf16,
        (const __nv_bfloat16*)conv_b_bf16, (__nv_bfloat16*)conv_state_bf16,
        (__nv_bfloat16*)xbc_out_bf16, B, total_in_dim, d_inner, conv_dim, conv_k);
}

void rb_nem3_mamba2_ssm_gated_norm(
    const void* in_proj_bf16, const void* xbc_bf16,
    const void* A_log_bf16, const void* D_bf16, const void* dt_bias_bf16,
    const void* norm_w_bf16, float* ssm_state_f32, void* y_tmp_f32, void* y_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t H, uint32_t P, uint32_t N, uint32_t G,
    float dt_min, float eps)
{
    uint32_t d_inner = H * P;
    uint32_t ssm_blocks = (d_inner + 3) / 4;
    k_mamba2_ssm_reg<<<ssm_blocks, 128>>>(
        (const __nv_bfloat16*)in_proj_bf16, (const __nv_bfloat16*)xbc_bf16,
        (const __nv_bfloat16*)A_log_bf16, (const __nv_bfloat16*)D_bf16,
        (const __nv_bfloat16*)dt_bias_bf16, ssm_state_f32, (float*)y_tmp_f32,
        B, total_in_dim, H, P, N, G, dt_min);

    dim3 ggrid(G, B);
    k_mamba2_gated_group_rmsnorm<<<ggrid, 256>>>(
        (const float*)y_tmp_f32, (const __nv_bfloat16*)in_proj_bf16,
        (const __nv_bfloat16*)norm_w_bf16, (__nv_bfloat16*)y_out_bf16,
        B, total_in_dim, d_inner, G, eps);
}

void rb_nem3_mamba2_conv1d_silu_roll(
    const void* in_proj_bf16, const void* conv_w_bf16, const void* conv_b_bf16,
    const void* conv_state_in, void* const* conv_state_out_slots, void* xbc_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t d_inner, uint32_t conv_dim, uint32_t conv_k)
{
    uint32_t blocks = (conv_dim + 255) / 256;
    __nv_bfloat16* o0 = (B > 0) ? (__nv_bfloat16*)conv_state_out_slots[0] : nullptr;
    __nv_bfloat16* o1 = (B > 1) ? (__nv_bfloat16*)conv_state_out_slots[1] : nullptr;
    __nv_bfloat16* o2 = (B > 2) ? (__nv_bfloat16*)conv_state_out_slots[2] : nullptr;
    __nv_bfloat16* o3 = (B > 3) ? (__nv_bfloat16*)conv_state_out_slots[3] : nullptr;
    __nv_bfloat16* o4 = (B > 4) ? (__nv_bfloat16*)conv_state_out_slots[4] : nullptr;
    __nv_bfloat16* o5 = (B > 5) ? (__nv_bfloat16*)conv_state_out_slots[5] : nullptr;
    k_mamba2_conv1d_silu_roll<<<blocks, 256>>>(
        (const __nv_bfloat16*)in_proj_bf16, (const __nv_bfloat16*)conv_w_bf16,
        (const __nv_bfloat16*)conv_b_bf16, (const __nv_bfloat16*)conv_state_in,
        o0, o1, o2, o3, o4, o5, (__nv_bfloat16*)xbc_out_bf16,
        B, total_in_dim, d_inner, conv_dim, conv_k);
}

void rb_nem3_mamba2_ssm_gated_norm_roll(
    const void* in_proj_bf16, const void* xbc_bf16,
    const void* A_log_bf16, const void* D_bf16, const void* dt_bias_bf16,
    const void* norm_w_bf16, const float* ssm_state_in, float* const* ssm_state_out_slots,
    void* y_tmp_f32, void* y_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t H, uint32_t P, uint32_t N, uint32_t G,
    float dt_min, float eps)
{
    uint32_t d_inner = H * P;
    uint32_t ssm_blocks = (d_inner + 3) / 4;
    float* o0 = (B > 0) ? ssm_state_out_slots[0] : nullptr;
    float* o1 = (B > 1) ? ssm_state_out_slots[1] : nullptr;
    float* o2 = (B > 2) ? ssm_state_out_slots[2] : nullptr;
    float* o3 = (B > 3) ? ssm_state_out_slots[3] : nullptr;
    float* o4 = (B > 4) ? ssm_state_out_slots[4] : nullptr;
    float* o5 = (B > 5) ? ssm_state_out_slots[5] : nullptr;
    k_mamba2_ssm_reg_roll<<<ssm_blocks, 128>>>(
        (const __nv_bfloat16*)in_proj_bf16, (const __nv_bfloat16*)xbc_bf16,
        (const __nv_bfloat16*)A_log_bf16, (const __nv_bfloat16*)D_bf16,
        (const __nv_bfloat16*)dt_bias_bf16, ssm_state_in,
        o0, o1, o2, o3, o4, o5, (float*)y_tmp_f32,
        B, total_in_dim, H, P, N, G, dt_min);

    dim3 ggrid(G, B);
    k_mamba2_gated_group_rmsnorm<<<ggrid, 256>>>(
        (const float*)y_tmp_f32, (const __nv_bfloat16*)in_proj_bf16,
        (const __nv_bfloat16*)norm_w_bf16, (__nv_bfloat16*)y_out_bf16,
        B, total_in_dim, d_inner, G, eps);
}

void rb_nem3_concat_bf16(const void* a_bf16, const void* b_bf16, void* out_bf16, uint32_t B, uint32_t D) {
    dim3 grid((D / 8 + 255) / 256, B);
    k_concat_bf16<<<grid, 256>>>((const __nv_bfloat16*)a_bf16, (const __nv_bfloat16*)b_bf16,
                                 (__nv_bfloat16*)out_bf16, B, D);
}

void rb_nem3_kv_append_bf16(
    const void* k_in_bf16, const void* v_in_bf16,
    void* k_cache_bf16, void* v_cache_bf16,
    uint32_t pos, uint32_t B, uint32_t Hkv, uint32_t Hd)
{
    uint32_t kv_dim = Hkv * Hd;
    dim3 grid((kv_dim / 8 + 255) / 256, B);
    k_kv_append_bf16<<<grid, 256>>>((const __nv_bfloat16*)k_in_bf16, (const __nv_bfloat16*)v_in_bf16,
                                    (__nv_bfloat16*)k_cache_bf16, (__nv_bfloat16*)v_cache_bf16,
                                    pos, B, Hkv, Hd);
}

void rb_nem3_attn_nope_gqa_bf16(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    void* out_bf16, uint32_t pos, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Hd)
{
    dim3 grid(Hq, B);
    k_attn_nope_gqa_bf16<<<grid, 32>>>((const __nv_bfloat16*)q_bf16, (const __nv_bfloat16*)k_cache_bf16,
                                       (const __nv_bfloat16*)v_cache_bf16, (__nv_bfloat16*)out_bf16,
                                       pos, B, Hq, Hkv, Hd);
}

static const uint8_t* s_rep_bitmap = nullptr;
static float s_rep_penalty = 1.0f;

void rb_nem3_set_rep_penalty(const uint8_t* rep_bitmap, float penalty) {
    s_rep_bitmap = rep_bitmap;
    s_rep_penalty = penalty;
}

void rb_nem3_rep_update(uint8_t* rep_bitmap, int32_t add_tok, int32_t del_tok, uint32_t V) {
    if (!rep_bitmap) return;
    k_rep_update<<<1, 1>>>(rep_bitmap, add_tok, del_tok, V);
}

void rb_nem3_lm_head_bf16_argmax(
    const void* W_bf16, const void* x_bf16,
    float* part_val, int32_t* part_idx, int32_t* out_ids,
    uint32_t B, uint32_t V, uint32_t D, uint32_t num_tg)
{
    dim3 grid(num_tg, B);
    k_lm_head_bf16_partmax<<<grid, 256>>>((const __nv_bfloat16*)W_bf16, (const __nv_bfloat16*)x_bf16,
                                          s_rep_bitmap, s_rep_penalty,
                                          part_val, part_idx, B, V, D);
    k_argmax_final<<<B, 1>>>(part_val, part_idx, out_ids, B, num_tg);
}

void rb_nem3_mamba2_conv1d_silu_batched(
    const void* in_proj_bf16, const void* conv_w_bf16, const void* conv_b_bf16,
    void* conv_state_pool, void* xbc_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t d_inner, uint32_t conv_dim, uint32_t conv_k)
{
    dim3 grid((conv_dim + 255) / 256, B);
    k_mamba2_conv1d_silu_batched<<<grid, 256>>>(
        (const __nv_bfloat16*)in_proj_bf16, (const __nv_bfloat16*)conv_w_bf16,
        (const __nv_bfloat16*)conv_b_bf16, (__nv_bfloat16*)conv_state_pool,
        (__nv_bfloat16*)xbc_out_bf16, B, total_in_dim, d_inner, conv_dim, conv_k);
}

void rb_nem3_mamba2_ssm_gated_norm_batched(
    const void* in_proj_bf16, const void* xbc_bf16,
    const void* A_log_bf16, const void* D_bf16, const void* dt_bias_bf16,
    const void* norm_w_bf16, float* ssm_state_pool, void* y_tmp_f32, void* y_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t H, uint32_t P, uint32_t N, uint32_t G,
    float dt_min, float eps)
{
    uint32_t d_inner = H * P;
    dim3 sgrid((d_inner + 3) / 4, B);
    k_mamba2_ssm_reg_batched<<<sgrid, 128>>>(
        (const __nv_bfloat16*)in_proj_bf16, (const __nv_bfloat16*)xbc_bf16,
        (const __nv_bfloat16*)A_log_bf16, (const __nv_bfloat16*)D_bf16,
        (const __nv_bfloat16*)dt_bias_bf16, ssm_state_pool, (float*)y_tmp_f32,
        B, total_in_dim, H, P, N, G, dt_min);

    dim3 ggrid(G, B);
    k_mamba2_gated_group_rmsnorm<<<ggrid, 256>>>(
        (const float*)y_tmp_f32, (const __nv_bfloat16*)in_proj_bf16,
        (const __nv_bfloat16*)norm_w_bf16, (__nv_bfloat16*)y_out_bf16,
        B, total_in_dim, d_inner, G, eps);
}

void rb_nem3_kv_append_batched(
    const void* k_in_bf16, const void* v_in_bf16,
    void* k_cache_pool, void* v_cache_pool,
    uint32_t pos, uint32_t B, uint32_t ctx_len, uint32_t Hkv, uint32_t Hd)
{
    uint32_t kv_dim = Hkv * Hd;
    dim3 grid((kv_dim / 8 + 255) / 256, B);
    k_kv_append_batched<<<grid, 256>>>(
        (const __nv_bfloat16*)k_in_bf16, (const __nv_bfloat16*)v_in_bf16,
        (__nv_bfloat16*)k_cache_pool, (__nv_bfloat16*)v_cache_pool,
        pos, B, ctx_len, Hkv, Hd);
}

void rb_nem3_attn_nope_gqa_batched(
    const void* q_bf16, const void* k_cache_pool, const void* v_cache_pool,
    void* out_bf16, uint32_t pos, uint32_t B, uint32_t ctx_len,
    uint32_t Hq, uint32_t Hkv, uint32_t Hd)
{
    dim3 grid(Hq, B);
    k_attn_nope_gqa_batched<<<grid, 32>>>(
        (const __nv_bfloat16*)q_bf16, (const __nv_bfloat16*)k_cache_pool,
        (const __nv_bfloat16*)v_cache_pool, (__nv_bfloat16*)out_bf16,
        pos, B, ctx_len, Hq, Hkv, Hd);
}

void rb_nem3_kv_append_batched_dpos(
    const void* k_in_bf16, const void* v_in_bf16,
    void* k_cache_pool, void* v_cache_pool,
    uint32_t B, uint32_t ctx_len, uint32_t Hkv, uint32_t Hd)
{
    uint32_t kv_dim = Hkv * Hd;
    dim3 grid((kv_dim / 8 + 255) / 256, B);
    k_kv_append_batched_dpos<<<grid, 256>>>(
        (const __nv_bfloat16*)k_in_bf16, (const __nv_bfloat16*)v_in_bf16,
        (__nv_bfloat16*)k_cache_pool, (__nv_bfloat16*)v_cache_pool,
        s_d_pos, B, ctx_len, Hkv, Hd);
}

void rb_nem3_attn_nope_gqa_batched_dpos(
    const void* q_bf16, const void* k_cache_pool, const void* v_cache_pool,
    void* out_bf16, uint32_t B, uint32_t ctx_len,
    uint32_t Hq, uint32_t Hkv, uint32_t Hd)
{
    dim3 grid(Hq, B);
    k_attn_nope_gqa_batched_dpos<<<grid, 32>>>(
        (const __nv_bfloat16*)q_bf16, (const __nv_bfloat16*)k_cache_pool,
        (const __nv_bfloat16*)v_cache_pool, (__nv_bfloat16*)out_bf16,
        s_d_pos, B, ctx_len, Hq, Hkv, Hd);
}

void rb_nem3_kv_append_bf16_dpos(
    const void* k_in_bf16, const void* v_in_bf16,
    void* k_cache_bf16, void* v_cache_bf16,
    uint32_t B, uint32_t Hkv, uint32_t Hd)
{
    uint32_t kv_dim = Hkv * Hd;
    dim3 grid((kv_dim / 8 + 255) / 256, B);
    k_kv_append_bf16_dpos<<<grid, 256>>>(
        (const __nv_bfloat16*)k_in_bf16, (const __nv_bfloat16*)v_in_bf16,
        (__nv_bfloat16*)k_cache_bf16, (__nv_bfloat16*)v_cache_bf16,
        s_d_pos, B, Hkv, Hd);
}

void rb_nem3_attn_nope_gqa_bf16_dpos(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    void* out_bf16, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Hd)
{
    dim3 grid(Hq, B);
    k_attn_nope_gqa_bf16_dpos<<<grid, 32>>>(
        (const __nv_bfloat16*)q_bf16, (const __nv_bfloat16*)k_cache_bf16,
        (const __nv_bfloat16*)v_cache_bf16, (__nv_bfloat16*)out_bf16,
        s_d_pos, B, Hq, Hkv, Hd);
}

void rb_nem3_lm_head_fp8_argmax(
    const void* W_fp8, float w_scale, const void* x_bf16,
    float* part_val, int32_t* part_idx, int32_t* out_ids,
    uint32_t B, uint32_t V, uint32_t D, uint32_t num_tg)
{
    if (B > 1 && B <= 4) {
        dim3 grid(num_tg, 1);
        k_lm_head_fp8_partmax_ws<4><<<grid, 256>>>((const uint8_t*)W_fp8, w_scale, (const __nv_bfloat16*)x_bf16,
                                                   s_rep_bitmap, s_rep_penalty,
                                                   part_val, part_idx, B, V, D);
    } else if (B > 4 && B <= 6) {
        dim3 grid(num_tg, 1);
        k_lm_head_fp8_partmax_ws<6><<<grid, 256>>>((const uint8_t*)W_fp8, w_scale, (const __nv_bfloat16*)x_bf16,
                                                   s_rep_bitmap, s_rep_penalty,
                                                   part_val, part_idx, B, V, D);
    } else if (B > 6) {
        dim3 grid(num_tg, (B + 7) / 8);
        k_lm_head_fp8_partmax_ws<8><<<grid, 256>>>((const uint8_t*)W_fp8, w_scale, (const __nv_bfloat16*)x_bf16,
                                                   s_rep_bitmap, s_rep_penalty,
                                                   part_val, part_idx, B, V, D);
    } else {
        dim3 grid(num_tg, B);
        k_lm_head_fp8_partmax<<<grid, 256>>>((const uint8_t*)W_fp8, w_scale, (const __nv_bfloat16*)x_bf16,
                                             s_rep_bitmap, s_rep_penalty,
                                             part_val, part_idx, B, V, D);
    }
    k_argmax_final<<<B, 1>>>(part_val, part_idx, out_ids, B, num_tg);
}

} // extern "C"
