#include <ATen/ATen.h>
#include <ATen/musa/MUSAContext.h>
#include <c10/musa/MUSAGuard.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <vector>

namespace {

// Warp size on MTT S4000 (mp_22) is 128, composed of four 32-lane shuffle sub-warps.
constexpr int WARP_SZ = 128;

__device__ __forceinline__ float subwarp_reduce_sum_32(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset, 32);
    }
    return val;
}

__device__ __forceinline__ float warp128_reduce_sum_smem(float val, float* smem_4, int lane) {
    val = subwarp_reduce_sum_32(val);
    if ((lane & 31) == 0) smem_4[lane >> 5] = val;
    __syncthreads();
    return smem_4[0] + smem_4[1] + smem_4[2] + smem_4[3];
}

template <typename T>
__device__ __forceinline__ float to_float(T v);
template <> __device__ __forceinline__ float to_float<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_float<__mt_bfloat16>(__mt_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_float(float v);
template <> __device__ __forceinline__ float from_float<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_float<__half>(float v) { return __float2half(v); }
template <> __device__ __forceinline__ __mt_bfloat16 from_float<__mt_bfloat16>(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float fp8_e4m3_to_float(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t mant = b & 0x7u;
    float val = (exp == 0) ? (static_cast<float>(mant) * (1.0f / 512.0f))
                           : __uint_as_float(((exp + 120u) << 23) | (mant << 20));
    return sign ? -val : val;
}

__device__ __forceinline__ float fp8_e5m2_to_float(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp = (b >> 2) & 0x1Fu;
    uint32_t mant = b & 0x3u;
    float val = (exp == 0) ? (static_cast<float>(mant) * (1.0f / 65536.0f))
                           : __uint_as_float(((exp + 112u) << 23) | (mant << 21));
    return sign ? -val : val;
}

// Helper: load 16 T elements via aligned uint4 loads into float register array (fast path for BF16/FP16).
template <typename T>
__device__ __forceinline__ void load_x16_as_float(const T* ptr, float out[16]) {
    if constexpr (sizeof(T) == 2) {
        uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        const T* t0 = reinterpret_cast<const T*>(&v0);
        const T* t1 = reinterpret_cast<const T*>(&v1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = to_float<T>(t0[i]);
            out[i + 8] = to_float<T>(t1[i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = to_float<T>(ptr[i]);
    }
}

// ===========================================================================
// 1. Vectorized W8A16 INT8 GEMV / Multi-Row Decode (reads W ONCE across M_MAX rows!)
//    Uses compile-time unrolled mi indices so acc[M_MAX] stays 100% in registers!
// ===========================================================================
template <typename T, int ROWS_PER_BLOCK, int M_MAX>
__global__ void __launch_bounds__(ROWS_PER_BLOCK * WARP_SZ) w8a16_int8_gemv_kernel(
    const T* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ WS,
    const float* __restrict__ B,
    T* __restrict__ Y,
    int M, int N, int K, int group_size, int group_shift, int num_groups,
    int has_bias, int per_group) {
    __shared__ float sub_sums[ROWS_PER_BLOCK][M_MAX][4];

    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SZ;
    const int lane = tid & (WARP_SZ - 1);
    const int n = blockIdx.x * ROWS_PER_BLOCK + warp_id;
    const int m0 = blockIdx.y * M_MAX;
    const int m_cnt = min(M_MAX, M - m0);

    float acc[M_MAX];
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

    if (n < N && m_cnt > 0) {
        const int8_t* w_row = W + (int64_t)n * K;
        const int k_vec = K >> 4;
        for (int kv = lane; kv < k_vec; kv += WARP_SZ) {
            int k0 = kv << 4;
            uint4 wv = *reinterpret_cast<const uint4*>(w_row + k0);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
            float wf[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) wf[i] = static_cast<float>(wb[i]);
            float gsc = 1.0f;
            if (per_group) {
                int g = (group_shift >= 0) ? (k0 >> group_shift) : (k0 / group_size);
                gsc = WS[(int64_t)n * num_groups + g];
            }
            #pragma unroll
            for (int mi = 0; mi < M_MAX; ++mi) {
                if (mi < m_cnt) {
                    float xf[16];
                    load_x16_as_float<T>(X + (int64_t)(m0 + mi) * K + k0, xf);
                    float s = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) s += wf[i] * xf[i];
                    acc[mi] += per_group ? (s * gsc) : s;
                }
            }
        }
        int k_tail = k_vec << 4;
        for (int k = k_tail + lane; k < K; k += WARP_SZ) {
            float wval = static_cast<float>(w_row[k]);
            if (per_group) {
                int g = (group_shift >= 0) ? (k >> group_shift) : (k / group_size);
                wval *= WS[(int64_t)n * num_groups + g];
            }
            #pragma unroll
            for (int mi = 0; mi < M_MAX; ++mi) {
                if (mi < m_cnt) {
                    acc[mi] += wval * to_float<T>(X[(int64_t)(m0 + mi) * K + k]);
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        float v = subwarp_reduce_sum_32(acc[mi]);
        if ((lane & 31) == 0) sub_sums[warp_id][mi][lane >> 5] = v;
    }
    __syncthreads();

    if (lane == 0 && n < N && m_cnt > 0) {
        float wsc = per_group ? 1.0f : WS[n];
        float bval = has_bias ? B[n] : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (mi < m_cnt) {
                float total = sub_sums[warp_id][mi][0] + sub_sums[warp_id][mi][1] +
                              sub_sums[warp_id][mi][2] + sub_sums[warp_id][mi][3];
                total = total * wsc + bval;
                Y[(int64_t)(m0 + mi) * N + n] = from_float<T>(total);
            }
        }
    }
}

// ===========================================================================
// 2. Vectorized W8A16 FP8 GEMV / Multi-Row Decode (branchless LUT, reads W ONCE across M_MAX!)
// ===========================================================================
template <typename T, int ROWS_PER_BLOCK, int IS_E5M2, int M_MAX>
__global__ void __launch_bounds__(ROWS_PER_BLOCK * WARP_SZ) w8a16_fp8_gemv_kernel(
    const T* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ WS,
    const float* __restrict__ B,
    T* __restrict__ Y,
    int M, int N, int K, int group_size, int group_shift, int num_groups,
    int has_bias, int per_group) {
    __shared__ float lut[256];
    __shared__ float sub_sums[ROWS_PER_BLOCK][M_MAX][4];

    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SZ;
    const int lane = tid & (WARP_SZ - 1);
    if (tid < 256) {
        lut[tid] = IS_E5M2 ? fp8_e5m2_to_float((uint8_t)tid) : fp8_e4m3_to_float((uint8_t)tid);
    }
    __syncthreads();

    const int m0 = blockIdx.y * M_MAX;
    const int m_cnt = min(M_MAX, M - m0);
    const int n = blockIdx.x * ROWS_PER_BLOCK + warp_id;

    float acc[M_MAX];
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

    if (n < N && m_cnt > 0) {
        const uint8_t* w_row = W + (int64_t)n * K;
        const int k_vec = K >> 4;
        for (int kv = lane; kv < k_vec; kv += WARP_SZ) {
            int k0 = kv << 4;
            uint4 wv = *reinterpret_cast<const uint4*>(w_row + k0);
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            float wf[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) wf[i] = lut[wb[i]];
            float gsc = 1.0f;
            if (per_group) {
                int g = (group_shift >= 0) ? (k0 >> group_shift) : (k0 / group_size);
                gsc = WS[(int64_t)n * num_groups + g];
            }
            #pragma unroll
            for (int mi = 0; mi < M_MAX; ++mi) {
                if (mi < m_cnt) {
                    float xf[16];
                    load_x16_as_float<T>(X + (int64_t)(m0 + mi) * K + k0, xf);
                    float s = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) s += wf[i] * xf[i];
                    acc[mi] += per_group ? (s * gsc) : s;
                }
            }
        }
        int k_tail = k_vec << 4;
        for (int k = k_tail + lane; k < K; k += WARP_SZ) {
            float wval = lut[w_row[k]];
            if (per_group) {
                int g = (group_shift >= 0) ? (k >> group_shift) : (k / group_size);
                wval *= WS[(int64_t)n * num_groups + g];
            }
            #pragma unroll
            for (int mi = 0; mi < M_MAX; ++mi) {
                if (mi < m_cnt) {
                    acc[mi] += wval * to_float<T>(X[(int64_t)(m0 + mi) * K + k]);
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        float v = subwarp_reduce_sum_32(acc[mi]);
        if ((lane & 31) == 0) sub_sums[warp_id][mi][lane >> 5] = v;
    }
    __syncthreads();

    if (lane == 0 && n < N && m_cnt > 0) {
        float wsc = per_group ? 1.0f : WS[n];
        float bval = has_bias ? B[n] : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < M_MAX; ++mi) {
            if (mi < m_cnt) {
                float total = sub_sums[warp_id][mi][0] + sub_sums[warp_id][mi][1] +
                              sub_sums[warp_id][mi][2] + sub_sums[warp_id][mi][3];
                total = total * wsc + bval;
                Y[(int64_t)(m0 + mi) * N + n] = from_float<T>(total);
            }
        }
    }
}

// ===========================================================================
// 3. ZERO-BARRIER 32-lane sub-warp W4A16 INT4 Group-Wise GEMV / Multi-Row Decode!
//    Compile-time unrolled mi indices keep acc[M_MAX] 100% in registers (zero spills!).
// ===========================================================================
template <typename T, int SUBS_PER_BLOCK, int HAS_ZEROS, int M_MAX>
__global__ void __launch_bounds__(SUBS_PER_BLOCK * 32) w4a16_int4_gemv_kernel(
    const T* __restrict__ X,
    const uint8_t* __restrict__ WP,
    const float* __restrict__ SC,
    const float* __restrict__ ZP,
    const float* __restrict__ B,
    T* __restrict__ Y,
    int M, int N, int K, int group_size, int group_shift, int num_groups, int has_bias) {
    const int sub_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * SUBS_PER_BLOCK + sub_id;
    const int m0 = blockIdx.y * M_MAX;
    const int m_cnt = min(M_MAX, M - m0);
    if (n >= N || m_cnt <= 0) return;

    const int K2 = K >> 1;
    const uint8_t* wp_row = WP + (int64_t)n * K2;
    const float* sc_row = SC + (int64_t)n * num_groups;
    const float* zp_row = HAS_ZEROS ? (ZP + (int64_t)n * num_groups) : nullptr;
    const int k2_vec = K2 >> 4;  // K / 32

    float acc[M_MAX];
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) acc[mi] = 0.0f;

    for (int kv = lane; kv < k2_vec; kv += 32) {
        int b0 = kv << 4;
        int k0 = kv << 5;
        uint4 pv = *reinterpret_cast<const uint4*>(wp_row + b0);
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pv);
        int g = (group_shift >= 0) ? (k0 >> group_shift) : (k0 / group_size);
        float sc = sc_row[g];
        float zp = HAS_ZEROS ? zp_row[g] : (-8.0f * sc);

        if constexpr (M_MAX == 1) {
            const T* x_row = X + (int64_t)m0 * K;
            float s = 0.0f;
            if constexpr (sizeof(T) == 2) {
                #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    uint4 xv = *reinterpret_cast<const uint4*>(x_row + k0 + blk * 8);
                    const T* xt = reinterpret_cast<const T*>(&xv);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint8_t byte = pb[blk * 4 + i];
                        if constexpr (HAS_ZEROS) {
                            s += (static_cast<float>(byte & 0x0Fu) * sc + zp) * to_float<T>(xt[2 * i]);
                            s += (static_cast<float>((byte >> 4) & 0x0Fu) * sc + zp) * to_float<T>(xt[2 * i + 1]);
                        } else {
                            s += static_cast<float>((int)(byte & 0x0Fu) - 8) * to_float<T>(xt[2 * i]);
                            s += static_cast<float>((int)((byte >> 4) & 0x0Fu) - 8) * to_float<T>(xt[2 * i + 1]);
                        }
                    }
                }
                acc[0] += HAS_ZEROS ? s : (s * sc);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    uint8_t byte = pb[i];
                    s += (static_cast<float>(byte & 0x0Fu) * sc + zp) * to_float<T>(x_row[k0 + 2 * i]);
                    s += (static_cast<float>((byte >> 4) & 0x0Fu) * sc + zp) * to_float<T>(x_row[k0 + 2 * i + 1]);
                }
                acc[0] += s;
            }
        } else {
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                float wf[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint8_t byte = pb[blk * 4 + i];
                    if constexpr (HAS_ZEROS) {
                        wf[2 * i] = static_cast<float>(byte & 0x0Fu) * sc + zp;
                        wf[2 * i + 1] = static_cast<float>((byte >> 4) & 0x0Fu) * sc + zp;
                    } else {
                        wf[2 * i] = static_cast<float>((int)(byte & 0x0Fu) - 8) * sc;
                        wf[2 * i + 1] = static_cast<float>((int)((byte >> 4) & 0x0Fu) - 8) * sc;
                    }
                }
                int x_off = k0 + blk * 8;
                #pragma unroll
                for (int mi = 0; mi < M_MAX; ++mi) {
                    if (mi < m_cnt) {
                        const T* xp = X + (int64_t)(m0 + mi) * K + x_off;
                        if constexpr (sizeof(T) == 2) {
                            uint4 xv = *reinterpret_cast<const uint4*>(xp);
                            const T* xt = reinterpret_cast<const T*>(&xv);
                            float s = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) s += wf[i] * to_float<T>(xt[i]);
                            acc[mi] += s;
                        } else {
                            float s = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) s += wf[i] * to_float<T>(xp[i]);
                            acc[mi] += s;
                        }
                    }
                }
            }
        }
    }

    float bval = has_bias ? B[n] : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < M_MAX; ++mi) {
        if (mi < m_cnt) {
            float v = subwarp_reduce_sum_32(acc[mi]);
            if (lane == 0) {
                Y[(int64_t)(m0 + mi) * N + n] = from_float<T>(v + bval);
            }
        }
    }
}

// ===========================================================================
// 4. ZERO-BARRIER Sub-Warp Split-K GQA FlashDecoding (D == 128)
//    1 sub-warp (32 lanes) owns 4 contiguous d-elements (1 full D=128 token!).
//    1 block = 4 sub-warps = 128 threads processing 4 KV tokens in parallel
//    with ZERO __syncthreads() inside the entire KV loop!
//    All GQA heads share K/V loads from HBM exactly ONCE!
// ===========================================================================
template <typename T, int MAX_GQA>
__global__ void __launch_bounds__(WARP_SZ) flash_decode_gqa_stage1_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    float* __restrict__ MID_O,
    float* __restrict__ MID_LSE,
    int B, int Hq, int Hkv, int Sk, int gqa_group, int num_splits,
    int kv_start_lim, float scale) {
    // 4 sub-warps per block (128 threads). Each sub-warp handles stride-4 KV tokens.
    constexpr int SUBS = 4;
    constexpr int D = 128;
    const int tid = threadIdx.x;
    const int sub_id = tid >> 5;   // 0..3
    const int lane = tid & 31;     // 0..31 -> d = lane*4 .. lane*4+3
    const int d0 = lane << 2;

    const int b = blockIdx.x;
    const int hkv = blockIdx.y;
    const int sp = blockIdx.z;

    const int total_len = Sk - kv_start_lim;
    const int chunk = (total_len + num_splits - 1) / num_splits;
    const int n_start = kv_start_lim + sp * chunk;
    const int n_end = min(n_start + chunk, Sk);
    const int hq_base = hkv * gqa_group;

    if (n_start >= n_end) {
        if (tid == 0) {
            for (int g = 0; g < gqa_group; ++g) {
                MID_LSE[((int64_t)b * Hq + hq_base + g) * num_splits + sp] = -INFINITY;
            }
        }
        return;
    }

    float q_reg[MAX_GQA][4];
    float m_i[MAX_GQA];
    float l_i[MAX_GQA];
    float acc[MAX_GQA][4];
    #pragma unroll
    for (int g = 0; g < MAX_GQA; ++g) {
        if (g < gqa_group) {
            const T* qp = Q + ((int64_t)b * Hq + hq_base + g) * D + d0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) q_reg[g][i] = to_float<T>(qp[i]) * scale;
        }
        m_i[g] = -INFINITY;
        l_i[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;
    }

    const int64_t kv_head_off = ((int64_t)b * Hkv + hkv) * (int64_t)Sk * D;
    // ZERO barriers in the loop! Each 32-lane sub-warp computes its own tokens independently.
    for (int s = n_start + sub_id; s < n_end; s += SUBS) {
        const int64_t tok_off = kv_head_off + (int64_t)s * D + d0;
        float k4[4], v4[4];
        if constexpr (sizeof(T) == 2) {
            uint2 kv = *reinterpret_cast<const uint2*>(K + tok_off);
            uint2 vv = *reinterpret_cast<const uint2*>(V + tok_off);
            const T* kt = reinterpret_cast<const T*>(&kv);
            const T* vt = reinterpret_cast<const T*>(&vv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                k4[i] = to_float<T>(kt[i]);
                v4[i] = to_float<T>(vt[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                k4[i] = to_float<T>(K[tok_off + i]);
                v4[i] = to_float<T>(V[tok_off + i]);
            }
        }
        #pragma unroll
        for (int g = 0; g < MAX_GQA; ++g) {
            if (g < gqa_group) {
                float dot = q_reg[g][0] * k4[0] + q_reg[g][1] * k4[1] + q_reg[g][2] * k4[2] + q_reg[g][3] * k4[3];
                dot = subwarp_reduce_sum_32(dot);
                dot = __shfl_sync(0xffffffffu, dot, 0, 32);
                float m_new = fmaxf(m_i[g], dot);
                float alpha = expf(m_i[g] - m_new);
                float p = expf(dot - m_new);
                l_i[g] = l_i[g] * alpha + p;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[g][i] = acc[g][i] * alpha + p * v4[i];
                }
                m_i[g] = m_new;
            }
        }
    }

    // One-time merge of the 4 sub-warps per GQA head via shared memory.
    __shared__ float s_m[MAX_GQA][SUBS];
    __shared__ float s_l[MAX_GQA][SUBS];
    __shared__ float s_o[MAX_GQA][SUBS][D];

    for (int g = 0; g < gqa_group; ++g) {
        if (lane == 0) {
            s_m[g][sub_id] = m_i[g];
            s_l[g][sub_id] = l_i[g];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_o[g][sub_id][d0 + i] = acc[g][i];
        }
    }
    __syncthreads();

    for (int g = 0; g < gqa_group; ++g) {
        int hq = hq_base + g;
        float gm = fmaxf(fmaxf(s_m[g][0], s_m[g][1]), fmaxf(s_m[g][2], s_m[g][3]));
        float w0 = (s_l[g][0] > 0.0f) ? expf(s_m[g][0] - gm) : 0.0f;
        float w1 = (s_l[g][1] > 0.0f) ? expf(s_m[g][1] - gm) : 0.0f;
        float w2 = (s_l[g][2] > 0.0f) ? expf(s_m[g][2] - gm) : 0.0f;
        float w3 = (s_l[g][3] > 0.0f) ? expf(s_m[g][3] - gm) : 0.0f;
        float gl = s_l[g][0] * w0 + s_l[g][1] * w1 + s_l[g][2] * w2 + s_l[g][3] * w3;
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        if (sub_id == 0) {
            float* op = MID_O + (((int64_t)b * Hq + hq) * num_splits + sp) * D + d0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = (s_o[g][0][d0 + i] * w0 + s_o[g][1][d0 + i] * w1 +
                           s_o[g][2][d0 + i] * w2 + s_o[g][3][d0 + i] * w3) * inv_l;
                op[i] = v;
            }
            if (lane == 0) {
                MID_LSE[((int64_t)b * Hq + hq) * num_splits + sp] = gm + logf(fmaxf(gl, 1e-38f));
            }
        }
    }
}

template <typename T, int D_FIXED>
__global__ void __launch_bounds__(WARP_SZ) flash_decode_gqa_stage2_kernel(
    const float* __restrict__ MID_O,
    const float* __restrict__ MID_LSE,
    T* __restrict__ OUT,
    int Hq, int num_splits) {
    const int b = blockIdx.x;
    const int hq = blockIdx.y;
    const int lane = threadIdx.x;
    const int64_t l_base = ((int64_t)b * Hq + hq) * num_splits;
    float m_max = -INFINITY;
    for (int sp = 0; sp < num_splits; ++sp) {
        m_max = fmaxf(m_max, MID_LSE[l_base + sp]);
    }
    float w_sum = 0.0f;
    float acc = 0.0f;
    const int64_t o_base = l_base * D_FIXED;
    for (int sp = 0; sp < num_splits; ++sp) {
        float lse = MID_LSE[l_base + sp];
        if (lse > -1e30f) {
            float w = expf(lse - m_max);
            w_sum += w;
            if (lane < D_FIXED) acc += MID_O[o_base + sp * D_FIXED + lane] * w;
        }
    }
    if (lane < D_FIXED) {
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        OUT[((int64_t)b * Hq + hq) * D_FIXED + lane] = from_float<T>(acc * inv_w);
    }
}

// ===========================================================================
// 5. Vectorized single-tensor AdamW (16-byte uint4 loads = 8 BF16/FP16 elems/lane!)
// ===========================================================================
template <typename T>
__global__ void __launch_bounds__(256) adamw_vec_kernel(
    T* __restrict__ P,
    const T* __restrict__ G,
    T* __restrict__ M,
    T* __restrict__ V,
    int64_t n,
    float lr, float beta1, float beta2, float eps, float wd_factor,
    float inv_bc1, float inv_bc2_sqrt) {
    constexpr int VEC = sizeof(uint4) / sizeof(T);
    const int64_t idx0 = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * VEC;
    if (idx0 + VEC <= n) {
        uint4 pv = *reinterpret_cast<const uint4*>(P + idx0);
        uint4 gv = *reinterpret_cast<const uint4*>(G + idx0);
        uint4 mv = *reinterpret_cast<const uint4*>(M + idx0);
        uint4 vv = *reinterpret_cast<const uint4*>(V + idx0);
        T* pa = reinterpret_cast<T*>(&pv);
        T* ga = reinterpret_cast<T*>(&gv);
        T* ma = reinterpret_cast<T*>(&mv);
        T* va = reinterpret_cast<T*>(&vv);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            float p = to_float<T>(pa[i]) * wd_factor;
            float g = to_float<T>(ga[i]);
            float m = beta1 * to_float<T>(ma[i]) + (1.0f - beta1) * g;
            float v = beta2 * to_float<T>(va[i]) + (1.0f - beta2) * g * g;
            p -= lr * (m * inv_bc1) / (sqrtf(v) * inv_bc2_sqrt + eps);
            pa[i] = from_float<T>(p);
            ma[i] = from_float<T>(m);
            va[i] = from_float<T>(v);
        }
        *reinterpret_cast<uint4*>(P + idx0) = pv;
        *reinterpret_cast<uint4*>(M + idx0) = mv;
        *reinterpret_cast<uint4*>(V + idx0) = vv;
    } else {
        for (int64_t i = idx0; i < n; ++i) {
            float p = to_float<T>(P[i]) * wd_factor;
            float g = to_float<T>(G[i]);
            float m = beta1 * to_float<T>(M[i]) + (1.0f - beta1) * g;
            float v = beta2 * to_float<T>(V[i]) + (1.0f - beta2) * g * g;
            p -= lr * (m * inv_bc1) / (sqrtf(v) * inv_bc2_sqrt + eps);
            P[i] = from_float<T>(p);
            M[i] = from_float<T>(m);
            V[i] = from_float<T>(v);
        }
    }
}

}  // namespace

static inline int pow2_shift(int v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int s = 0;
    while ((1 << s) < v) ++s;
    return s;
}

at::Tensor w8a16_int8_gemv_mp22(
    at::Tensor x, at::Tensor w_q, at::Tensor w_scale, at::Tensor bias, int64_t group_size) {
    c10::musa::MUSAGuard guard(x.device());
    auto xc = x.contiguous();
    auto wqc = w_q.contiguous();
    auto wsc = w_scale.to(at::kFloat).contiguous();
    int has_bias = (bias.defined() && bias.numel() > 0) ? 1 : 0;
    auto bc = has_bias ? bias.to(at::kFloat).contiguous() : at::Tensor();
    const float* bp = has_bias ? bc.data_ptr<float>() : wsc.data_ptr<float>();
    int M = (int)xc.size(0), K = (int)xc.size(1), N = (int)wqc.size(0);
    int per_group = (group_size > 0 && wsc.dim() == 2) ? 1 : 0;
    int num_groups = per_group ? (int)wsc.size(1) : 1;
    int gs = per_group ? (int)group_size : K;
    int gsh = pow2_shift(gs);
    auto y = at::empty({M, N}, xc.options());
    constexpr int RPB = 4;
    dim3 block(RPB * WARP_SZ);
    auto stream = at::musa::getCurrentMUSAStream();
    auto launch = [&](auto dummy) {
        using T = decltype(dummy);
        if (M == 1) {
            dim3 grid((N + RPB - 1) / RPB, 1);
            w8a16_int8_gemv_kernel<T, RPB, 1><<<grid, block, 0, stream>>>(
                reinterpret_cast<const T*>(xc.data_ptr()),
                wqc.data_ptr<int8_t>(), wsc.data_ptr<float>(), bp,
                reinterpret_cast<T*>(y.data_ptr()),
                M, N, K, gs, gsh, num_groups, has_bias, per_group);
        } else {
            constexpr int MB = 8;
            dim3 grid((N + RPB - 1) / RPB, (M + MB - 1) / MB);
            w8a16_int8_gemv_kernel<T, RPB, MB><<<grid, block, 0, stream>>>(
                reinterpret_cast<const T*>(xc.data_ptr()),
                wqc.data_ptr<int8_t>(), wsc.data_ptr<float>(), bp,
                reinterpret_cast<T*>(y.data_ptr()),
                M, N, K, gs, gsh, num_groups, has_bias, per_group);
        }
    };
    if (xc.scalar_type() == at::kBFloat16) launch(__mt_bfloat16{});
    else if (xc.scalar_type() == at::kHalf) launch(__half{});
    else launch(float{});
    return y;
}

at::Tensor w8a16_fp8_gemv_mp22(
    at::Tensor x, at::Tensor w_u8, at::Tensor w_scale, at::Tensor bias, int64_t group_size, bool is_e5m2) {
    c10::musa::MUSAGuard guard(x.device());
    auto xc = x.contiguous();
    auto wuc = w_u8.contiguous();
    auto wsc = w_scale.to(at::kFloat).contiguous();
    int has_bias = (bias.defined() && bias.numel() > 0) ? 1 : 0;
    auto bc = has_bias ? bias.to(at::kFloat).contiguous() : at::Tensor();
    const float* bp = has_bias ? bc.data_ptr<float>() : wsc.data_ptr<float>();
    int M = (int)xc.size(0), K = (int)xc.size(1), N = (int)wuc.size(0);
    int per_group = (group_size > 0 && wsc.dim() == 2) ? 1 : 0;
    int num_groups = per_group ? (int)wsc.size(1) : 1;
    int gs = per_group ? (int)group_size : K;
    int gsh = pow2_shift(gs);
    auto y = at::empty({M, N}, xc.options());
    constexpr int RPB = 4;
    dim3 block(RPB * WARP_SZ);
    auto stream = at::musa::getCurrentMUSAStream();
    auto launch = [&](auto dummy) {
        using T = decltype(dummy);
        if (M == 1) {
            dim3 grid((N + RPB - 1) / RPB, 1);
            if (is_e5m2) {
                w8a16_fp8_gemv_kernel<T, RPB, 1, 1><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const T*>(xc.data_ptr()), wuc.data_ptr<uint8_t>(), wsc.data_ptr<float>(), bp,
                    reinterpret_cast<T*>(y.data_ptr()), M, N, K, gs, gsh, num_groups, has_bias, per_group);
            } else {
                w8a16_fp8_gemv_kernel<T, RPB, 0, 1><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const T*>(xc.data_ptr()), wuc.data_ptr<uint8_t>(), wsc.data_ptr<float>(), bp,
                    reinterpret_cast<T*>(y.data_ptr()), M, N, K, gs, gsh, num_groups, has_bias, per_group);
            }
        } else {
            constexpr int MB = 8;
            dim3 grid((N + RPB - 1) / RPB, (M + MB - 1) / MB);
            if (is_e5m2) {
                w8a16_fp8_gemv_kernel<T, RPB, 1, MB><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const T*>(xc.data_ptr()), wuc.data_ptr<uint8_t>(), wsc.data_ptr<float>(), bp,
                    reinterpret_cast<T*>(y.data_ptr()), M, N, K, gs, gsh, num_groups, has_bias, per_group);
            } else {
                w8a16_fp8_gemv_kernel<T, RPB, 0, MB><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const T*>(xc.data_ptr()), wuc.data_ptr<uint8_t>(), wsc.data_ptr<float>(), bp,
                    reinterpret_cast<T*>(y.data_ptr()), M, N, K, gs, gsh, num_groups, has_bias, per_group);
            }
        }
    };
    if (xc.scalar_type() == at::kBFloat16) launch(__mt_bfloat16{});
    else if (xc.scalar_type() == at::kHalf) launch(__half{});
    else launch(float{});
    return y;
}

at::Tensor w4a16_int4_gemv_mp22(
    at::Tensor x, at::Tensor w_packed, at::Tensor scales, at::Tensor zeros, at::Tensor bias, int64_t group_size) {
    c10::musa::MUSAGuard guard(x.device());
    auto xc = x.contiguous();
    auto wpc = w_packed.contiguous();
    auto scc = scales.to(at::kFloat).contiguous();
    int has_zeros = (zeros.defined() && zeros.numel() > 0) ? 1 : 0;
    auto zpc = has_zeros ? zeros.to(at::kFloat).contiguous() : at::Tensor();
    const float* zpp = has_zeros ? zpc.data_ptr<float>() : scc.data_ptr<float>();
    int has_bias = (bias.defined() && bias.numel() > 0) ? 1 : 0;
    auto bc = has_bias ? bias.to(at::kFloat).contiguous() : at::Tensor();
    const float* bp = has_bias ? bc.data_ptr<float>() : scc.data_ptr<float>();
    int M = (int)xc.size(0), K = (int)xc.size(1), N = (int)wpc.size(0);
    TORCH_CHECK(K % 32 == 0 && group_size >= 32 && (group_size % 32 == 0),
                "w4a16_int4_gemv_mp22 requires K % 32 == 0 and group_size a positive multiple of 32");
    int num_groups = (int)scc.size(1);
    int gsh = pow2_shift((int)group_size);
    auto y = at::empty({M, N}, xc.options());
    constexpr int SUBS = 8;
    dim3 block(SUBS * 32);
    auto stream = at::musa::getCurrentMUSAStream();
    auto launch = [&](auto dummy) {
        using T = decltype(dummy);
        if (M == 1) {
            dim3 grid((N + SUBS - 1) / SUBS, 1);
            if (has_zeros) {
                w4a16_int4_gemv_kernel<T, SUBS, 1, 1><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const T*>(xc.data_ptr()), wpc.data_ptr<uint8_t>(),
                    scc.data_ptr<float>(), zpp, bp, reinterpret_cast<T*>(y.data_ptr()),
                    M, N, K, (int)group_size, gsh, num_groups, has_bias);
            } else {
                w4a16_int4_gemv_kernel<T, SUBS, 0, 1><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const T*>(xc.data_ptr()), wpc.data_ptr<uint8_t>(),
                    scc.data_ptr<float>(), nullptr, bp, reinterpret_cast<T*>(y.data_ptr()),
                    M, N, K, (int)group_size, gsh, num_groups, has_bias);
            }
        } else {
            constexpr int MB = 8;
            dim3 grid((N + SUBS - 1) / SUBS, (M + MB - 1) / MB);
            if (has_zeros) {
                w4a16_int4_gemv_kernel<T, SUBS, 1, MB><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const T*>(xc.data_ptr()), wpc.data_ptr<uint8_t>(),
                    scc.data_ptr<float>(), zpp, bp, reinterpret_cast<T*>(y.data_ptr()),
                    M, N, K, (int)group_size, gsh, num_groups, has_bias);
            } else {
                w4a16_int4_gemv_kernel<T, SUBS, 0, MB><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const T*>(xc.data_ptr()), wpc.data_ptr<uint8_t>(),
                    scc.data_ptr<float>(), nullptr, bp, reinterpret_cast<T*>(y.data_ptr()),
                    M, N, K, (int)group_size, gsh, num_groups, has_bias);
            }
        }
    };
    if (xc.scalar_type() == at::kBFloat16) launch(__mt_bfloat16{});
    else if (xc.scalar_type() == at::kHalf) launch(__half{});
    else launch(float{});
    return y;
}

at::Tensor flash_decode_gqa_mp22(
    at::Tensor q, at::Tensor k, at::Tensor v, double scale, int64_t window_size) {
    c10::musa::MUSAGuard guard(q.device());
    auto qc = q.contiguous();
    auto kc = k.contiguous();
    auto vc = v.contiguous();
    int B = (int)qc.size(0), Hq = (int)qc.size(1), D = (int)qc.size(3);
    int Hkv = (int)kc.size(1), Sk = (int)kc.size(2);
    int gqa = Hq / Hkv;
    TORCH_CHECK(D == 128 && gqa <= 8, "flash_decode_gqa_mp22 expects D==128 and gqa<=8");
    int kv_start = (window_size > 0 && window_size < Sk) ? (Sk - (int)window_size) : 0;
    int eff = Sk - kv_start;
    int num_splits = 1;
    // Target >= 224 CTAs (4x 56 MPs on MTT S4000) for full HBM latency hiding!
    int target_ctas = 224;
    while (num_splits < 64 && B * Hkv * num_splits < target_ctas && eff >= (num_splits * 2) * 32) {
        num_splits *= 2;
    }
    auto mid_o = at::empty({B, Hq, num_splits, D}, qc.options().dtype(at::kFloat));
    auto mid_lse = at::empty({B, Hq, num_splits}, qc.options().dtype(at::kFloat));
    auto out = at::empty({B, Hq, 1, D}, qc.options());
    auto stream = at::musa::getCurrentMUSAStream();
    dim3 g1(B, Hkv, num_splits), g2(B, Hq);
    auto launch = [&](auto dummy) {
        using T = decltype(dummy);
        if (gqa <= 4) {
            flash_decode_gqa_stage1_kernel<T, 4><<<g1, WARP_SZ, 0, stream>>>(
                reinterpret_cast<const T*>(qc.data_ptr()),
                reinterpret_cast<const T*>(kc.data_ptr()),
                reinterpret_cast<const T*>(vc.data_ptr()),
                mid_o.data_ptr<float>(), mid_lse.data_ptr<float>(),
                B, Hq, Hkv, Sk, gqa, num_splits, kv_start, (float)scale);
        } else {
            flash_decode_gqa_stage1_kernel<T, 8><<<g1, WARP_SZ, 0, stream>>>(
                reinterpret_cast<const T*>(qc.data_ptr()),
                reinterpret_cast<const T*>(kc.data_ptr()),
                reinterpret_cast<const T*>(vc.data_ptr()),
                mid_o.data_ptr<float>(), mid_lse.data_ptr<float>(),
                B, Hq, Hkv, Sk, gqa, num_splits, kv_start, (float)scale);
        }
        flash_decode_gqa_stage2_kernel<T, 128><<<g2, WARP_SZ, 0, stream>>>(
            mid_o.data_ptr<float>(), mid_lse.data_ptr<float>(),
            reinterpret_cast<T*>(out.data_ptr()), Hq, num_splits);
    };
    if (qc.scalar_type() == at::kBFloat16) launch(__mt_bfloat16{});
    else if (qc.scalar_type() == at::kHalf) launch(__half{});
    else launch(float{});
    return out;
}

// ===========================================================================
// 6. Single-Launch Multi-Tensor AdamW (up to 16 tensors/launch, zero cudaMalloc!)
// ===========================================================================
constexpr int MT_MAX = 16;
struct AdamWMultiTensorMeta {
    void* p[MT_MAX];
    const void* g[MT_MAX];
    void* m[MT_MAX];
    void* v[MT_MAX];
    int64_t n[MT_MAX];
    int num_tensors;
};

template <typename T, int MAXIMIZE>
__global__ void __launch_bounds__(256) adamw_multi_tensor_kernel(
    AdamWMultiTensorMeta meta,
    float lr, float beta1, float beta2, float eps, float wd_factor,
    float inv_bc1, float inv_bc2_sqrt) {
    // blockIdx.y selects tensor index, blockIdx.x tiles within tensor.
    int t = blockIdx.y;
    if (t >= meta.num_tensors) return;
    T* __restrict__ P = reinterpret_cast<T*>(meta.p[t]);
    const T* __restrict__ G = reinterpret_cast<const T*>(meta.g[t]);
    T* __restrict__ M = reinterpret_cast<T*>(meta.m[t]);
    T* __restrict__ V = reinterpret_cast<T*>(meta.v[t]);
    int64_t n = meta.n[t];

    constexpr int VEC = sizeof(uint4) / sizeof(T);
    const int64_t stride = (int64_t)gridDim.x * blockDim.x * VEC;
    for (int64_t idx0 = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * VEC;
         idx0 < n;
         idx0 += stride) {
        if (idx0 + VEC <= n) {
            uint4 pv = *reinterpret_cast<const uint4*>(P + idx0);
            uint4 gv = *reinterpret_cast<const uint4*>(G + idx0);
            uint4 mv = *reinterpret_cast<const uint4*>(M + idx0);
            uint4 vv = *reinterpret_cast<const uint4*>(V + idx0);
            T* pa = reinterpret_cast<T*>(&pv);
            T* ga = reinterpret_cast<T*>(&gv);
            T* ma = reinterpret_cast<T*>(&mv);
            T* va = reinterpret_cast<T*>(&vv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float p = to_float<T>(pa[i]) * wd_factor;
                float g = to_float<T>(ga[i]);
                if constexpr (MAXIMIZE) g = -g;
                float m = beta1 * to_float<T>(ma[i]) + (1.0f - beta1) * g;
                float v = beta2 * to_float<T>(va[i]) + (1.0f - beta2) * g * g;
                p -= lr * (m * inv_bc1) / (sqrtf(v) * inv_bc2_sqrt + eps);
                pa[i] = from_float<T>(p);
                ma[i] = from_float<T>(m);
                va[i] = from_float<T>(v);
            }
            *reinterpret_cast<uint4*>(P + idx0) = pv;
            *reinterpret_cast<uint4*>(M + idx0) = mv;
            *reinterpret_cast<uint4*>(V + idx0) = vv;
        } else {
            for (int64_t i = idx0; i < n; ++i) {
                float p = to_float<T>(P[i]) * wd_factor;
                float g = to_float<T>(G[i]);
                if constexpr (MAXIMIZE) g = -g;
                float m = beta1 * to_float<T>(M[i]) + (1.0f - beta1) * g;
                float v = beta2 * to_float<T>(V[i]) + (1.0f - beta2) * g * g;
                p -= lr * (m * inv_bc1) / (sqrtf(v) * inv_bc2_sqrt + eps);
                P[i] = from_float<T>(p);
                M[i] = from_float<T>(m);
                V[i] = from_float<T>(v);
            }
        }
    }
}

void adamw_multi_tensor_mp22(
    std::vector<at::Tensor> ps,
    std::vector<at::Tensor> gs,
    std::vector<at::Tensor> ms,
    std::vector<at::Tensor> vs,
    double lr, double beta1, double beta2, double eps, double wd,
    double inv_bc1, double inv_bc2_sqrt, bool maximize) {
    int total = (int)ps.size();
    if (total == 0) return;
    c10::musa::MUSAGuard guard(ps[0].device());
    float wd_factor = (float)(1.0 - lr * wd);
    auto stream = at::musa::getCurrentMUSAStream();
    auto dtype = ps[0].scalar_type();
    int vec = (dtype == at::kFloat) ? 4 : 8;

    for (int base = 0; base < total; base += MT_MAX) {
        int cnt = std::min(MT_MAX, total - base);
        AdamWMultiTensorMeta meta{};
        meta.num_tensors = cnt;
        int64_t max_n = 0;
        for (int i = 0; i < cnt; ++i) {
            meta.p[i] = ps[base + i].data_ptr();
            meta.g[i] = gs[base + i].data_ptr();
            meta.m[i] = ms[base + i].data_ptr();
            meta.v[i] = vs[base + i].data_ptr();
            int64_t ni = ps[base + i].numel();
            meta.n[i] = ni;
            if (ni > max_n) max_n = ni;
        }
        int64_t max_blocks = ((max_n + vec - 1) / vec + 255) / 256;
        // Cap x-blocks reasonably so tiny tensors don't swamp scheduler while large tensors saturate 56 MPs.
        int gx = (int)std::min<int64_t>(max_blocks, 1024);
        dim3 grid(std::max(1, gx), cnt);
        if (dtype == at::kBFloat16) {
            if (maximize) adamw_multi_tensor_kernel<__mt_bfloat16, 1><<<grid, 256, 0, stream>>>(meta, (float)lr, (float)beta1, (float)beta2, (float)eps, wd_factor, (float)inv_bc1, (float)inv_bc2_sqrt);
            else adamw_multi_tensor_kernel<__mt_bfloat16, 0><<<grid, 256, 0, stream>>>(meta, (float)lr, (float)beta1, (float)beta2, (float)eps, wd_factor, (float)inv_bc1, (float)inv_bc2_sqrt);
        } else if (dtype == at::kHalf) {
            if (maximize) adamw_multi_tensor_kernel<__half, 1><<<grid, 256, 0, stream>>>(meta, (float)lr, (float)beta1, (float)beta2, (float)eps, wd_factor, (float)inv_bc1, (float)inv_bc2_sqrt);
            else adamw_multi_tensor_kernel<__half, 0><<<grid, 256, 0, stream>>>(meta, (float)lr, (float)beta1, (float)beta2, (float)eps, wd_factor, (float)inv_bc1, (float)inv_bc2_sqrt);
        } else {
            if (maximize) adamw_multi_tensor_kernel<float, 1><<<grid, 256, 0, stream>>>(meta, (float)lr, (float)beta1, (float)beta2, (float)eps, wd_factor, (float)inv_bc1, (float)inv_bc2_sqrt);
            else adamw_multi_tensor_kernel<float, 0><<<grid, 256, 0, stream>>>(meta, (float)lr, (float)beta1, (float)beta2, (float)eps, wd_factor, (float)inv_bc1, (float)inv_bc2_sqrt);
        }
    }
}

void adamw_step_mp22(
    at::Tensor p, at::Tensor g, at::Tensor m, at::Tensor v,
    double lr, double beta1, double beta2, double eps, double wd,
    double inv_bc1, double inv_bc2_sqrt) {
    c10::musa::MUSAGuard guard(p.device());
    int64_t n = p.numel();
    if (n == 0) return;
    float wd_factor = (float)(1.0 - lr * wd);
    auto stream = at::musa::getCurrentMUSAStream();
    if (p.scalar_type() == at::kBFloat16) {
        constexpr int VEC = sizeof(uint4) / sizeof(__mt_bfloat16);
        int64_t blocks = ((n + VEC - 1) / VEC + 255) / 256;
        adamw_vec_kernel<__mt_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<__mt_bfloat16*>(p.data_ptr()),
            reinterpret_cast<const __mt_bfloat16*>(g.data_ptr()),
            reinterpret_cast<__mt_bfloat16*>(m.data_ptr()),
            reinterpret_cast<__mt_bfloat16*>(v.data_ptr()),
            n, (float)lr, (float)beta1, (float)beta2, (float)eps, wd_factor, (float)inv_bc1, (float)inv_bc2_sqrt);
    } else if (p.scalar_type() == at::kHalf) {
        constexpr int VEC = sizeof(uint4) / sizeof(__half);
        int64_t blocks = ((n + VEC - 1) / VEC + 255) / 256;
        adamw_vec_kernel<__half><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<__half*>(p.data_ptr()),
            reinterpret_cast<const __half*>(g.data_ptr()),
            reinterpret_cast<__half*>(m.data_ptr()),
            reinterpret_cast<__half*>(v.data_ptr()),
            n, (float)lr, (float)beta1, (float)beta2, (float)eps, wd_factor, (float)inv_bc1, (float)inv_bc2_sqrt);
    } else {
        constexpr int VEC = sizeof(uint4) / sizeof(float);
        int64_t blocks = ((n + VEC - 1) / VEC + 255) / 256;
        adamw_vec_kernel<float><<<blocks, 256, 0, stream>>>(
            p.data_ptr<float>(), g.data_ptr<float>(), m.data_ptr<float>(), v.data_ptr<float>(),
            n, (float)lr, (float)beta1, (float)beta2, (float)eps, wd_factor, (float)inv_bc1, (float)inv_bc2_sqrt);
    }
}
