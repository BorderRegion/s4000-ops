#include "common.cuh"

using namespace s4000_csrc;

namespace {

// ===========================================================================
// 1. Vectorized W8A16 INT8 GEMV / Multi-Row Decode (reads W ONCE across M_MAX rows)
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
// 2. Vectorized W8A16 FP8 GEMV / Multi-Row Decode (branchless 256-entry LUT)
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
// 3. Zero-Barrier 32-Lane Sub-Warp W4A16 INT4 Group-Wise GEMV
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

}  // namespace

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
                    scc.data_ptr<float>(), zpp, bp, reinterpret_cast<T*>(y.data_ptr()),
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
                    scc.data_ptr<float>(), zpp, bp, reinterpret_cast<T*>(y.data_ptr()),
                    M, N, K, (int)group_size, gsh, num_groups, has_bias);
            }
        }
    };
    if (xc.scalar_type() == at::kBFloat16) launch(__mt_bfloat16{});
    else if (xc.scalar_type() == at::kHalf) launch(__half{});
    else launch(float{});
    return y;
}
