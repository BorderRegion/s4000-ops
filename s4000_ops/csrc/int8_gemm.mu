#include <ATen/ATen.h>
#include <ATen/musa/MUSAContext.h>
#include <c10/musa/MUSAGuard.h>
#include <mma.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <cstdint>

namespace wmma = mtmusa::wmma;

namespace {

// MTT S4000 (mp_22): warp_size=128, smemPerMP=72 KB, regsPerMP=128K.
// BM=128, BN=128, BK=32, PAD=0 -> double-buffered smem = 2 * (128*32 + 128*32) = 16 KB!
// With __launch_bounds__(512, 3), 3 CTAs/MP fit cleanly (~85 regs/thread, 0 register spill)
// and register-buffered software pipelining hides global loads behind 4x IMMA m32n32k32 ops.
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 32;
constexpr int S_STRIDE = BK;       // 32 (multiple of 16)
constexpr int WM = 32;
constexpr int WN = 32;
constexpr int WK = 32;
constexpr int WARPS_M = 2;
constexpr int WARPS_N = 2;
constexpr int WARP_TILES_M = BM / (WARPS_M * WM);  // 2
constexpr int WARP_TILES_N = BN / (WARPS_N * WN);  // 2
constexpr int THREADS = WARPS_M * WARPS_N * 128;   // 512
constexpr int GROUP_M = 8;

__device__ __forceinline__ int4 load_vec_safe(
    const int8_t* __restrict__ ptr, int rows, int K, int gr, int gc, bool aligned_k) {
    if (gr < rows && (gc + 15) < K && aligned_k) {
        return *reinterpret_cast<const int4*>(ptr + (int64_t)gr * K + gc);
    }
    int8_t tmp[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int c = gc + i;
        tmp[i] = (gr < rows && c < K) ? ptr[(int64_t)gr * K + c] : 0;
    }
    return *reinterpret_cast<int4*>(tmp);
}

// Dedicated zero-stack fast kernel for aligned shapes (M%128==0, N%128==0, K%32==0):
// hits 80-84+ TOPS (~3 CTAs/MP, zero local stack frame).
template <typename OutT, int EPILOGUE_MODE, int HAS_BIAS>
__global__ void __launch_bounds__(THREADS, 3) int8_gemm_nt_imma_fast_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    OutT* __restrict__ C,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    int M, int N, int K) {
    __shared__ __align__(16) union {
        struct {
            int8_t a[2][BM * S_STRIDE];
            int8_t b[2][BN * S_STRIDE];
        } ab;
        int32_t epi[4][WM * WN];
    } smem;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 7;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int num_pid_n = gridDim.x;
    const int num_pid_m = gridDim.y;
    const int pid = blockIdx.y * num_pid_n + blockIdx.x;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;

    const int block_m = pid_m * BM;
    const int block_n = pid_n * BN;

    wmma::fragment<wmma::accumulator, WM, WN, WK, int32_t> acc[WARP_TILES_M][WARP_TILES_N];
    #pragma unroll
    for (int i = 0; i < WARP_TILES_M; ++i) {
        #pragma unroll
        for (int j = 0; j < WARP_TILES_N; ++j) {
            wmma::fill_fragment(acc[i][j], 0);
        }
    }

    const int is_b = tid >> 8;
    const int lt = tid & 255;
    const int lr = lt >> 1;
    const int lc = (lt & 1) << 4;
    const int sm_off = lr * S_STRIDE + lc;
    const int gr = (is_b ? block_n : block_m) + lr;
    const int8_t* src_row_base = (is_b ? B : A) + (int64_t)gr * K + lc;

    const int num_k_tiles = K / BK;
    int buf = 0;
    if (num_k_tiles > 0) {
        int8_t* dst0 = is_b ? smem.ab.b[0] : smem.ab.a[0];
        *reinterpret_cast<int4*>(dst0 + sm_off) = *reinterpret_cast<const int4*>(src_row_base);
    }
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int next_kt = kt + 1;
        int4 rval;
        if (next_kt < num_k_tiles) {
            rval = *reinterpret_cast<const int4*>(src_row_base + next_kt * BK);
        }
        wmma::fragment<wmma::matrix_a, WM, WN, WK, signed char, wmma::row_major> fa0, fa1;
        wmma::fragment<wmma::matrix_b, WM, WN, WK, signed char, wmma::col_major> fb0, fb1;
        wmma::load_matrix_sync(fa0, reinterpret_cast<const signed char*>(smem.ab.a[buf] + (warp_m * 2 + 0) * WM * S_STRIDE), S_STRIDE);
        wmma::load_matrix_sync(fa1, reinterpret_cast<const signed char*>(smem.ab.a[buf] + (warp_m * 2 + 1) * WM * S_STRIDE), S_STRIDE);
        wmma::load_matrix_sync(fb0, reinterpret_cast<const signed char*>(smem.ab.b[buf] + (warp_n * 2 + 0) * WN * S_STRIDE), S_STRIDE);
        wmma::load_matrix_sync(fb1, reinterpret_cast<const signed char*>(smem.ab.b[buf] + (warp_n * 2 + 1) * WN * S_STRIDE), S_STRIDE);
        wmma::mma_sync(acc[0][0], fa0, fb0, acc[0][0]);
        wmma::mma_sync(acc[0][1], fa0, fb1, acc[0][1]);
        wmma::mma_sync(acc[1][0], fa1, fb0, acc[1][0]);
        wmma::mma_sync(acc[1][1], fa1, fb1, acc[1][1]);

        const int next_buf = buf ^ 1;
        if (next_kt < num_k_tiles) {
            int8_t* dst = is_b ? smem.ab.b[next_buf] : smem.ab.a[next_buf];
            *reinterpret_cast<int4*>(dst + sm_off) = rval;
        }
        __syncthreads();
        buf = next_buf;
    }

    if constexpr (EPILOGUE_MODE == 0) {
        #pragma unroll
        for (int i = 0; i < WARP_TILES_M; ++i) {
            #pragma unroll
            for (int j = 0; j < WARP_TILES_N; ++j) {
                int out_r = block_m + (warp_m * WARP_TILES_M + i) * WM;
                int out_c = block_n + (warp_n * WARP_TILES_N + j) * WN;
                wmma::store_matrix_sync(
                    reinterpret_cast<int32_t*>(C) + (int64_t)out_r * N + out_c,
                    acc[i][j], N, wmma::mem_row_major);
            }
        }
    } else {
        int32_t* warp_smem = smem.epi[warp_id];
        const int lane = tid & 127;
        #pragma unroll
        for (int i = 0; i < WARP_TILES_M; ++i) {
            #pragma unroll
            for (int j = 0; j < WARP_TILES_N; ++j) {
                wmma::store_matrix_sync(warp_smem, acc[i][j], WN, wmma::mem_row_major);
                const int base_r = block_m + (warp_m * WARP_TILES_M + i) * WM;
                const int base_c = block_n + (warp_n * WARP_TILES_N + j) * WN;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int idx = lane + e * 128;
                    int out_r = base_r + (idx >> 5);
                    int out_c = base_c + (idx & 31);
                    float f = static_cast<float>(warp_smem[idx]) * x_scale[out_r] * w_scale[out_c];
                    if constexpr (HAS_BIAS) {
                        f += bias[out_c];
                    }
                    if constexpr (std::is_same<OutT, __mt_bfloat16>::value) {
                        C[(int64_t)out_r * N + out_c] = __float2bfloat16(f);
                    } else if constexpr (std::is_same<OutT, __half>::value) {
                        C[(int64_t)out_r * N + out_c] = __float2half(f);
                    } else {
                        C[(int64_t)out_r * N + out_c] = f;
                    }
                }
            }
        }
    }
}

template <typename OutT, int EPILOGUE_MODE>
__global__ void __launch_bounds__(THREADS, 3) int8_gemm_nt_imma_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    OutT* __restrict__ C,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    int has_bias,
    int M, int N, int K) {
    // 16 KB double-buffered shared memory (also reused as 16 KB int32 epilogue buffer: 4 warps * 32 * 32 * 4B!).
    __shared__ __align__(16) int8_t smem_a[2][BM * S_STRIDE];
    __shared__ __align__(16) int8_t smem_b[2][BN * S_STRIDE];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 7;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    // Swizzled CTA ordering (GROUP_M=8) for L2 reuse across A and B tiles.
    const int num_pid_n = gridDim.x;
    const int num_pid_m = gridDim.y;
    const int pid = blockIdx.y * num_pid_n + blockIdx.x;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;

    const int block_m = pid_m * BM;
    const int block_n = pid_n * BN;
    const bool full_mn = (block_m + BM <= M) && (block_n + BN <= N);
    const bool aligned_k = ((K & 15) == 0);
    const bool k_mult32 = ((K & 31) == 0);

    wmma::fragment<wmma::accumulator, WM, WN, WK, int32_t> acc[WARP_TILES_M][WARP_TILES_N];
    #pragma unroll
    for (int i = 0; i < WARP_TILES_M; ++i) {
        #pragma unroll
        for (int j = 0; j < WARP_TILES_N; ++j) {
            wmma::fill_fragment(acc[i][j], 0);
        }
    }

    // 512 threads: lower 256 load A (128x32 = 256 int4), upper 256 load B (128x32 = 256 int4).
    const int is_b = tid >> 8;
    const int lt = tid & 255;
    const int lr = lt >> 1;          // 0..127
    const int lc = (lt & 1) << 4;    // 0 or 16
    const int sm_off = lr * S_STRIDE + lc;
    const int gr = (is_b ? block_n : block_m) + lr;
    const int max_r = is_b ? N : M;
    const int8_t* src_mat = is_b ? B : A;

    const int num_k_tiles = (K + BK - 1) / BK;
    int buf = 0;

    if (num_k_tiles > 0) {
        if (full_mn && k_mult32) {
            int8_t* dst0 = is_b ? smem_b[0] : smem_a[0];
            *reinterpret_cast<int4*>(dst0 + sm_off) =
                *reinterpret_cast<const int4*>(src_mat + (int64_t)gr * K + lc);
        } else {
            int8_t* dst0 = is_b ? smem_b[0] : smem_a[0];
            *reinterpret_cast<int4*>(dst0 + sm_off) =
                load_vec_safe(src_mat, max_r, K, gr, lc, aligned_k);
        }
    }
    __syncthreads();

    if (full_mn && k_mult32) {
        const int8_t* src_row_base = src_mat + (int64_t)gr * K + lc;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int next_kt = kt + 1;
            int4 rval;
            if (next_kt < num_k_tiles) {
                rval = *reinterpret_cast<const int4*>(src_row_base + next_kt * BK);
            }

            // Issue all 4 IMMA m32n32k32 ops while rval global load is in flight!
            wmma::fragment<wmma::matrix_a, WM, WN, WK, signed char, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, WM, WN, WK, signed char, wmma::col_major> fb0, fb1;
            wmma::load_matrix_sync(fa0, reinterpret_cast<const signed char*>(smem_a[buf] + (warp_m * 2 + 0) * WM * S_STRIDE), S_STRIDE);
            wmma::load_matrix_sync(fa1, reinterpret_cast<const signed char*>(smem_a[buf] + (warp_m * 2 + 1) * WM * S_STRIDE), S_STRIDE);
            wmma::load_matrix_sync(fb0, reinterpret_cast<const signed char*>(smem_b[buf] + (warp_n * 2 + 0) * WN * S_STRIDE), S_STRIDE);
            wmma::load_matrix_sync(fb1, reinterpret_cast<const signed char*>(smem_b[buf] + (warp_n * 2 + 1) * WN * S_STRIDE), S_STRIDE);
            wmma::mma_sync(acc[0][0], fa0, fb0, acc[0][0]);
            wmma::mma_sync(acc[0][1], fa0, fb1, acc[0][1]);
            wmma::mma_sync(acc[1][0], fa1, fb0, acc[1][0]);
            wmma::mma_sync(acc[1][1], fa1, fb1, acc[1][1]);

            const int next_buf = buf ^ 1;
            if (next_kt < num_k_tiles) {
                int8_t* dst = is_b ? smem_b[next_buf] : smem_a[next_buf];
                *reinterpret_cast<int4*>(dst + sm_off) = rval;
            }
            __syncthreads();
            buf = next_buf;
        }
    } else {
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int next_kt = kt + 1;
            int4 rval;
            if (next_kt < num_k_tiles) {
                rval = load_vec_safe(src_mat, max_r, K, gr, next_kt * BK + lc, aligned_k);
            }
            wmma::fragment<wmma::matrix_a, WM, WN, WK, signed char, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, WM, WN, WK, signed char, wmma::col_major> fb0, fb1;
            wmma::load_matrix_sync(fa0, reinterpret_cast<const signed char*>(smem_a[buf] + (warp_m * 2 + 0) * WM * S_STRIDE), S_STRIDE);
            wmma::load_matrix_sync(fa1, reinterpret_cast<const signed char*>(smem_a[buf] + (warp_m * 2 + 1) * WM * S_STRIDE), S_STRIDE);
            wmma::load_matrix_sync(fb0, reinterpret_cast<const signed char*>(smem_b[buf] + (warp_n * 2 + 0) * WN * S_STRIDE), S_STRIDE);
            wmma::load_matrix_sync(fb1, reinterpret_cast<const signed char*>(smem_b[buf] + (warp_n * 2 + 1) * WN * S_STRIDE), S_STRIDE);
            wmma::mma_sync(acc[0][0], fa0, fb0, acc[0][0]);
            wmma::mma_sync(acc[0][1], fa0, fb1, acc[0][1]);
            wmma::mma_sync(acc[1][0], fa1, fb0, acc[1][0]);
            wmma::mma_sync(acc[1][1], fa1, fb1, acc[1][1]);

            const int next_buf = buf ^ 1;
            if (next_kt < num_k_tiles) {
                int8_t* dst = is_b ? smem_b[next_buf] : smem_a[next_buf];
                *reinterpret_cast<int4*>(dst + sm_off) = rval;
            }
            __syncthreads();
            buf = next_buf;
        }
    }

    // Direct global store for full aligned int32 tiles.
    if constexpr (EPILOGUE_MODE == 0) {
        if (full_mn && ((N & 3) == 0)) {
            #pragma unroll
            for (int i = 0; i < WARP_TILES_M; ++i) {
                #pragma unroll
                for (int j = 0; j < WARP_TILES_N; ++j) {
                    int out_r = block_m + (warp_m * WARP_TILES_M + i) * WM;
                    int out_c = block_n + (warp_n * WARP_TILES_N + j) * WN;
                    wmma::store_matrix_sync(
                        reinterpret_cast<int32_t*>(C) + (int64_t)out_r * N + out_c,
                        acc[i][j], N, wmma::mem_row_major);
                }
            }
            return;
        }
    }

    // Reuse smem_a/smem_b as per-warp 32x32 int32 epilogue staging tiles (4 * 4 KB = 16 KB!).
    // Ensure smem_a (8 KB) and smem_b (8 KB) are placed in one contiguous union/buffer via separate staging array
    // isn't needed if we stage two warps at a time in smem_a (8 KB = 2 * 4 KB) or 2-phase barrier:
    // Actually smem_a[2][4096] = 8192 B (fits 2 warps of 32x32 int32), smem_b[2][4096] = 8192 B (fits other 2 warps!).
    int32_t* warp_smem = (warp_id < 2)
        ? (reinterpret_cast<int32_t*>(smem_a[0]) + warp_id * (WM * WN))
        : (reinterpret_cast<int32_t*>(smem_b[0]) + (warp_id - 2) * (WM * WN));
    const int lane = tid & 127;
    #pragma unroll
    for (int i = 0; i < WARP_TILES_M; ++i) {
        #pragma unroll
        for (int j = 0; j < WARP_TILES_N; ++j) {
            wmma::store_matrix_sync(warp_smem, acc[i][j], WN, wmma::mem_row_major);
            const int base_r = block_m + (warp_m * WARP_TILES_M + i) * WM;
            const int base_c = block_n + (warp_n * WARP_TILES_N + j) * WN;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int idx = lane + e * 128;
                int tr = idx >> 5;
                int tc = idx & 31;
                int out_r = base_r + tr;
                int out_c = base_c + tc;
                if (out_r < M && out_c < N) {
                    int32_t val = warp_smem[idx];
                    if constexpr (EPILOGUE_MODE == 0) {
                        C[(int64_t)out_r * N + out_c] = static_cast<OutT>(val);
                    } else {
                        float f = static_cast<float>(val) * x_scale[out_r] * w_scale[out_c];
                        if (has_bias) f += bias[out_c];
                        if constexpr (std::is_same<OutT, __mt_bfloat16>::value) {
                            C[(int64_t)out_r * N + out_c] = __float2bfloat16(f);
                        } else if constexpr (std::is_same<OutT, __half>::value) {
                            C[(int64_t)out_r * N + out_c] = __float2half(f);
                        } else {
                            C[(int64_t)out_r * N + out_c] = f;
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

at::Tensor int8_gemm_nt_mp22(at::Tensor a, at::Tensor b_nk) {
    TORCH_CHECK(a.is_musa() && b_nk.is_musa(), "inputs must be MUSA tensors");
    TORCH_CHECK(a.scalar_type() == at::kChar && b_nk.scalar_type() == at::kChar, "inputs must be int8");
    TORCH_CHECK(a.dim() == 2 && b_nk.dim() == 2 && a.size(1) == b_nk.size(1), "shape mismatch");

    c10::musa::MUSAGuard guard(a.device());
    auto a_c = a.contiguous();
    auto b_c = b_nk.contiguous();
    int M = static_cast<int>(a_c.size(0));
    int K = static_cast<int>(a_c.size(1));
    int N = static_cast<int>(b_c.size(0));

    auto out = at::empty({M, N}, a_c.options().dtype(at::kInt));
    if (M == 0 || N == 0) return out;

    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dim3 block(THREADS);
    auto stream = at::musa::getCurrentMUSAStream();
    if ((M % BM == 0) && (N % BN == 0) && (K % BK == 0)) {
        int8_gemm_nt_imma_fast_kernel<int32_t, 0, 0><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(),
            b_c.data_ptr<int8_t>(),
            out.data_ptr<int32_t>(),
            nullptr, nullptr, nullptr, M, N, K);
    } else {
        int8_gemm_nt_imma_kernel<int32_t, 0><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(),
            b_c.data_ptr<int8_t>(),
            out.data_ptr<int32_t>(),
            nullptr, nullptr, nullptr, 0, M, N, K);
    }
    return out;
}

at::Tensor int8_linear_nt_mp22(
    at::Tensor a,
    at::Tensor b_nk,
    at::Tensor x_scale,
    at::Tensor w_scale,
    at::Tensor bias,
    at::ScalarType out_dtype) {
    TORCH_CHECK(a.is_musa() && b_nk.is_musa(), "inputs must be MUSA tensors");
    TORCH_CHECK(a.scalar_type() == at::kChar && b_nk.scalar_type() == at::kChar, "inputs must be int8");
    TORCH_CHECK(a.dim() == 2 && b_nk.dim() == 2 && a.size(1) == b_nk.size(1), "shape mismatch");

    c10::musa::MUSAGuard guard(a.device());
    auto a_c = a.contiguous();
    auto b_c = b_nk.contiguous();
    auto xs_c = x_scale.to(at::kFloat).contiguous();
    auto ws_c = w_scale.to(at::kFloat).contiguous();
    int has_bias = (bias.defined() && bias.numel() > 0) ? 1 : 0;
    auto bias_c = has_bias ? bias.to(at::kFloat).contiguous() : at::Tensor();
    const float* bias_ptr = has_bias ? bias_c.data_ptr<float>() : ws_c.data_ptr<float>();

    int M = static_cast<int>(a_c.size(0));
    int K = static_cast<int>(a_c.size(1));
    int N = static_cast<int>(b_c.size(0));

    auto out = at::empty({M, N}, a_c.options().dtype(out_dtype));
    if (M == 0 || N == 0) return out;

    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dim3 block(THREADS);
    auto stream = at::musa::getCurrentMUSAStream();
    bool fast_aligned = (M % BM == 0) && (N % BN == 0) && (K % BK == 0);

    auto launch_typed = [&](auto dummy) {
        using OutT = decltype(dummy);
        if (fast_aligned) {
            if (has_bias) {
                int8_gemm_nt_imma_fast_kernel<OutT, 1, 1><<<grid, block, 0, stream>>>(
                    a_c.data_ptr<int8_t>(), b_c.data_ptr<int8_t>(),
                    reinterpret_cast<OutT*>(out.data_ptr()),
                    xs_c.data_ptr<float>(), ws_c.data_ptr<float>(), bias_ptr, M, N, K);
            } else {
                int8_gemm_nt_imma_fast_kernel<OutT, 1, 0><<<grid, block, 0, stream>>>(
                    a_c.data_ptr<int8_t>(), b_c.data_ptr<int8_t>(),
                    reinterpret_cast<OutT*>(out.data_ptr()),
                    xs_c.data_ptr<float>(), ws_c.data_ptr<float>(), bias_ptr, M, N, K);
            }
        } else {
            int8_gemm_nt_imma_kernel<OutT, 1><<<grid, block, 0, stream>>>(
                a_c.data_ptr<int8_t>(), b_c.data_ptr<int8_t>(),
                reinterpret_cast<OutT*>(out.data_ptr()),
                xs_c.data_ptr<float>(), ws_c.data_ptr<float>(), bias_ptr, has_bias, M, N, K);
        }
    };

    if (out_dtype == at::kBFloat16) launch_typed(__mt_bfloat16{});
    else if (out_dtype == at::kHalf) launch_typed(__half{});
    else if (out_dtype == at::kFloat) launch_typed(float{});
    else TORCH_CHECK(false, "Unsupported out_dtype for int8_linear_nt_mp22");
    return out;
}
