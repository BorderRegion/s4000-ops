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

// MTT S4000 (mp_22) uses warp_size = 128.
// 4 warps = 512 threads arranged as (WARPS_M=2, WARPS_N=2).
// Each warp computes (WARP_TILES_M x WARP_TILES_N) tiles of 32x32x32 INT8 IMMA.
// Block tile: BM=128, BN=128, BK=64.
// Shared memory:
//   As[BM][BK + 16] = 128 * 80 = 10,240 B  (16B padding keeps 16B alignment & cuts bank conflicts)
//   Bs[BN][BK + 16] = 128 * 80 = 10,240 B
//   Double-buffered total = 40,960 B (fits cleanly in mp_22 shared memory).
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 64;
constexpr int PAD = 0;              // Double-buffered smem = 2*(128*64+128*64) = 32 KB -> 2 CTAs/MP on mp_22 (72 KB smemPerMP)!
constexpr int S_STRIDE = BK + PAD;  // 64 (multiple of 16)
constexpr int WM = 32;
constexpr int WN = 32;
constexpr int WK = 32;
constexpr int WARPS_M = 2;
constexpr int WARPS_N = 2;
constexpr int WARP_TILES_M = BM / (WARPS_M * WM);  // 2
constexpr int WARP_TILES_N = BN / (WARPS_N * WN);  // 2
constexpr int THREADS = WARPS_M * WARPS_N * 128;   // 512
constexpr int GROUP_M = 8;

__device__ __forceinline__ void load_tile_a(
    int8_t* __restrict__ smem_a,
    const int8_t* __restrict__ A,
    int M, int K, int row0, int k0, int tid, bool full_tile) {
    // 128 * 64 = 8192 bytes -> 512 threads * 16 bytes (int4) = 8192 bytes (1 vec load/thread!)
    int r = tid >> 2;          // 0..127
    int c = (tid & 3) << 4;    // 0, 16, 32, 48
    int4* dst = reinterpret_cast<int4*>(smem_a + r * S_STRIDE + c);
    if (full_tile) {
        *dst = *reinterpret_cast<const int4*>(A + (int64_t)(row0 + r) * K + (k0 + c));
    } else {
        int gr = row0 + r;
        if (gr < M && (k0 + c + 15) < K && ((K & 15) == 0)) {
            *dst = *reinterpret_cast<const int4*>(A + (int64_t)gr * K + (k0 + c));
        } else {
            int8_t tmp[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int gc = k0 + c + i;
                tmp[i] = (gr < M && gc < K) ? A[(int64_t)gr * K + gc] : 0;
            }
            *dst = *reinterpret_cast<int4*>(tmp);
        }
    }
}

__device__ __forceinline__ void load_tile_b(
    int8_t* __restrict__ smem_b,
    const int8_t* __restrict__ B,  // [N, K] row-major (i.e. B^T is [K, N] col-major)
    int N, int K, int col0, int k0, int tid, bool full_tile) {
    int n = tid >> 2;          // 0..127
    int c = (tid & 3) << 4;    // 0, 16, 32, 48
    int4* dst = reinterpret_cast<int4*>(smem_b + n * S_STRIDE + c);
    if (full_tile) {
        *dst = *reinterpret_cast<const int4*>(B + (int64_t)(col0 + n) * K + (k0 + c));
    } else {
        int gn = col0 + n;
        if (gn < N && (k0 + c + 15) < K && ((K & 15) == 0)) {
            *dst = *reinterpret_cast<const int4*>(B + (int64_t)gn * K + (k0 + c));
        } else {
            int8_t tmp[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int gc = k0 + c + i;
                tmp[i] = (gn < N && gc < K) ? B[(int64_t)gn * K + gc] : 0;
            }
            *dst = *reinterpret_cast<int4*>(tmp);
        }
    }
}

template <typename OutT, int EPILOGUE_MODE>
__global__ void __launch_bounds__(THREADS, 2) int8_gemm_nt_imma_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    OutT* __restrict__ C,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    int has_bias,
    int M, int N, int K) {
    // EPILOGUE_MODE: 0 = raw int32 store, 1 = dequant fp32/fp16/bf16 (+ optional bias)
    __shared__ __align__(16) int8_t smem_a[2][BM * S_STRIDE];
    __shared__ __align__(16) int8_t smem_b[2][BN * S_STRIDE];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 7;  // warp_size = 128 on mp_22
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    // Swizzled CTA ordering (GROUP_M=8) for L2 cache reuse across A and B tiles.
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

    wmma::fragment<wmma::accumulator, WM, WN, WK, int32_t> acc[WARP_TILES_M][WARP_TILES_N];
    #pragma unroll
    for (int i = 0; i < WARP_TILES_M; ++i) {
        #pragma unroll
        for (int j = 0; j < WARP_TILES_N; ++j) {
            wmma::fill_fragment(acc[i][j], 0);
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;
    int buf = 0;
    if (num_k_tiles > 0) {
        bool full0 = full_mn && aligned_k && (BK <= K);
        load_tile_a(smem_a[0], A, M, K, block_m, 0, tid, full0);
        load_tile_b(smem_b[0], B, N, K, block_n, 0, tid, full0);
    }
    __syncthreads();

    // Fast unmasked inner loop for full tiles; general path handles arbitrary tails.
    if (full_mn && aligned_k) {
        const int full_k_tiles = K / BK;
        for (int kt = 0; kt < full_k_tiles; ++kt) {
            const int next_kt = kt + 1;
            const int next_buf = buf ^ 1;
            if (next_kt < full_k_tiles) {
                int k0_next = next_kt * BK;
                load_tile_a(smem_a[next_buf], A, M, K, block_m, k0_next, tid, true);
                load_tile_b(smem_b[next_buf], B, N, K, block_n, k0_next, tid, true);
            } else if (next_kt < num_k_tiles) {
                int k0_next = next_kt * BK;
                load_tile_a(smem_a[next_buf], A, M, K, block_m, k0_next, tid, false);
                load_tile_b(smem_b[next_buf], B, N, K, block_n, k0_next, tid, false);
            }
            #pragma unroll
            for (int kk = 0; kk < BK; kk += WK) {
                wmma::fragment<wmma::matrix_a, WM, WN, WK, signed char, wmma::row_major> frag_a[WARP_TILES_M];
                wmma::fragment<wmma::matrix_b, WM, WN, WK, signed char, wmma::col_major> frag_b[WARP_TILES_N];
                #pragma unroll
                for (int i = 0; i < WARP_TILES_M; ++i) {
                    int a_row = (warp_m * WARP_TILES_M + i) * WM;
                    wmma::load_matrix_sync(frag_a[i], reinterpret_cast<const signed char*>(smem_a[buf] + a_row * S_STRIDE + kk), S_STRIDE);
                }
                #pragma unroll
                for (int j = 0; j < WARP_TILES_N; ++j) {
                    int b_col = (warp_n * WARP_TILES_N + j) * WN;
                    wmma::load_matrix_sync(frag_b[j], reinterpret_cast<const signed char*>(smem_b[buf] + b_col * S_STRIDE + kk), S_STRIDE);
                }
                #pragma unroll
                for (int i = 0; i < WARP_TILES_M; ++i) {
                    #pragma unroll
                    for (int j = 0; j < WARP_TILES_N; ++j) {
                        wmma::mma_sync(acc[i][j], frag_a[i], frag_b[j], acc[i][j]);
                    }
                }
            }
            __syncthreads();
            buf = next_buf;
        }
        if (full_k_tiles < num_k_tiles) {
            #pragma unroll
            for (int kk = 0; kk < BK; kk += WK) {
                wmma::fragment<wmma::matrix_a, WM, WN, WK, signed char, wmma::row_major> frag_a[WARP_TILES_M];
                wmma::fragment<wmma::matrix_b, WM, WN, WK, signed char, wmma::col_major> frag_b[WARP_TILES_N];
                #pragma unroll
                for (int i = 0; i < WARP_TILES_M; ++i) {
                    int a_row = (warp_m * WARP_TILES_M + i) * WM;
                    wmma::load_matrix_sync(frag_a[i], reinterpret_cast<const signed char*>(smem_a[buf] + a_row * S_STRIDE + kk), S_STRIDE);
                }
                #pragma unroll
                for (int j = 0; j < WARP_TILES_N; ++j) {
                    int b_col = (warp_n * WARP_TILES_N + j) * WN;
                    wmma::load_matrix_sync(frag_b[j], reinterpret_cast<const signed char*>(smem_b[buf] + b_col * S_STRIDE + kk), S_STRIDE);
                }
                #pragma unroll
                for (int i = 0; i < WARP_TILES_M; ++i) {
                    #pragma unroll
                    for (int j = 0; j < WARP_TILES_N; ++j) {
                        wmma::mma_sync(acc[i][j], frag_a[i], frag_b[j], acc[i][j]);
                    }
                }
            }
            __syncthreads();
        }
    } else {
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int next_kt = kt + 1;
            const int next_buf = buf ^ 1;
            if (next_kt < num_k_tiles) {
                int k0_next = next_kt * BK;
                load_tile_a(smem_a[next_buf], A, M, K, block_m, k0_next, tid, false);
                load_tile_b(smem_b[next_buf], B, N, K, block_n, k0_next, tid, false);
            }
            #pragma unroll
            for (int kk = 0; kk < BK; kk += WK) {
                wmma::fragment<wmma::matrix_a, WM, WN, WK, signed char, wmma::row_major> frag_a[WARP_TILES_M];
                wmma::fragment<wmma::matrix_b, WM, WN, WK, signed char, wmma::col_major> frag_b[WARP_TILES_N];
                #pragma unroll
                for (int i = 0; i < WARP_TILES_M; ++i) {
                    int a_row = (warp_m * WARP_TILES_M + i) * WM;
                    wmma::load_matrix_sync(frag_a[i], reinterpret_cast<const signed char*>(smem_a[buf] + a_row * S_STRIDE + kk), S_STRIDE);
                }
                #pragma unroll
                for (int j = 0; j < WARP_TILES_N; ++j) {
                    int b_col = (warp_n * WARP_TILES_N + j) * WN;
                    wmma::load_matrix_sync(frag_b[j], reinterpret_cast<const signed char*>(smem_b[buf] + b_col * S_STRIDE + kk), S_STRIDE);
                }
                #pragma unroll
                for (int i = 0; i < WARP_TILES_M; ++i) {
                    #pragma unroll
                    for (int j = 0; j < WARP_TILES_N; ++j) {
                        wmma::mma_sync(acc[i][j], frag_a[i], frag_b[j], acc[i][j]);
                    }
                }
            }
            __syncthreads();
            buf = next_buf;
        }
    }

    // Reuse smem_a/smem_b as int32 staging buffer (40 KB total >= 4 warps * 32 * 32 * 4B = 16 KB!)
    int32_t* smem_c = reinterpret_cast<int32_t*>(smem_a[0]);
    if constexpr (EPILOGUE_MODE == 0) {
        if (full_mn && ((N & 3) == 0)) {
            #pragma unroll
            for (int i = 0; i < WARP_TILES_M; ++i) {
                #pragma unroll
                for (int j = 0; j < WARP_TILES_N; ++j) {
                    int gr = block_m + (warp_m * WARP_TILES_M + i) * WM;
                    int gc = block_n + (warp_n * WARP_TILES_N + j) * WN;
                    wmma::store_matrix_sync(reinterpret_cast<int32_t*>(C) + (int64_t)gr * N + gc, acc[i][j], N, wmma::mem_row_major);
                }
            }
            return;
        }
    }

    // Safe epilogue via per-warp 32x32 int32 staging tile (handles arbitrary M, N tails + fused dequant!)
    int32_t* warp_smem = smem_c + warp_id * (WM * WN);
    const int lane = tid & 127;
    #pragma unroll
    for (int i = 0; i < WARP_TILES_M; ++i) {
        #pragma unroll
        for (int j = 0; j < WARP_TILES_N; ++j) {
            wmma::store_matrix_sync(warp_smem, acc[i][j], WN, wmma::mem_row_major);
            const int base_r = block_m + (warp_m * WARP_TILES_M + i) * WM;
            const int base_c = block_n + (warp_n * WARP_TILES_N + j) * WN;
            // 1024 elements / 128 lanes = 8 elements per lane
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int idx = lane + e * 128;
                int lr = idx >> 5;   // 0..31
                int lc = idx & 31;   // 0..31
                int gr = base_r + lr;
                int gc = base_c + lc;
                if (gr < M && gc < N) {
                    int32_t val = warp_smem[idx];
                    if constexpr (EPILOGUE_MODE == 0) {
                        C[(int64_t)gr * N + gc] = static_cast<OutT>(val);
                    } else {
                        float f = static_cast<float>(val) * x_scale[gr] * w_scale[gc];
                        if (has_bias) f += bias[gc];
                        if constexpr (std::is_same<OutT, __mt_bfloat16>::value) {
                            C[(int64_t)gr * N + gc] = __float2bfloat16(f);
                        } else if constexpr (std::is_same<OutT, __half>::value) {
                            C[(int64_t)gr * N + gc] = __float2half(f);
                        } else {
                            C[(int64_t)gr * N + gc] = f;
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
    int8_gemm_nt_imma_kernel<int32_t, 0><<<grid, block, 0, stream>>>(
        a_c.data_ptr<int8_t>(),
        b_c.data_ptr<int8_t>(),
        out.data_ptr<int32_t>(),
        nullptr, nullptr, nullptr, 0, M, N, K);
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
    const float* bias_ptr = has_bias ? bias_c.data_ptr<float>() : nullptr;

    int M = static_cast<int>(a_c.size(0));
    int K = static_cast<int>(a_c.size(1));
    int N = static_cast<int>(b_c.size(0));

    auto out = at::empty({M, N}, a_c.options().dtype(out_dtype));
    if (M == 0 || N == 0) return out;

    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dim3 block(THREADS);
    auto stream = at::musa::getCurrentMUSAStream();

    if (out_dtype == at::kBFloat16) {
        int8_gemm_nt_imma_kernel<__mt_bfloat16, 1><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), b_c.data_ptr<int8_t>(),
            reinterpret_cast<__mt_bfloat16*>(out.data_ptr()),
            xs_c.data_ptr<float>(), ws_c.data_ptr<float>(), bias_ptr, has_bias, M, N, K);
    } else if (out_dtype == at::kHalf) {
        int8_gemm_nt_imma_kernel<__half, 1><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), b_c.data_ptr<int8_t>(),
            reinterpret_cast<__half*>(out.data_ptr()),
            xs_c.data_ptr<float>(), ws_c.data_ptr<float>(), bias_ptr, has_bias, M, N, K);
    } else if (out_dtype == at::kFloat) {
        int8_gemm_nt_imma_kernel<float, 1><<<grid, block, 0, stream>>>(
            a_c.data_ptr<int8_t>(), b_c.data_ptr<int8_t>(),
            out.data_ptr<float>(),
            xs_c.data_ptr<float>(), ws_c.data_ptr<float>(), bias_ptr, has_bias, M, N, K);
    } else {
        TORCH_CHECK(false, "Unsupported out_dtype for int8_linear_nt_mp22");
    }
    return out;
}
