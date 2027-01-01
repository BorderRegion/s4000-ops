#include "common.cuh"
#include <cmath>
#include <cstdint>

using namespace s4000_csrc;

namespace {

// ===========================================================================
// 1. Native IEEE FP64 Elementwise Math (fills all missing muDNN DOUBLE ops!)
// ===========================================================================
// Op codes:
//  0: exp      1: log       2: log2      3: log10     4: sqrt
//  5: rsqrt    6: tan       7: acos      8: atan      9: tanh
// 10: erf     11: sigmoid  12: floor    13: round    14: relu
// 15: silu    16: gelu_ex  17: gelu_th  18: selu     19: celu
__global__ void fp64_unary_kernel(
    const double* __restrict__ X,
    double* __restrict__ Y,
    int64_t n,
    int op,
    double alpha) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = X[i];
    double y = x;
    switch (op) {
        case 0: y = exp(x); break;
        case 1: y = log(x); break;
        case 2: y = log2(x); break;
        case 3: y = log10(x); break;
        case 4: y = sqrt(x); break;
        case 5: y = rsqrt(x); break;
        case 6: y = tan(x); break;
        case 7: y = acos(x); break;
        case 8: y = atan(x); break;
        case 9: y = tanh(x); break;
        case 10: y = erf(x); break;
        case 11: y = 1.0 / (1.0 + exp(-x)); break;
        case 12: y = floor(x); break;
        case 13: y = rint(x); break;  // IEEE round-to-nearest-even (matches PyTorch torch.round)
        case 14: y = (x > 0.0) ? x : 0.0; break;
        case 15: y = x / (1.0 + exp(-x)); break;
        case 16: y = 0.5 * x * (1.0 + erf(x * 0.70710678118654752440)); break;
        case 17: {
            constexpr double kS = 0.79788456080286535588;  // sqrt(2/pi)
            y = 0.5 * x * (1.0 + tanh(kS * (x + 0.044715 * x * x * x)));
            break;
        }
        case 18: {
            constexpr double kAlpha = 1.6732632423543772848170429916717;
            constexpr double kScale = 1.0507009873554804934193349852946;
            y = (x > 0.0) ? (kScale * x) : (kScale * kAlpha * expm1(x));
            break;
        }
        case 19: {
            y = (x > 0.0) ? x : (alpha * expm1(x / alpha));
            break;
        }
        default: break;
    }
    Y[i] = y;
}

// Op codes for fused FP64 backward (avoids unsupported muDNN FP64 where/clamp):
//  0: relu_bwd   1: selu_bwd   2: celu_bwd
__global__ void fp64_act_bwd_kernel(
    const double* __restrict__ DY,
    const double* __restrict__ X,
    double* __restrict__ DX,
    int64_t n,
    int op,
    double alpha) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double dy = DY[i];
    double x = X[i];
    double g = 0.0;
    if (op == 0) {
        g = (x > 0.0) ? 1.0 : 0.0;
    } else if (op == 1) {
        constexpr double kAlpha = 1.6732632423543772848170429916717;
        constexpr double kScale = 1.0507009873554804934193349852946;
        g = (x > 0.0) ? kScale : (kScale * kAlpha * exp(x));
    } else if (op == 2) {
        g = (x > 0.0) ? 1.0 : exp(x / alpha);
    }
    DX[i] = dy * g;
}

__global__ void fp64_clamp_kernel(
    const double* __restrict__ X,
    double* __restrict__ Y,
    int64_t n,
    double lo,
    double hi,
    int has_lo,
    int has_hi) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = X[i];
    if (!isnan(x)) {
        if (has_lo && x < lo) x = lo;
        if (has_hi && x > hi) x = hi;
    }
    Y[i] = x;
}

__global__ void fp64_where_kernel(
    const bool* __restrict__ COND,
    const double* __restrict__ A,
    const double* __restrict__ B,
    double* __restrict__ Y,
    int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Y[i] = COND[i] ? A[i] : B[i];
}

template <int IS_MIN>
__global__ void fp64_binary_minmax_kernel(
    const double* __restrict__ A,
    const double* __restrict__ B,
    double* __restrict__ Y,
    int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = A[i];
    double b = B[i];
    if (isnan(a) || isnan(b)) {
        Y[i] = NAN;
    } else if constexpr (IS_MIN) {
        Y[i] = (a < b) ? a : b;
    } else {
        Y[i] = (a > b) ? a : b;
    }
}

__global__ void fp64_bmm_tiled_kernel(
    const double* __restrict__ A,
    const double* __restrict__ B,
    double* __restrict__ C,
    int64_t batch,
    int M, int N, int K) {
    constexpr int TILE = 16;
    __shared__ double sa[TILE][TILE];
    __shared__ double sb[TILE][TILE];

    int b = blockIdx.z;
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    const double* Ab = A + (int64_t)b * M * K;
    const double* Bb = B + (int64_t)b * K * N;
    double* Cb = C + (int64_t)b * M * N;

    double acc = 0.0;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        int ak = k0 + threadIdx.x;
        int bk = k0 + threadIdx.y;
        sa[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? Ab[(int64_t)row * K + ak] : 0.0;
        sb[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? Bb[(int64_t)bk * N + col] : 0.0;
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            acc = fma(sa[threadIdx.y][t], sb[t][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        Cb[(int64_t)row * N + col] = acc;
    }
}

template <int IS_MIN>
__device__ __forceinline__ bool fp64_better(double va, int64_t ia, double vb, int64_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    bool na = isnan(va);
    bool nb = isnan(vb);
    if (na && nb) return ia < ib;
    if (na) return true;
    if (nb) return false;
    if constexpr (IS_MIN) {
        if (va < vb) return true;
        if (va > vb) return false;
        return ia < ib;
    } else {
        if (va > vb) return true;
        if (va < vb) return false;
        return ia < ib;
    }
}

template <int IS_MIN>
__global__ void fp64_minmax_lastdim_kernel(
    const double* __restrict__ X,
    double* __restrict__ VALS,
    int64_t* __restrict__ IDXS,
    int64_t R,
    int64_t N) {
    constexpr int BLOCK = 256;
    __shared__ double s_val[BLOCK];
    __shared__ int64_t s_idx[BLOCK];

    int64_t r = (int64_t)blockIdx.x;
    if (r >= R) return;
    const double* xr = X + r * N;
    int tid = threadIdx.x;

    double best_v = 0.0;
    int64_t best_i = -1;
    for (int64_t j = tid; j < N; j += BLOCK) {
        double v = xr[j];
        if (fp64_better<IS_MIN>(v, j, best_v, best_i)) {
            best_v = v;
            best_i = j;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int stride = BLOCK >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (fp64_better<IS_MIN>(s_val[tid + stride], s_idx[tid + stride], s_val[tid], s_idx[tid])) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        VALS[r] = s_val[0];
        IDXS[r] = s_idx[0];
    }
}

__global__ void fp64_logsumexp_lastdim_kernel(
    const double* __restrict__ X,
    double* __restrict__ OUT,
    int64_t R,
    int64_t N) {
    constexpr int BLOCK = 256;
    __shared__ double s_buf[BLOCK];

    int64_t r = (int64_t)blockIdx.x;
    if (r >= R) return;
    const double* xr = X + r * N;
    int tid = threadIdx.x;

    double m = -INFINITY;
    for (int64_t j = tid; j < N; j += BLOCK) {
        double v = xr[j];
        if (isnan(v) || v > m) m = v;
    }
    s_buf[tid] = m;
    __syncthreads();
    for (int stride = BLOCK >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double o = s_buf[tid + stride];
            if (isnan(o) || (!isnan(s_buf[tid]) && o > s_buf[tid])) s_buf[tid] = o;
        }
        __syncthreads();
    }
    double row_max = s_buf[0];
    __syncthreads();

    if (isnan(row_max) || isinf(row_max)) {
        if (tid == 0) OUT[r] = row_max;
        return;
    }

    double sum = 0.0;
    for (int64_t j = tid; j < N; j += BLOCK) {
        sum += exp(xr[j] - row_max);
    }
    s_buf[tid] = sum;
    __syncthreads();
    for (int stride = BLOCK >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_buf[tid] += s_buf[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        OUT[r] = row_max + log(s_buf[0]);
    }
}

// ===========================================================================
// 2. Native IEEE FP64 Inclusive Scan (cumsum / cumprod along last dim of [R, N])
// ===========================================================================
template <int IS_PROD>
__global__ void fp64_cum_lastdim_kernel(
    const double* __restrict__ X,
    double* __restrict__ Y,
    int64_t R,
    int64_t N) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const double* xr = X + r * N;
    double* yr = Y + r * N;
    double acc = IS_PROD ? 1.0 : 0.0;
    for (int64_t j = 0; j < N; ++j) {
        if constexpr (IS_PROD) acc *= xr[j];
        else acc += xr[j];
        yr[j] = acc;
    }
}

// ===========================================================================
// 3. Native IEEE FP64 Softmax / LogSoftmax along last dim of [R, N]
// ===========================================================================
template <int IS_LOG>
__global__ void fp64_softmax_lastdim_kernel(
    const double* __restrict__ X,
    double* __restrict__ Y,
    int64_t R,
    int64_t N) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const double* xr = X + r * N;
    double* yr = Y + r * N;
    double m = -INFINITY;
    for (int64_t j = 0; j < N; ++j) {
        if (xr[j] > m) m = xr[j];
    }
    double sum = 0.0;
    for (int64_t j = 0; j < N; ++j) {
        sum += exp(xr[j] - m);
    }
    if constexpr (IS_LOG) {
        double lse = m + log(sum);
        for (int64_t j = 0; j < N; ++j) yr[j] = xr[j] - lse;
    } else {
        double inv = 1.0 / sum;
        for (int64_t j = 0; j < N; ++j) yr[j] = exp(xr[j] - m) * inv;
    }
}

// ===========================================================================
// 4. Native IEEE FP64 LayerNorm along last dim of [R, N]
// ===========================================================================
__global__ void fp64_layernorm_lastdim_kernel(
    const double* __restrict__ X,
    const double* __restrict__ W,
    const double* __restrict__ B,
    double* __restrict__ Y,
    int64_t R,
    int64_t N,
    double eps,
    int has_w,
    int has_b) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const double* xr = X + r * N;
    double* yr = Y + r * N;
    double mean = 0.0;
    for (int64_t j = 0; j < N; ++j) mean += xr[j];
    mean /= (double)N;
    double var = 0.0;
    for (int64_t j = 0; j < N; ++j) {
        double d = xr[j] - mean;
        var += d * d;
    }
    var /= (double)N;
    double rstd = rsqrt(var + eps);
    for (int64_t j = 0; j < N; ++j) {
        double v = (xr[j] - mean) * rstd;
        if (has_w) v *= W[j];
        if (has_b) v += B[j];
        yr[j] = v;
    }
}

// ===========================================================================
// 5. Exact Tiled Integer Batched GEMM (uint8, int8, int16, int32, int64)
//    Exact integer arithmetic with zero float rounding!
// ===========================================================================
template <typename T, typename AccT>
__global__ void int_bmm_tiled_kernel(
    const T* __restrict__ A,
    const T* __restrict__ B,
    T* __restrict__ C,
    int64_t batch,
    int M, int N, int K) {
    constexpr int TILE = 16;
    __shared__ AccT sa[TILE][TILE];
    __shared__ AccT sb[TILE][TILE];

    int b = blockIdx.z;
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    const T* Ab = A + (int64_t)b * M * K;
    const T* Bb = B + (int64_t)b * K * N;
    T* Cb = C + (int64_t)b * M * N;

    AccT acc = 0;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        int ak = k0 + threadIdx.x;
        int bk = k0 + threadIdx.y;
        sa[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? static_cast<AccT>(Ab[(int64_t)row * K + ak]) : 0;
        sb[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? static_cast<AccT>(Bb[(int64_t)bk * N + col]) : 0;
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            acc += sa[threadIdx.y][t] * sb[t][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        Cb[(int64_t)row * N + col] = static_cast<T>(acc);
    }
}

// ===========================================================================
// 6. GPU Stable Sort Key Packers (canonicalizes -0.0 -> +0.0, embeds index!)
// ===========================================================================
__device__ __forceinline__ uint32_t float32_to_order_u32(float v, bool descending) {
    if (isnan(v)) {
        // PyTorch CPU places NaN last in ascending and first in descending
        return descending ? 0x00000000u : 0xFFFFFFFFu;
    }
    if (v == 0.0f) v = 0.0f;  // canonicalize -0.0 -> +0.0 so -0.0 == +0.0!
    uint32_t bits = __float_as_uint(v);
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    uint32_t u = bits ^ mask;
    return descending ? (~u) : u;
}

__device__ __forceinline__ uint64_t float64_to_order_u64(double v, bool descending) {
    if (isnan(v)) {
        return descending ? 0x0000000000000000ULL : 0xFFFFFFFFFFFFFFFFULL;
    }
    if (v == 0.0) v = 0.0;  // canonicalize -0.0 -> +0.0!
    uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
    uint64_t mask = (bits & 0x8000000000000000ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    uint64_t u = bits ^ mask;
    return descending ? (~u) : u;
}

template <typename T>
__global__ void pack_sort_key32_kernel(
    const T* __restrict__ X,
    int64_t* __restrict__ KEYS,
    int64_t R,
    int64_t N,
    int descending) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = R * N;
    if (idx >= total) return;
    uint32_t col = static_cast<uint32_t>(idx % N);
    uint32_t u32 = 0;
    if constexpr (std::is_same<T, float>::value) {
        u32 = float32_to_order_u32(X[idx], descending != 0);
    } else if constexpr (std::is_same<T, __half>::value) {
        u32 = float32_to_order_u32(__half2float(X[idx]), descending != 0);
    } else if constexpr (std::is_same<T, __mt_bfloat16>::value) {
        u32 = float32_to_order_u32(__bfloat162float(X[idx]), descending != 0);
    } else if constexpr (std::is_same<T, int32_t>::value) {
        uint32_t u = static_cast<uint32_t>(X[idx]) ^ 0x80000000u;
        u32 = descending ? (~u) : u;
    } else if constexpr (std::is_same<T, int16_t>::value) {
        uint32_t u = static_cast<uint32_t>(static_cast<int32_t>(X[idx]) + 32768);
        u32 = descending ? (~u) : u;
    } else if constexpr (std::is_same<T, int8_t>::value) {
        uint32_t u = static_cast<uint32_t>(static_cast<int32_t>(X[idx]) + 128);
        u32 = descending ? (~u) : u;
    } else if constexpr (std::is_same<T, uint8_t>::value) {
        uint32_t u = static_cast<uint32_t>(X[idx]);
        u32 = descending ? (~u) : u;
    }
    // Embed original column index in lower 32 bits -> every key is strictly unique -> 100% stable!
    uint64_t packed = (static_cast<uint64_t>(u32) << 32) | static_cast<uint64_t>(col);
    KEYS[idx] = static_cast<int64_t>(packed ^ 0x8000000000000000ULL);
}

// Extract (hi32, lo32) order-preserving keys for 64-bit types (float64, int64) for 2-pass LSD stable sort.
template <typename T>
__global__ void split_sort_key64_kernel(
    const T* __restrict__ X,
    int64_t* __restrict__ LO_PACKED,
    int32_t* __restrict__ HI_U32,
    int64_t R,
    int64_t N,
    int descending) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = R * N;
    if (idx >= total) return;
    uint32_t col = static_cast<uint32_t>(idx % N);
    uint64_t u64 = 0;
    if constexpr (std::is_same<T, double>::value) {
        u64 = float64_to_order_u64(X[idx], descending != 0);
    } else {
        uint64_t u = static_cast<uint64_t>(X[idx]) ^ 0x8000000000000000ULL;
        u64 = descending ? (~u) : u;
    }
    uint32_t lo = static_cast<uint32_t>(u64 & 0xFFFFFFFFULL);
    uint32_t hi = static_cast<uint32_t>(u64 >> 32);
    uint64_t packed_lo = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(col);
    LO_PACKED[idx] = static_cast<int64_t>(packed_lo ^ 0x8000000000000000ULL);
    HI_U32[idx] = static_cast<int32_t>(hi);
}

__global__ void pack_hi_key64_kernel(
    const int32_t* __restrict__ HI_U32,
    int64_t* __restrict__ HI_PACKED,
    int64_t R,
    int64_t N) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = R * N;
    if (idx >= total) return;
    uint32_t pos = static_cast<uint32_t>(idx % N);
    uint32_t hi = static_cast<uint32_t>(HI_U32[idx]);
    uint64_t packed = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(pos);
    HI_PACKED[idx] = static_cast<int64_t>(packed ^ 0x8000000000000000ULL);
}

}  // namespace

at::Tensor fp64_unary_mp22(at::Tensor x, int64_t op, double alpha) {
    c10::musa::MUSAGuard guard(x.device());
    auto xc = x.contiguous();
    auto out = at::empty_like(xc);
    int64_t n = xc.numel();
    if (n == 0) return out;
    int64_t blocks = (n + 255) / 256;
    auto stream = at::musa::getCurrentMUSAStream();
    fp64_unary_kernel<<<blocks, 256, 0, stream>>>(
        xc.data_ptr<double>(), out.data_ptr<double>(), n, (int)op, alpha);
    return out;
}

at::Tensor fp64_act_bwd_mp22(at::Tensor dy, at::Tensor x, int64_t op, double alpha) {
    c10::musa::MUSAGuard guard(x.device());
    auto dyc = dy.contiguous();
    auto xc = x.contiguous();
    auto dx = at::empty_like(xc);
    int64_t n = xc.numel();
    if (n == 0) return dx;
    int64_t blocks = (n + 255) / 256;
    auto stream = at::musa::getCurrentMUSAStream();
    fp64_act_bwd_kernel<<<blocks, 256, 0, stream>>>(
        dyc.data_ptr<double>(), xc.data_ptr<double>(), dx.data_ptr<double>(), n, (int)op, alpha);
    return dx;
}

at::Tensor fp64_clamp_mp22(at::Tensor x, double lo, double hi, bool has_lo, bool has_hi) {
    c10::musa::MUSAGuard guard(x.device());
    auto xc = x.contiguous();
    auto out = at::empty_like(xc);
    int64_t n = xc.numel();
    if (n == 0) return out;
    int64_t blocks = (n + 255) / 256;
    auto stream = at::musa::getCurrentMUSAStream();
    fp64_clamp_kernel<<<blocks, 256, 0, stream>>>(
        xc.data_ptr<double>(), out.data_ptr<double>(), n, lo, hi, has_lo ? 1 : 0, has_hi ? 1 : 0);
    return out;
}

at::Tensor fp64_where_mp22(at::Tensor cond, at::Tensor a, at::Tensor b) {
    c10::musa::MUSAGuard guard(a.device());
    auto cc = cond.contiguous();
    auto ac = a.contiguous();
    auto bc = b.contiguous();
    auto out = at::empty_like(ac);
    int64_t n = ac.numel();
    if (n == 0) return out;
    int64_t blocks = (n + 255) / 256;
    auto stream = at::musa::getCurrentMUSAStream();
    fp64_where_kernel<<<blocks, 256, 0, stream>>>(
        cc.data_ptr<bool>(), ac.data_ptr<double>(), bc.data_ptr<double>(), out.data_ptr<double>(), n);
    return out;
}

at::Tensor fp64_binary_minmax_mp22(at::Tensor a, at::Tensor b, bool is_min) {
    c10::musa::MUSAGuard guard(a.device());
    auto ac = a.contiguous();
    auto bc = b.contiguous();
    auto out = at::empty_like(ac);
    int64_t n = ac.numel();
    if (n == 0) return out;
    int64_t blocks = (n + 255) / 256;
    auto stream = at::musa::getCurrentMUSAStream();
    if (is_min) {
        fp64_binary_minmax_kernel<1><<<blocks, 256, 0, stream>>>(
            ac.data_ptr<double>(), bc.data_ptr<double>(), out.data_ptr<double>(), n);
    } else {
        fp64_binary_minmax_kernel<0><<<blocks, 256, 0, stream>>>(
            ac.data_ptr<double>(), bc.data_ptr<double>(), out.data_ptr<double>(), n);
    }
    return out;
}

at::Tensor fp64_bmm_mp22(at::Tensor a, at::Tensor b) {
    TORCH_CHECK(a.is_musa() && b.is_musa(), "inputs must be MUSA tensors");
    TORCH_CHECK(a.dim() == 3 && b.dim() == 3 && a.size(0) == b.size(0) && a.size(2) == b.size(1), "fp64_bmm shape mismatch");
    TORCH_CHECK(a.scalar_type() == at::kDouble && b.scalar_type() == at::kDouble, "fp64_bmm requires float64");
    c10::musa::MUSAGuard guard(a.device());
    auto ac = a.contiguous();
    auto bc = b.contiguous();
    int64_t batch = ac.size(0);
    int M = (int)ac.size(1), K = (int)ac.size(2), N = (int)bc.size(2);
    auto out = at::empty({batch, M, N}, ac.options());
    if (batch == 0 || M == 0 || N == 0) return out;
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16, (unsigned)batch);
    auto stream = at::musa::getCurrentMUSAStream();
    fp64_bmm_tiled_kernel<<<grid, block, 0, stream>>>(
        ac.data_ptr<double>(), bc.data_ptr<double>(), out.data_ptr<double>(), batch, M, N, K);
    return out;
}

std::vector<at::Tensor> fp64_minmax_lastdim_mp22(at::Tensor x_2d, bool is_min) {
    c10::musa::MUSAGuard guard(x_2d.device());
    auto xc = x_2d.contiguous();
    int64_t R = xc.size(0), N = xc.size(1);
    auto vals = at::empty({R}, xc.options());
    auto idxs = at::empty({R}, xc.options().dtype(at::kLong));
    if (R == 0 || N == 0) return {vals, idxs};
    auto stream = at::musa::getCurrentMUSAStream();
    if (is_min) {
        fp64_minmax_lastdim_kernel<1><<<R, 256, 0, stream>>>(
            xc.data_ptr<double>(), vals.data_ptr<double>(), idxs.data_ptr<int64_t>(), R, N);
    } else {
        fp64_minmax_lastdim_kernel<0><<<R, 256, 0, stream>>>(
            xc.data_ptr<double>(), vals.data_ptr<double>(), idxs.data_ptr<int64_t>(), R, N);
    }
    return {vals, idxs};
}

at::Tensor fp64_logsumexp_lastdim_mp22(at::Tensor x_2d) {
    c10::musa::MUSAGuard guard(x_2d.device());
    auto xc = x_2d.contiguous();
    int64_t R = xc.size(0), N = xc.size(1);
    auto out = at::empty({R}, xc.options());
    if (R == 0) return out;
    if (N == 0) {
        out.fill_(-INFINITY);
        return out;
    }
    auto stream = at::musa::getCurrentMUSAStream();
    fp64_logsumexp_lastdim_kernel<<<R, 256, 0, stream>>>(
        xc.data_ptr<double>(), out.data_ptr<double>(), R, N);
    return out;
}

at::Tensor fp64_cum_lastdim_mp22(at::Tensor x_2d, bool is_prod) {
    c10::musa::MUSAGuard guard(x_2d.device());
    auto xc = x_2d.contiguous();
    auto out = at::empty_like(xc);
    int64_t R = xc.size(0), N = xc.size(1);
    if (R == 0 || N == 0) return out;
    int64_t blocks = (R + 255) / 256;
    auto stream = at::musa::getCurrentMUSAStream();
    if (is_prod) {
        fp64_cum_lastdim_kernel<1><<<blocks, 256, 0, stream>>>(xc.data_ptr<double>(), out.data_ptr<double>(), R, N);
    } else {
        fp64_cum_lastdim_kernel<0><<<blocks, 256, 0, stream>>>(xc.data_ptr<double>(), out.data_ptr<double>(), R, N);
    }
    return out;
}

at::Tensor fp64_softmax_lastdim_mp22(at::Tensor x_2d, bool is_log) {
    c10::musa::MUSAGuard guard(x_2d.device());
    auto xc = x_2d.contiguous();
    auto out = at::empty_like(xc);
    int64_t R = xc.size(0), N = xc.size(1);
    if (R == 0 || N == 0) return out;
    int64_t blocks = (R + 255) / 256;
    auto stream = at::musa::getCurrentMUSAStream();
    if (is_log) {
        fp64_softmax_lastdim_kernel<1><<<blocks, 256, 0, stream>>>(xc.data_ptr<double>(), out.data_ptr<double>(), R, N);
    } else {
        fp64_softmax_lastdim_kernel<0><<<blocks, 256, 0, stream>>>(xc.data_ptr<double>(), out.data_ptr<double>(), R, N);
    }
    return out;
}

at::Tensor fp64_layernorm_lastdim_mp22(at::Tensor x_2d, at::Tensor w, at::Tensor b, double eps) {
    c10::musa::MUSAGuard guard(x_2d.device());
    auto xc = x_2d.contiguous();
    auto out = at::empty_like(xc);
    int64_t R = xc.size(0), N = xc.size(1);
    if (R == 0 || N == 0) return out;
    int has_w = (w.defined() && w.numel() > 0) ? 1 : 0;
    int has_b = (b.defined() && b.numel() > 0) ? 1 : 0;
    auto wc = has_w ? w.contiguous() : at::Tensor();
    auto bc = has_b ? b.contiguous() : at::Tensor();
    const double* wp = has_w ? wc.data_ptr<double>() : xc.data_ptr<double>();
    const double* bp = has_b ? bc.data_ptr<double>() : xc.data_ptr<double>();
    int64_t blocks = (R + 255) / 256;
    auto stream = at::musa::getCurrentMUSAStream();
    fp64_layernorm_lastdim_kernel<<<blocks, 256, 0, stream>>>(
        xc.data_ptr<double>(), wp, bp, out.data_ptr<double>(), R, N, eps, has_w, has_b);
    return out;
}

at::Tensor int_bmm_mp22(at::Tensor a, at::Tensor b) {
    TORCH_CHECK(a.is_musa() && b.is_musa(), "inputs must be MUSA tensors");
    TORCH_CHECK(a.dim() == 3 && b.dim() == 3 && a.size(0) == b.size(0) && a.size(2) == b.size(1), "bmm shape mismatch");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "dtype mismatch");
    c10::musa::MUSAGuard guard(a.device());
    auto ac = a.contiguous();
    auto bc = b.contiguous();
    int64_t batch = ac.size(0);
    int M = (int)ac.size(1), K = (int)ac.size(2), N = (int)bc.size(2);
    auto out = at::empty({batch, M, N}, ac.options());
    if (batch == 0 || M == 0 || N == 0) return out;
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16, (unsigned)batch);
    auto stream = at::musa::getCurrentMUSAStream();
    switch (ac.scalar_type()) {
        case at::kByte:
            int_bmm_tiled_kernel<uint8_t, uint32_t><<<grid, block, 0, stream>>>(
                ac.data_ptr<uint8_t>(), bc.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), batch, M, N, K);
            break;
        case at::kChar:
            int_bmm_tiled_kernel<int8_t, uint32_t><<<grid, block, 0, stream>>>(
                ac.data_ptr<int8_t>(), bc.data_ptr<int8_t>(), out.data_ptr<int8_t>(), batch, M, N, K);
            break;
        case at::kShort:
            int_bmm_tiled_kernel<int16_t, uint32_t><<<grid, block, 0, stream>>>(
                ac.data_ptr<int16_t>(), bc.data_ptr<int16_t>(), out.data_ptr<int16_t>(), batch, M, N, K);
            break;
        case at::kInt:
            int_bmm_tiled_kernel<int32_t, uint32_t><<<grid, block, 0, stream>>>(
                ac.data_ptr<int32_t>(), bc.data_ptr<int32_t>(), out.data_ptr<int32_t>(), batch, M, N, K);
            break;
        case at::kLong:
            int_bmm_tiled_kernel<int64_t, uint64_t><<<grid, block, 0, stream>>>(
                ac.data_ptr<int64_t>(), bc.data_ptr<int64_t>(), out.data_ptr<int64_t>(), batch, M, N, K);
            break;
        default:
            TORCH_CHECK(false, "Unsupported integer dtype for int_bmm_mp22");
    }
    return out;
}

at::Tensor stable_sort_pack32_mp22(at::Tensor x_2d, bool descending) {
    c10::musa::MUSAGuard guard(x_2d.device());
    auto xc = x_2d.contiguous();
    int64_t R = xc.size(0), N = xc.size(1);
    auto keys = at::empty({R, N}, xc.options().dtype(at::kLong));
    int64_t total = R * N;
    if (total == 0) return keys;
    int64_t blocks = (total + 255) / 256;
    auto stream = at::musa::getCurrentMUSAStream();
    int desc = descending ? 1 : 0;
    switch (xc.scalar_type()) {
        case at::kFloat:
            pack_sort_key32_kernel<float><<<blocks, 256, 0, stream>>>(xc.data_ptr<float>(), keys.data_ptr<int64_t>(), R, N, desc);
            break;
        case at::kHalf:
            pack_sort_key32_kernel<__half><<<blocks, 256, 0, stream>>>(reinterpret_cast<const __half*>(xc.data_ptr()), keys.data_ptr<int64_t>(), R, N, desc);
            break;
        case at::kBFloat16:
            pack_sort_key32_kernel<__mt_bfloat16><<<blocks, 256, 0, stream>>>(reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr()), keys.data_ptr<int64_t>(), R, N, desc);
            break;
        case at::kInt:
            pack_sort_key32_kernel<int32_t><<<blocks, 256, 0, stream>>>(xc.data_ptr<int32_t>(), keys.data_ptr<int64_t>(), R, N, desc);
            break;
        case at::kShort:
            pack_sort_key32_kernel<int16_t><<<blocks, 256, 0, stream>>>(xc.data_ptr<int16_t>(), keys.data_ptr<int64_t>(), R, N, desc);
            break;
        case at::kChar:
            pack_sort_key32_kernel<int8_t><<<blocks, 256, 0, stream>>>(xc.data_ptr<int8_t>(), keys.data_ptr<int64_t>(), R, N, desc);
            break;
        case at::kByte:
            pack_sort_key32_kernel<uint8_t><<<blocks, 256, 0, stream>>>(xc.data_ptr<uint8_t>(), keys.data_ptr<int64_t>(), R, N, desc);
            break;
        default:
            TORCH_CHECK(false, "Unsupported dtype for stable_sort_pack32_mp22");
    }
    return keys;
}

std::vector<at::Tensor> stable_sort_split64_mp22(at::Tensor x_2d, bool descending) {
    c10::musa::MUSAGuard guard(x_2d.device());
    auto xc = x_2d.contiguous();
    int64_t R = xc.size(0), N = xc.size(1);
    auto lo_packed = at::empty({R, N}, xc.options().dtype(at::kLong));
    auto hi_u32 = at::empty({R, N}, xc.options().dtype(at::kInt));
    int64_t total = R * N;
    if (total == 0) return {lo_packed, hi_u32};
    int64_t blocks = (total + 255) / 256;
    auto stream = at::musa::getCurrentMUSAStream();
    int desc = descending ? 1 : 0;
    if (xc.scalar_type() == at::kDouble) {
        split_sort_key64_kernel<double><<<blocks, 256, 0, stream>>>(
            xc.data_ptr<double>(), lo_packed.data_ptr<int64_t>(), hi_u32.data_ptr<int32_t>(), R, N, desc);
    } else if (xc.scalar_type() == at::kLong) {
        split_sort_key64_kernel<int64_t><<<blocks, 256, 0, stream>>>(
            xc.data_ptr<int64_t>(), lo_packed.data_ptr<int64_t>(), hi_u32.data_ptr<int32_t>(), R, N, desc);
    } else {
        TORCH_CHECK(false, "Expected float64 or int64 for stable_sort_split64_mp22");
    }
    return {lo_packed, hi_u32};
}

at::Tensor stable_sort_pack_hi64_mp22(at::Tensor hi_u32_2d) {
    c10::musa::MUSAGuard guard(hi_u32_2d.device());
    auto hc = hi_u32_2d.contiguous();
    int64_t R = hc.size(0), N = hc.size(1);
    auto hi_packed = at::empty({R, N}, hc.options().dtype(at::kLong));
    int64_t total = R * N;
    if (total == 0) return hi_packed;
    int64_t blocks = (total + 255) / 256;
    auto stream = at::musa::getCurrentMUSAStream();
    pack_hi_key64_kernel<<<blocks, 256, 0, stream>>>(hc.data_ptr<int32_t>(), hi_packed.data_ptr<int64_t>(), R, N);
    return hi_packed;
}
