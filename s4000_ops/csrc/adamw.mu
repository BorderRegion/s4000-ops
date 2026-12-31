#include "common.cuh"
#include <algorithm>
#include <cmath>
#include <vector>

using namespace s4000_csrc;

namespace {

constexpr int MT_MAX = 16;

struct AdamWMultiTensorMeta {
    void* p[MT_MAX];
    const void* g[MT_MAX];
    void* m[MT_MAX];
    void* v[MT_MAX];
    int64_t n[MT_MAX];
    int num_tensors;
};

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

template <typename T, int MAXIMIZE>
__global__ void __launch_bounds__(256) adamw_multi_tensor_kernel(
    AdamWMultiTensorMeta meta,
    float lr, float beta1, float beta2, float eps, float wd_factor,
    float inv_bc1, float inv_bc2_sqrt) {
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

}  // namespace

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
