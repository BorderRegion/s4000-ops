#pragma once

#include <ATen/ATen.h>
#include <ATen/musa/MUSAContext.h>
#include <c10/musa/MUSAGuard.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <cstdint>

namespace s4000_csrc {

// Warp size on MTT S4000 (mp_22) is 128, composed of four 32-lane shuffle sub-warps.
constexpr int WARP_SZ = 128;

__device__ __forceinline__ float subwarp_reduce_sum_32(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset, 32);
    }
    return val;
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

static inline int pow2_shift(int v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int s = 0;
    while ((1 << s) < v) ++s;
    return s;
}

}  // namespace s4000_csrc
