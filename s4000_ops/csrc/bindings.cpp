#include <torch/extension.h>
#include <vector>

at::Tensor int8_gemm_nt_mp22(at::Tensor a, at::Tensor b_nk);
at::Tensor int8_linear_nt_mp22(
    at::Tensor a,
    at::Tensor b_nk,
    at::Tensor x_scale,
    at::Tensor w_scale,
    at::Tensor bias,
    at::ScalarType out_dtype);

at::Tensor w8a16_int8_gemv_mp22(
    at::Tensor x, at::Tensor w_q, at::Tensor w_scale, at::Tensor bias, int64_t group_size);
at::Tensor w8a16_fp8_gemv_mp22(
    at::Tensor x, at::Tensor w_u8, at::Tensor w_scale, at::Tensor bias, int64_t group_size, bool is_e5m2);
at::Tensor w4a16_int4_gemv_mp22(
    at::Tensor x, at::Tensor w_packed, at::Tensor scales, at::Tensor zeros, at::Tensor bias, int64_t group_size);
at::Tensor flash_decode_gqa_mp22(
    at::Tensor q, at::Tensor k, at::Tensor v, double scale, int64_t window_size);
void adamw_step_mp22(
    at::Tensor p, at::Tensor g, at::Tensor m, at::Tensor v,
    double lr, double beta1, double beta2, double eps, double wd,
    double inv_bc1, double inv_bc2_sqrt);
void adamw_multi_tensor_mp22(
    std::vector<at::Tensor> ps,
    std::vector<at::Tensor> gs,
    std::vector<at::Tensor> ms,
    std::vector<at::Tensor> vs,
    double lr, double beta1, double beta2, double eps, double wd,
    double inv_bc1, double inv_bc2_sqrt, bool maximize);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8_gemm_nt", &int8_gemm_nt_mp22, "Native mp_22 IMMA INT8 GEMM (A[M,K] @ B[N,K]^T -> int32[M,N])");
    m.def("int8_linear_nt", &int8_linear_nt_mp22, "Native mp_22 IMMA INT8 W8A8 Linear with fused dequant epilogue");
    m.def("w8a16_int8_gemv", &w8a16_int8_gemv_mp22, "Vectorized mp_22 W8A16 INT8 GEMV");
    m.def("w8a16_fp8_gemv", &w8a16_fp8_gemv_mp22, "Vectorized mp_22 W8A16 FP8 GEMV");
    m.def("w4a16_int4_gemv", &w4a16_int4_gemv_mp22, "Vectorized mp_22 W4A16 INT4 GEMV");
    m.def("flash_decode_gqa", &flash_decode_gqa_mp22, "Vectorized mp_22 GQA-shared Split-K FlashDecoding");
    m.def("adamw_step", &adamw_step_mp22, "Vectorized mp_22 fused AdamW update");
    m.def("adamw_multi_tensor", &adamw_multi_tensor_mp22, "Single-launch multi-tensor mp_22 AdamW update");
}
