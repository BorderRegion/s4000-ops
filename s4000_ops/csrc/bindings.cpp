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

at::Tensor fp64_unary_mp22(at::Tensor x, int64_t op, double alpha);
at::Tensor fp64_act_bwd_mp22(at::Tensor dy, at::Tensor x, int64_t op, double alpha);
at::Tensor fp64_clamp_mp22(at::Tensor x, double lo, double hi, bool has_lo, bool has_hi);
at::Tensor fp64_where_mp22(at::Tensor cond, at::Tensor a, at::Tensor b);
at::Tensor fp64_binary_minmax_mp22(at::Tensor a, at::Tensor b, bool is_min);
at::Tensor fp64_bmm_mp22(at::Tensor a, at::Tensor b);
std::vector<at::Tensor> fp64_minmax_lastdim_mp22(at::Tensor x_2d, bool is_min);
at::Tensor fp64_logsumexp_lastdim_mp22(at::Tensor x_2d);
at::Tensor fp64_cum_lastdim_mp22(at::Tensor x_2d, bool is_prod);
at::Tensor fp64_softmax_lastdim_mp22(at::Tensor x_2d, bool is_log);
at::Tensor fp64_layernorm_lastdim_mp22(at::Tensor x_2d, at::Tensor w, at::Tensor b, double eps);
at::Tensor int_bmm_mp22(at::Tensor a, at::Tensor b);
at::Tensor stable_sort_pack32_mp22(at::Tensor x_2d, bool descending);
std::vector<at::Tensor> stable_sort_split64_mp22(at::Tensor x_2d, bool descending);
at::Tensor stable_sort_pack_hi64_mp22(at::Tensor hi_u32_2d);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8_gemm_nt", &int8_gemm_nt_mp22, "Native mp_22 IMMA INT8 GEMM (A[M,K] @ B[N,K]^T -> int32[M,N])");
    m.def("int8_linear_nt", &int8_linear_nt_mp22, "Native mp_22 IMMA INT8 W8A8 Linear with fused dequant epilogue");
    m.def("w8a16_int8_gemv", &w8a16_int8_gemv_mp22, "Vectorized mp_22 W8A16 INT8 GEMV");
    m.def("w8a16_fp8_gemv", &w8a16_fp8_gemv_mp22, "Vectorized mp_22 W8A16 FP8 GEMV");
    m.def("w4a16_int4_gemv", &w4a16_int4_gemv_mp22, "Zero-barrier sub-warp mp_22 W4A16 INT4 GEMV");
    m.def("adamw_step", &adamw_step_mp22, "Vectorized mp_22 fused AdamW update");
    m.def("adamw_multi_tensor", &adamw_multi_tensor_mp22, "Single-launch multi-tensor mp_22 AdamW update");
    m.def("fp64_unary", &fp64_unary_mp22, "Native IEEE FP64 unary math ops on mp_22");
    m.def("fp64_act_bwd", &fp64_act_bwd_mp22, "Native IEEE FP64 activation backward (relu/selu/celu) on mp_22");
    m.def("fp64_clamp", &fp64_clamp_mp22, "Native IEEE FP64 clamp on mp_22");
    m.def("fp64_where", &fp64_where_mp22, "Native IEEE FP64 where on mp_22");
    m.def("fp64_binary_minmax", &fp64_binary_minmax_mp22, "Native IEEE FP64 maximum/minimum on mp_22");
    m.def("fp64_bmm", &fp64_bmm_mp22, "Native IEEE FP64 tiled batched GEMM on mp_22");
    m.def("fp64_minmax_lastdim", &fp64_minmax_lastdim_mp22, "Native IEEE FP64 max/min/argmax/argmin on mp_22");
    m.def("fp64_logsumexp_lastdim", &fp64_logsumexp_lastdim_mp22, "Native IEEE FP64 logsumexp on mp_22");
    m.def("fp64_cum_lastdim", &fp64_cum_lastdim_mp22, "Native IEEE FP64 cumsum/cumprod on mp_22");
    m.def("fp64_softmax_lastdim", &fp64_softmax_lastdim_mp22, "Native IEEE FP64 softmax/log_softmax on mp_22");
    m.def("fp64_layernorm_lastdim", &fp64_layernorm_lastdim_mp22, "Native IEEE FP64 layer_norm on mp_22");
    m.def("int_bmm", &int_bmm_mp22, "Exact tiled integer batched GEMM on mp_22");
    m.def("stable_sort_pack32", &stable_sort_pack32_mp22, "Order-preserving stable sort key packer (<=32b)");
    m.def("stable_sort_split64", &stable_sort_split64_mp22, "2-pass LSD stable sort key splitter (float64/int64)");
    m.def("stable_sort_pack_hi64", &stable_sort_pack_hi64_mp22, "2-pass LSD stable sort high-32 packer");
}
