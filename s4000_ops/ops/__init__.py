"""Public operators exposed by s4000-ops."""

from .act import geglu, geglu_packed, swiglu, swiglu_packed
from .attention import (
    flash_attention_triton_fwd,
    flash_decode_gqa,
    mla_attention,
    sdpa_s4000,
    sliding_window_attention,
    tiled_attention_forward,
    varlen_paged_attention,
)
from .dit import adaln_zero_gate_residual, conv2d_fp32_ieee, patchify_2d, unpatchify_2d
from .lora import fused_lora_linear
from .loss import cross_entropy, fused_linear_cross_entropy
from .moe import grouped_mm, moe_permute, moe_topk_softmax, moe_unpermute
from .norm import adaln_modulate, add_rms_norm, group_norm_silu, layer_norm, rms_norm
from .optim import S4000FusedAdamW, fused_adamw_update
from .quant import (
    int8_mm,
    int8_w8a8_linear,
    pack_int4_weight,
    quantize_int4_groupwise,
    quantize_int8_per_row,
    scaled_mm_mp22,
    w4a16_int4_linear,
    w8a16_fp8_linear,
    w8a16_int8_linear,
)
from .rope import apply_rope, build_rope_cache_nd, qk_norm_rope, rope_1d, rope_2d, rope_3d

__all__ = [
    "adaln_modulate",
    "adaln_zero_gate_residual",
    "add_rms_norm",
    "apply_rope",
    "build_rope_cache_nd",
    "conv2d_fp32_ieee",
    "cross_entropy",
    "flash_attention_triton_fwd",
    "flash_decode_gqa",
    "fused_adamw_update",
    "fused_linear_cross_entropy",
    "fused_lora_linear",
    "geglu",
    "geglu_packed",
    "group_norm_silu",
    "grouped_mm",
    "int8_mm",
    "int8_w8a8_linear",
    "layer_norm",
    "mla_attention",
    "moe_permute",
    "moe_topk_softmax",
    "moe_unpermute",
    "pack_int4_weight",
    "patchify_2d",
    "qk_norm_rope",
    "quantize_int4_groupwise",
    "quantize_int8_per_row",
    "rms_norm",
    "rope_1d",
    "rope_2d",
    "rope_3d",
    "S4000FusedAdamW",
    "scaled_mm_mp22",
    "sdpa_s4000",
    "sliding_window_attention",
    "swiglu",
    "swiglu_packed",
    "tiled_attention_forward",
    "unpatchify_2d",
    "varlen_paged_attention",
    "w4a16_int4_linear",
    "w8a16_fp8_linear",
    "w8a16_int8_linear",
]
