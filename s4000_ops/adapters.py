"""Optional lightweight ecosystem adapters for HuggingFace Transformers and Diffusers."""

from __future__ import annotations

from typing import Dict

import torch

from .ops.norm import rms_norm
from .ops.rope import apply_rope


def patch_transformers() -> Dict[str, bool]:
    """Patch common Transformers RMSNorm / RoPE entry points if installed (safe no-op otherwise)."""
    applied: Dict[str, bool] = {}
    try:
        import transformers.models.llama.modeling_llama as llama_mod
    except Exception:
        llama_mod = None

    if llama_mod is not None:
        if hasattr(llama_mod, "LlamaRMSNorm"):
            orig_fwd = llama_mod.LlamaRMSNorm.forward

            def _llama_rms_fwd(self, hidden_states):
                if hidden_states.device.type == "musa":
                    return rms_norm(hidden_states, self.weight, eps=self.variance_epsilon)
                return orig_fwd(self, hidden_states)

            llama_mod.LlamaRMSNorm.forward = _llama_rms_fwd
            applied["llama_rms_norm"] = True

        if hasattr(llama_mod, "apply_rotary_pos_emb"):
            orig_rope = llama_mod.apply_rotary_pos_emb

            def _llama_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
                if q.device.type == "musa" and q.ndim == 4 and unsqueeze_dim == 1:
                    return (
                        apply_rope(q, cos, sin, interleaved=False, layout="bhsd"),
                        apply_rope(k, cos, sin, interleaved=False, layout="bhsd"),
                    )
                return orig_rope(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)

            llama_mod.apply_rotary_pos_emb = _llama_rope
            applied["llama_rope"] = True

    try:
        import transformers.models.qwen2.modeling_qwen2 as qwen_mod
    except Exception:
        qwen_mod = None

    if qwen_mod is not None and hasattr(qwen_mod, "Qwen2RMSNorm"):
        orig_q_fwd = qwen_mod.Qwen2RMSNorm.forward

        def _qwen_rms_fwd(self, hidden_states):
            if hidden_states.device.type == "musa":
                return rms_norm(hidden_states, self.weight, eps=self.variance_epsilon)
            return orig_q_fwd(self, hidden_states)

        qwen_mod.Qwen2RMSNorm.forward = _qwen_rms_fwd
        applied["qwen2_rms_norm"] = True

    return applied


def patch_diffusers() -> Dict[str, bool]:
    """Patch common Diffusers RMSNorm entry points if installed (safe no-op otherwise)."""
    applied: Dict[str, bool] = {}
    try:
        import diffusers.models.normalization as norm_mod
    except Exception:
        return applied

    if hasattr(norm_mod, "RMSNorm"):
        orig_fwd = norm_mod.RMSNorm.forward

        def _diff_rms_fwd(self, hidden_states):
            if (
                hidden_states.device.type == "musa"
                and getattr(self, "weight", None) is not None
                and getattr(self, "bias", None) is None
            ):
                return rms_norm(hidden_states, self.weight, eps=self.eps)
            return orig_fwd(self, hidden_states)

        norm_mod.RMSNorm.forward = _diff_rms_fwd
        applied["diffusers_rms_norm"] = True

    return applied
