"""s4000-ops: Bugfixes, missing operators, and fused kernels for MTT S4000 (mp_22)."""

from .adapters import patch_diffusers, patch_transformers
from .ops import *  # noqa: F401, F403
from .patch import is_patched, patch, patched_context, unpatch
from .utils import get_device_info, get_musa_arch, has_musa

__version__ = "0.2.0"
