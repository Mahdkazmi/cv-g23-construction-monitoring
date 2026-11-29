"""Make AMB3R (HengyiWang/amb3r) run on GPUs older than Ampere (T4, P100, GTX 16xx).

AMB3R's backend uses PointTransformerV3 (thirdparty/ptv3), which asserts that flash-attn is
installed and calls `flash_attn.flash_attn_varlen_qkvpacked_func`. flash-attn 2 needs compute
capability >= 8.0. This patch installs a drop-in shim with the same function signature, built on
torch.nn.functional.scaled_dot_product_attention (memory-efficient kernel, no K x K matrix).
Attention is computed per patch exactly as flash-attn does; outputs match up to fp16 rounding.
If real flash-attn imports and the GPU is Ampere+, the original is used.

The bf16 -> fp16 switch is done in baseline/amb3r_infer.py, not here.

Usage:  python patch_amb3r.py /path/to/amb3r        (idempotent)
"""
import sys
from pathlib import Path

MARKER = "# [G23 patch] flash-attn shim"

OLD = """try:
    import flash_attn
except ImportError:
    flash_attn = None
"""

NEW = f'''{MARKER}
import types as _types
import torch.nn.functional as _F


def _sdpa_varlen_qkvpacked(qkv, cu_seqlens, max_seqlen=None, dropout_p=0.0, softmax_scale=None, **_):
    """qkv: (total, 3, H, D); attention within each [cu_seqlens[i], cu_seqlens[i+1]) segment."""
    bounds = cu_seqlens.tolist()
    lengths = [e - s for s, e in zip(bounds[:-1], bounds[1:])]
    if lengths and min(lengths) == max(lengths) and bounds[0] == 0 and bounds[-1] == qkv.shape[0]:
        L = lengths[0]                                   # equal patches -> one batched call
        q, k, v = qkv.reshape(-1, L, *qkv.shape[1:]).permute(2, 0, 3, 1, 4).unbind(0)   # (n, H, L, D)
        out = _F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, scale=softmax_scale)
        return out.transpose(1, 2).reshape(qkv.shape[0], *qkv.shape[2:])
    out = torch.zeros_like(qkv[:, 0])
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e > s:
            q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in qkv[s:e].unbind(1))
            out[s:e] = _F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, scale=softmax_scale).squeeze(0).transpose(0, 1)
    return out


try:
    import flash_attn
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
        raise ImportError("flash-attn 2 unsupported on this GPU")
except ImportError:
    flash_attn = _types.SimpleNamespace(flash_attn_varlen_qkvpacked_func=_sdpa_varlen_qkvpacked)
'''


def main(root: str) -> None:
    f = Path(root) / "thirdparty" / "ptv3" / "point_transformer.py"
    src = f.read_text()
    if MARKER in src:
        print(f"already patched: {f}")
        return
    if OLD not in src:
        sys.exit(f"unexpected layout: flash_attn import block not found in {f}")
    if "\nimport torch\n" not in src.split(OLD)[0]:
        sys.exit("expected 'import torch' before the flash_attn import block")
    f.write_text(src.replace(OLD, NEW, 1))
    print(f"patched {f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
