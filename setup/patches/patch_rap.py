"""Make RAP (PRBonn/RAP) run headless on GPUs older than Ampere (T4, P100, GTX 16xx).

Patch 1 (flow_model/layer.py): flash-attn fallback, see below.
Patch 2 (config/visualizer/flow.yaml): renderer mitsuba -> none. Only affects saved preview
images (mitsuba is not installed in our env); registration output is unchanged.

RAP calls flash-attn 2 (`flash_attn_varlen_qkvpacked_func`), which only supports
compute capability >= 8.0. This patch keeps flash-attn when it is available on an
Ampere+ GPU and otherwise falls back to PyTorch's scaled_dot_product_attention,
run once per variable-length segment. The maths is identical (softcap = 0 in RAP).

Usage:  python patch_rap.py /path/to/RAP
The patches are idempotent: running it twice changes nothing.
"""
import re
import sys
from pathlib import Path

MARKER = "# [G23 patch] flash-attn fallback"

HELPER = f'''
{MARKER}
import torch.nn.functional as _F
try:
    import flash_attn
    _HAS_FLASH_ATTN = True
except ImportError:
    flash_attn = None
    _HAS_FLASH_ATTN = False


def _varlen_attn(qkv, cu_seqlens, max_seqlen, softcap=0.0):
    """qkv: (total_tokens, 3, heads, head_dim); cu_seqlens: (n_segments + 1,)."""
    if _HAS_FLASH_ATTN and torch.cuda.get_device_capability(qkv.device)[0] >= 8:
        return flash_attn.flash_attn_varlen_qkvpacked_func(
            qkv=qkv, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, softcap=softcap)
    if softcap:
        raise NotImplementedError("softcap != 0 is not supported by the SDPA fallback")
    bounds = cu_seqlens.tolist()
    out = torch.empty_like(qkv[:, 0])
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e <= s:
            continue
        q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in qkv[s:e].unbind(1))  # (1, H, L, D)
        out[s:e] = _F.scaled_dot_product_attention(q, k, v).squeeze(0).transpose(0, 1)
    return out
'''


def patch_renderer(rap_root: str) -> None:
    cfg = Path(rap_root) / "config" / "visualizer" / "flow.yaml"
    src = cfg.read_text()
    if re.search(r"^renderer: none", src, re.M):
        print(f"already patched: {cfg}")
        return
    if not re.search(r"^renderer: mitsuba", src, re.M):
        sys.exit(f"unexpected config, 'renderer: mitsuba' not found in {cfg}")
    cfg.write_text(re.sub(r"^renderer: mitsuba", "renderer: none", src, count=1, flags=re.M))
    print(f"set renderer: none in {cfg}")


def main(rap_root: str) -> None:
    patch_flash_attn(rap_root)
    patch_renderer(rap_root)


def patch_flash_attn(rap_root: str) -> None:
    layer = Path(rap_root) / "rectified_point_flow" / "flow_model" / "layer.py"
    src = layer.read_text()
    if MARKER in src:
        print(f"already patched: {layer}")
        return
    if "import flash_attn\n" not in src:
        sys.exit(f"unexpected file layout, 'import flash_attn' not found in {layer}")
    src = src.replace("import flash_attn\n", "", 1)
    n_calls = src.count("flash_attn.flash_attn_varlen_qkvpacked_func(")
    if n_calls == 0:
        sys.exit("no flash_attn_varlen_qkvpacked_func calls found; upstream code changed")
    src = src.replace("flash_attn.flash_attn_varlen_qkvpacked_func(", "_varlen_attn(")
    # insert the helper after the last top-level import line
    lines = src.splitlines(keepends=True)
    last_import = max(i for i, l in enumerate(lines) if l.startswith(("import ", "from ")))
    lines.insert(last_import + 1, HELPER)
    layer.write_text("".join(lines))
    print(f"patched {n_calls} call(s) in {layer}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
