"""Check that our flash-attn replacements match exact attention (run on the GPU, after patching).

Usage: python test_attention_shims.py /path/to/amb3r /path/to/RAP
Prints the max abs error of each shim vs. a float32 reference, on equal and unequal segments.
"""
import sys

import torch


def reference(qkv, cu, scale):
    qkv = qkv.float()
    out = torch.zeros_like(qkv[:, 0])
    b = cu.tolist()
    for s, e in zip(b[:-1], b[1:]):
        q, k, v = qkv[s:e].unbind(1)                      # (L, H, D)
        a = torch.einsum("lhd,mhd->hlm", q, k) * scale
        out[s:e] = torch.einsum("hlm,mhd->lhd", a.softmax(-1), v)
    return out


def main(amb3r_root, rap_root):
    sys.path.insert(0, amb3r_root)
    sys.path.insert(0, rap_root)
    from thirdparty.ptv3 import point_transformer as ptv3
    from rectified_point_flow.flow_model import layer as rap_layer

    torch.manual_seed(0)
    H, D = 8, 64
    ok = True
    for name, lens in [("equal", [128] * 6), ("unequal", [100, 37, 256, 5])]:
        cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device="cuda", dtype=torch.int32)
        qkv = torch.randn(sum(lens), 3, H, D, device="cuda", dtype=torch.float16)
        ref = reference(qkv, cu, D ** -0.5)
        a = ptv3.flash_attn.flash_attn_varlen_qkvpacked_func(qkv, cu, max_seqlen=max(lens), softmax_scale=D ** -0.5)
        r = rap_layer._varlen_attn(qkv, cu, max(lens))
        ea, er = (a.float() - ref).abs().max().item(), (r.float() - ref).abs().max().item()
        print(f"{name:8s} AMB3R/PTv3 shim max err {ea:.2e} | RAP shim max err {er:.2e}")
        ok &= ea < 1e-2 and er < 1e-2
    print("ATTENTION SHIMS OK" if ok else "ATTENTION SHIMS MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
