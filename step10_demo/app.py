"""STEP 10 - Live demo app (Gradio): baseline vs improved on the same case, plus the construction timeline.

It only READS finished results from OUT_ROOT (no GPU, no models), so it starts in seconds and cannot crash on stage.
Tabs:
  1. Compare     pick a split (e.g. dark_severe) -> input photos, baseline vs improved BIM status in 3D, numbers
  2. Timeline    simulated construction stages 1-4: true vs detected progress, which elements are missing
  3. Drone       Pix4D real drone images: baseline vs improved reconstruction (no BIM exists for this site)
  4. Results     the final tables

Run on Colab : !python step10_demo/app.py --out_root /content/drive/MyDrive/G23_outputs --share
Run locally  : python step10_demo/app.py --out_root <folder with the downloaded G23_outputs>
Needs: gradio, plotly, numpy (Colab has numpy/plotly; `pip install gradio` once).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from common.io_utils import load_ply  # noqa: E402

STATUS_COL = {"built": "#1aa33f", "deviated": "#f2b20d", "missing": "#d91a1a", "not_visible": "#a6a6a6"}


def jload(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


ERRORS = []


def safe(fn, default, *args):
    """Run one piece of the page; on failure print the error (Colab cell output) and show it in the app."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        ERRORS.append(f"{fn.__name__}: {type(e).__name__}: {str(e)[:200]}")
        return default


def splits_available(root, method="baseline"):
    d = os.path.join(root, "runs", method)
    return sorted(os.listdir(d), key=lambda s: (s != "std", s)) if os.path.isdir(d) else []


def bim_status_figure(root, method, split, title, scenario=None, n=25_000):
    import plotly.graph_objects as go
    b = np.load(os.path.join(root, "bim", "step2_scan_frame", "bim_scan_frame.npz"))
    xyz, lab = b["xyz"], b["label"]
    if scenario:
        sc = jload(os.path.join(root, "runs", method, split, "sim", "scenarios.json")) or {}
        recs = sc.get(scenario, {}).get("records", [])
        status = [r["status"] for r in recs]
    else:
        rows = jload(os.path.join(root, "runs", method, split, "status", "element_status.json")) or []
        status = [r["status"] for r in rows]
    if not status:
        return go.Figure().update_layout(title=f"{title}: no result yet")
    st = np.array(status)[lab]
    i = np.random.default_rng(0).choice(len(xyz), min(n, len(xyz)), replace=False)
    fig = go.Figure()
    for s, c in STATUS_COL.items():
        m = st[i] == s
        if m.any():
            p = xyz[i][m]
            fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name=s,
                                       marker=dict(size=1.6, color=c)))
    fig.update_layout(title=title, height=520, margin=dict(l=0, r=0, t=40, b=0), scene=dict(aspectmode="data"),
                      legend=dict(itemsizing="constant"))
    return fig


def numbers(root, method, split):
    st = jload(os.path.join(root, "runs", method, split, "sim", "status_metrics.json")) or {}
    reg = jload(os.path.join(root, "runs", method, split, "reg", "reg_report.json")) or {}
    summ = jload(os.path.join(root, "runs", method, split, "status", "summary.json")) or {}
    ov = st.get("overall", {})
    f = lambda v, d=3: "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))  # noqa: E731
    return (f"**{method}**  \n"
            f"element status macro-F1: **{f(ov.get('macro_f1'))}**, accuracy {f(ov.get('accuracy'))}  \n"
            f"missing recall {f((ov.get('per_class', {}).get('missing') or {}).get('recall'))}, "
            f"deviated recall {f((ov.get('per_class', {}).get('deviated') or {}).get('recall'))}  \n"
            f"scale used {f(reg.get('total_scale'))} (1.0 = AMB3R metric), "
            f"registration error {f((reg.get('vs_oracle') or {}).get('centre_shift_m'))} m  \n"
            f"now: {summ.get('counts', {})}")


def thumbs(split, n=8):
    d = os.path.join(config.DATA, "views_std" if split == "std" else os.path.join("stress", split))
    if not os.path.isdir(d):
        return []
    imgs = sorted(f for f in os.listdir(d) if f.lower().endswith(".jpg"))
    return [os.path.join(d, f) for f in imgs[:: max(1, len(imgs) // n)][:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=config.OUT_ROOT)
    ap.add_argument("--share", action="store_true", help="public link (needed on Colab)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    import gradio as gr
    root = a.out_root
    splits = splits_available(root) or ["std"]

    with gr.Blocks(title="G-23 Construction Monitoring") as demo:
        gr.Markdown("# Construction progress monitoring: images → 3D → BIM\nGroup G-23 · AMB3R + RAP baseline vs our "
                    "improved pipeline (enhancement, AMB3R+DA3 fusion, filtering, BIM-guided scale)")
        with gr.Tab("1 · Compare"):
            split = gr.Dropdown(splits, value="dark_severe" if "dark_severe" in splits else splits[0], label="Test case")
            gal = gr.Gallery(label="Input photos (what the camera saw)", columns=8, height=160)
            with gr.Row():
                fb, fi = gr.Plot(label="Baseline"), gr.Plot(label="Improved")
            with gr.Row():
                nb, ni = gr.Markdown(), gr.Markdown()

            def show(s):
                # each part on its own: one missing file must not turn the whole tab into "Error"
                out = [safe(thumbs, [], s),
                       safe(bim_status_figure, None, root, "baseline", s, f"Baseline · {s}"),
                       safe(bim_status_figure, None, root, "improved", s, f"Improved · {s}"),
                       safe(numbers, "", root, "baseline", s), safe(numbers, "", root, "improved", s)]
                errs = [e for e in ERRORS if e]
                if errs:
                    out[3] = (out[3] or "") + "\n\n**problem:** " + " | ".join(errs)
                    ERRORS.clear()
                return tuple(out)
            split.change(show, split, [gal, fb, fi, nb, ni])
            demo.load(show, split, [gal, fb, fi, nb, ni])
        with gr.Tab("2 · Timeline"):
            names = [n for n, _ in config.STAGES]
            with gr.Row():
                tsplit = gr.Dropdown(splits, value="std", label="Test case")
                tmethod = gr.Radio(["baseline", "improved"], value="improved", label="Method")
            stage = gr.Slider(1, len(names), value=1, step=1, label="Construction stage (simulated)")
            tfig, tmd = gr.Plot(), gr.Markdown()

            def show_stage(s, m, k):
                name = names[int(k) - 1]
                sp = (jload(os.path.join(root, "runs", m, s, "sim", "stages_progress.json")) or {}).get(name, {})
                md = (f"### {name}\ntrue progress **{sp.get('true_progress', 0):.0f} %** · detected "
                      f"**{sp.get('pred_progress', 0):.0f} %** · element accuracy "
                      f"{(sp.get('accuracy') or 0) * 100:.0f} % (test elements)" if sp else "no result yet")
                fig = safe(bim_status_figure, None, root, m, s, f"{m} · {name}", name)
                if ERRORS:
                    md += "\n\n**problem:** " + " | ".join(ERRORS)
                    ERRORS.clear()
                return fig, md
            for w in (tsplit, tmethod, stage):
                w.change(show_stage, [tsplit, tmethod, stage], [tfig, tmd])
        with gr.Tab("3 · Drone (Pix4D)"):
            png = os.path.join(root, "pix4d", "pix4d_baseline_vs_improved.png")
            gr.Markdown("Real eBee drone images of a construction site (Courtesy of Pix4D). No BIM exists for this "
                        "site, so this is reconstruction only: baseline vs improved.")
            img = None
            if os.path.exists(png):                      # pass pixels, not a Drive path (Gradio file-path limits)
                from PIL import Image as PILImage
                img = np.asarray(PILImage.open(png).convert("RGB"))
            gr.Image(img, label="side view")
            for name in ("baseline", "improved"):
                p = os.path.join(root, "pix4d", name, "points.ply")
                if os.path.exists(p):
                    import plotly.graph_objects as go
                    xyz, rgb = load_ply(p, with_colors=True)
                    i = np.random.default_rng(0).choice(len(xyz), min(40_000, len(xyz)), replace=False)
                    col = [f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})" for r, g, b in rgb[i]] if rgb is not None else "gray"
                    gr.Plot(go.Figure(go.Scatter3d(x=xyz[i, 0], y=xyz[i, 1], z=xyz[i, 2], mode="markers",
                                                   marker=dict(size=1.2, color=col))).update_layout(
                        title=f"Pix4D · {name}", height=480, scene=dict(aspectmode="data"),
                        margin=dict(l=0, r=0, t=40, b=0)))
        with gr.Tab("4 · Results"):
            for f in ("table_main.md", "table_failure_analysis.md", "table_ablation.md"):
                p = os.path.join(root, "results", f)
                gr.Markdown(open(p).read() if os.path.exists(p) else f"*{f}: run the evaluation step first*")
    # Gradio 4/5 refuses to send files outside the working folder (the photos in /content/g23_data and the
    # results on Drive) -> every output of the tab shows "Error". Allow those folders explicitly.
    allowed = [p for p in {os.path.abspath(root), os.path.abspath(config.DATA)} if os.path.isdir(p)]
    kw = dict(share=a.share, allowed_paths=allowed, show_error=True, server_name="0.0.0.0", server_port=a.port)
    import inspect
    if "ssr_mode" in inspect.signature(demo.launch).parameters:
        kw["ssr_mode"] = False          # Gradio 5/6 server-side rendering can leave share links stuck on "Loading"
    demo.queue().launch(**kw)


if __name__ == "__main__":
    main()
