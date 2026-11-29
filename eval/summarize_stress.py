"""Collect recon_eval.py results of every split into one table (the failure-analysis table).

Expects <runs>/<split>/pred/meta.json and <runs>/<split>/eval/metrics.json, as written by notebook 02.
A split whose model run or evaluation failed is still listed (status column), so failures are visible.

Usage: python eval/summarize_stress.py outputs/02_amb3r_stress [--ref std]
Writes <runs>/stress_summary.csv and <runs>/stress_summary.md, and prints the markdown table.
"""
import argparse
import csv
import json
import os

COLUMNS = [  # (header, function of (meta, metrics) -> value)
    ("views", lambda me, m: m.get("n_views", me.get("n_images"))),
    ("rot med (deg)", lambda me, m: m["sim3"]["rot_err_deg"]["median"]),
    ("rot max (deg)", lambda me, m: m["sim3"]["rot_err_deg"]["max"]),
    ("centre RMSE sim3 (m)", lambda me, m: m["sim3"]["centre_err_m"]["rmse"]),
    ("scale sim3 (1 = metric)", lambda me, m: m["sim3"]["scale"]),
    ("centre RMSE metric (m)", lambda me, m: m["se3"]["centre_err_m"]["rmse"]),
    ("acc med (m)", lambda me, m: m["cloud_all"]["accuracy_median_m"]),
    ("F@5cm", lambda me, m: m["cloud_all"]["fscore_5cm"]),
    ("F@10cm", lambda me, m: m["cloud_all"]["fscore_10cm"]),
    ("F@10cm metric", lambda me, m: m["cloud_all_se3"]["fscore_10cm"]),
    ("in room", lambda me, m: m["cloud_fraction_inside_room_bbox"]),
    ("time (s)", lambda me, m: me.get("inference_seconds")),
    ("GPU (GB)", lambda me, m: me.get("peak_gpu_mem_gb")),
]


def load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 100 else f"{v:.0f}"
    return str(v)


def split_order(name):
    """std first, then by condition, mild before severe."""
    if name == "std":
        return ("", 0)
    cond, _, level = name.rpartition("_")
    return (cond, {"mild": 1, "severe": 2}.get(level, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--ref", default="std", help="reference split for the F@10cm change column")
    a = ap.parse_args()
    splits = sorted((d for d in os.listdir(a.runs) if os.path.isdir(os.path.join(a.runs, d))), key=split_order)
    rows = []
    for s in splits:
        meta = load(os.path.join(a.runs, s, "pred", "meta.json"))
        met = load(os.path.join(a.runs, s, "eval", "metrics.json"))
        status = "ok" if met else ("model ok, eval failed" if meta else "model failed")
        row = {"split": s, "status": status}
        for h, f in COLUMNS:
            try:
                row[h] = f(meta or {}, met or {})
            except (KeyError, TypeError):
                row[h] = None
        rows.append(row)
    if not rows:
        raise SystemExit(f"no results under {a.runs}")
    ref = next((r for r in rows if r["split"] == a.ref and r["F@10cm"] is not None), None)
    for r in rows:
        r["dF@10cm vs ref"] = (r["F@10cm"] - ref["F@10cm"]) if ref and r["F@10cm"] is not None else None

    headers = ["split", "status"] + [h for h, _ in COLUMNS] + ["dF@10cm vs ref"]
    with open(os.path.join(a.runs, "stress_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    md = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    md += ["| " + " | ".join(fmt(r[h]) for h in headers) + " |" for r in rows]
    open(os.path.join(a.runs, "stress_summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
