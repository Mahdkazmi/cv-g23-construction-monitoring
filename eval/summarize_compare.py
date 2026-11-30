"""Tables for the report from eval/run_compare.py outputs: <root>/<split>/compare/compare.json.

  1. main table: baseline (RAP) vs improved per split (standard + stress): registration success, RTE, scale error,
     progress F1 and false "missing" in the finished room; oracle_sim3 F1 as the upper bound
  2. ablation table (splits that ran the abl_* methods, normally std)

Usage: python eval/summarize_compare.py outputs/04_compare   -> prints + writes compare_summary.md/.csv there
"""
import csv
import glob
import json
import os
import sys


def fmt(r, k, f="{:.2f}"):
    return f.format(r[k]) if r and r.get("ok") and k in r else "-"


def main():
    root = sys.argv[1]
    data = {}
    for p in sorted(glob.glob(os.path.join(root, "*", "compare", "compare.json"))):
        split = os.path.basename(os.path.dirname(os.path.dirname(p)))
        data[split] = {r["method"]: r for r in json.load(open(p))}
    order = sorted(data, key=lambda s: (s != "std", s))
    md = ["| split | GT scale | RAP ok | RAP RTE (m) | RAP F1 | RAP false missing | improved ok | improved RTE (m) | "
          "improved scale err | improved F1 | improved false missing | oracle F1 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for s in order:
        d = data[s]
        rap, imp, orc = d.get("rap"), d.get("improved"), d.get("oracle_sim3")
        ref = imp or rap or orc or {}
        gts = ref.get("gt_scale")
        serr = (f"{100 * (imp['scale'] / gts - 1):+.1f} %" if imp and imp.get("ok") and gts else "-")
        fm = lambda r: (f"{r['false_missing_finished']}/{r['n_observable']}" if r and r.get("ok") else "-")  # noqa: E731
        md.append(f"| {s} | {gts if gts else '-'} | {fmt(rap, 'success', '{}')} | {fmt(rap, 'RTE_m', '{:.3f}')} | "
                  f"{fmt(rap, 'progress_f1')} | {fm(rap)} | {fmt(imp, 'success', '{}')} | {fmt(imp, 'RTE_m', '{:.3f}')} | "
                  f"{serr} | {fmt(imp, 'progress_f1')} | {fm(imp)} | {fmt(orc, 'progress_f1')} |")
        for m, r in d.items():
            rows.append(dict(split=s, **r))
    n = lambda m: sum(1 for s in order if data[s].get(m, {}).get("success"))  # noqa: E731
    k = lambda m: sum(1 for s in order if m in data[s])  # noqa: E731
    md.append(f"\nRegistration success: RAP {n('rap')}/{k('rap')}, improved {n('improved')}/{k('improved')}")
    abl = [s for s in order if any(m.startswith("abl_") for m in data[s])]
    for s in abl:
        md += ["", f"Ablation ({s}):", "",
               "| method | success | RRE (deg) | RTE (m) | scale | progress F1 | false missing | s |",
               "|---|---|---|---|---|---|---|---|"]
        for m in ["improved"] + sorted(x for x in data[s] if x.startswith("abl_")):
            r = data[s].get(m)
            md.append(f"| {m} | {fmt(r, 'success', '{}')} | {fmt(r, 'RRE_deg')} | {fmt(r, 'RTE_m', '{:.3f}')} | "
                      f"{fmt(r, 'scale', '{:.4f}')} | {fmt(r, 'progress_f1')} | "
                      f"{(str(r['false_missing_finished']) + '/' + str(r['n_observable'])) if r and r.get('ok') else '-'} | "
                      f"{fmt(r, 'register_seconds', '{}')} |")
    text = "\n".join(md)
    print(text)
    open(os.path.join(root, "compare_summary.md"), "w").write(text + "\n")
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda x: (x not in ("split", "method"), x))
        with open(os.path.join(root, "compare_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
