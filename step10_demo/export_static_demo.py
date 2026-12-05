"""STEP 10 (no-server version) - export the demo as ONE offline HTML file. No Gradio, no link, no internet.

Reads the finished results in OUT_ROOT and writes OUT_ROOT/G23_demo.html. Open it by double-clicking it in any
browser (laptop, phone, presentation PC). It contains the same views as the Gradio app:
  1. Compare   pick a test case -> baseline vs improved BIM status in 3D + numbers
  2. Timeline  simulated construction stages 1-4: true vs detected progress, coloured BIM
  3. Results   the final tables (+ the drone picture if it exists)

The BIM points are stored once; each run only stores one status per element, so the file stays small (~5-8 MB,
most of it the plotting library, embedded so it works offline).

Colab : !python /content/code/step10_demo/export_static_demo.py --out_root /content/drive/MyDrive/G23_outputs
Local : python step10_demo/export_static_demo.py --out_root <downloaded G23_outputs>
Needs: numpy, plotly (both preinstalled on Colab).
"""
import argparse
import base64
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

STATUSES = ["built", "deviated", "missing", "not_visible"]
METHODS = ["baseline", "improved"]


def jload(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def codes(rows):
    """list of per-element dicts -> list of status codes (0..3, -1 unknown)."""
    return [STATUSES.index(r.get("status")) if r.get("status") in STATUSES else -1 for r in rows or []]


def numbers(root, m, s):
    st = jload(os.path.join(root, "runs", m, s, "sim", "status_metrics.json")) or {}
    reg = jload(os.path.join(root, "runs", m, s, "reg", "reg_report.json")) or {}
    summ = jload(os.path.join(root, "runs", m, s, "status", "summary.json")) or {}
    ov = st.get("overall", {}) or {}
    pc = ov.get("per_class", {}) or {}
    return dict(macro_f1=ov.get("macro_f1"), accuracy=ov.get("accuracy"),
                missing_recall=(pc.get("missing") or {}).get("recall"),
                deviated_recall=(pc.get("deviated") or {}).get("recall"),
                progress_err=ov.get("progress_abs_error_pct_points"),
                scale=reg.get("total_scale"), reg_method=reg.get("reg_method_used"),
                shift_m=(reg.get("vs_oracle") or {}).get("centre_shift_m"),
                rot_deg=(reg.get("vs_oracle") or {}).get("rot_err_deg"),
                counts=summ.get("counts", {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=config.OUT_ROOT)
    ap.add_argument("--out", default=None, help="default: <out_root>/G23_demo.html")
    ap.add_argument("--n_points", type=int, default=30000, help="BIM points drawn per plot")
    a = ap.parse_args()
    root = a.out_root
    out = a.out or os.path.join(root, "G23_demo.html")

    b = np.load(os.path.join(root, "bim", "step2_scan_frame", "bim_scan_frame.npz"))
    xyz, lab = b["xyz"], b["label"]
    i = np.random.default_rng(0).choice(len(xyz), min(a.n_points, len(xyz)), replace=False)
    xyz, lab = np.round(xyz[i] - xyz[i].min(0), 2), lab[i]

    runs_dir = os.path.join(root, "runs", "baseline")
    splits = sorted(os.listdir(runs_dir), key=lambda s: (s != "std", s)) if os.path.isdir(runs_dir) else []
    stage_names = [n for n, _ in config.STAGES]
    data = dict(x=xyz[:, 0].tolist(), y=xyz[:, 1].tolist(), z=xyz[:, 2].tolist(), lab=lab.astype(int).tolist(),
                splits=splits, stages=stage_names, runs={})
    for m in METHODS:
        for s in splits:
            d = os.path.join(root, "runs", m, s)
            if not os.path.isdir(d):
                continue
            sc = jload(os.path.join(d, "sim", "scenarios.json")) or {}
            sp = jload(os.path.join(d, "sim", "stages_progress.json")) or {}
            data["runs"][f"{m}/{s}"] = dict(
                status=codes(jload(os.path.join(d, "status", "element_status.json"))),
                num=numbers(root, m, s),
                stages={n: dict(status=codes((sc.get(n) or {}).get("records")),
                                true=(sp.get(n) or {}).get("true_progress"),
                                pred=(sp.get(n) or {}).get("pred_progress"),
                                acc=(sp.get(n) or {}).get("accuracy")) for n in stage_names})

    tables = {}
    for f in ("table_main.md", "table_failure_analysis.md", "table_ablation.md"):
        p = os.path.join(root, "results", f)
        if os.path.exists(p):
            tables[f] = open(p).read()
    data["tables"] = tables
    imgs = {}
    for name, p in (("Status score per test case", "results/plot_macro_f1.png"),
                    ("3D accuracy per test case", "results/plot_fscore.png"),
                    ("Drone (Pix4D): baseline vs improved", "pix4d/pix4d_baseline_vs_improved.png")):
        p = os.path.join(root, p)
        if os.path.exists(p) and os.path.getsize(p) < 4e6:
            imgs[name] = "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()
    data["images"] = imgs

    try:
        from plotly.offline import get_plotlyjs
        plotly_tag = "<script>" + get_plotlyjs() + "</script>"
    except ImportError:                                  # needs internet then
        plotly_tag = '<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>'

    html = TEMPLATE.replace("/*PLOTLY*/", plotly_tag).replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
    with open(out, "w") as f:
        f.write(html)
    print(f"wrote {out}  ({os.path.getsize(out) / 1e6:.1f} MB, {len(data['runs'])} runs, splits: {splits})")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G-23 Construction Monitoring</title>
/*PLOTLY*/
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1b1f24;--mut:#5b6470;--line:#e2e5ea;--acc:#1a73e8}
@media (prefers-color-scheme:dark){:root{--bg:#121417;--card:#1c1f24;--ink:#e8eaed;--mut:#9aa1ab;--line:#2c3138;--acc:#8ab4f8}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:18px 20px 6px}h1{margin:0;font-size:22px}header p{margin:4px 0 0;color:var(--mut)}
nav{display:flex;gap:4px;padding:10px 20px;border-bottom:1px solid var(--line);flex-wrap:wrap}
nav button{border:0;background:none;color:var(--mut);font:inherit;padding:8px 12px;border-radius:8px;cursor:pointer}
nav button.on{background:var(--card);color:var(--acc);font-weight:600;box-shadow:0 1px 2px #0002}
main{padding:16px 20px;max-width:1500px;margin:auto}.tab{display:none}.tab.on{display:block}
.row{display:flex;gap:14px;flex-wrap:wrap}.col{flex:1 1 420px;min-width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}
label{color:var(--mut);margin-right:6px}select,input{font:inherit;padding:6px 8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink)}
.plot{height:520px}.num{font-size:14px;margin-top:8px}.num b{font-size:16px}.mut{color:var(--mut)}
.legend span{display:inline-block;margin-right:14px}.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px;vertical-align:-1px}
table{border-collapse:collapse;font-size:13px;margin:8px 0 18px;display:block;overflow-x:auto}td,th{border:1px solid var(--line);padding:4px 8px;white-space:nowrap}th{background:var(--bg)}
img{max-width:100%;border-radius:8px;background:#fff}
</style></head><body>
<header><h1>Construction progress monitoring: photos → 3D → BIM</h1>
<p>Group G-23 · AMB3R + RAP baseline vs our improved pipeline (enhancement, AMB3R+DA3 fusion, filtering, BIM-guided scale)</p></header>
<nav><button class="on" data-t="cmp">1 · Compare</button><button data-t="tl">2 · Timeline</button><button data-t="res">3 · Results</button></nav>
<main>
<section id="cmp" class="tab on">
  <div class="card"><label for="split">Test case</label><select id="split"></select>
  <span class="legend" style="margin-left:14px"></span></div>
  <div class="row" style="margin-top:14px">
    <div class="col card"><div id="pb" class="plot"></div><div id="nb" class="num"></div></div>
    <div class="col card"><div id="pi" class="plot"></div><div id="ni" class="num"></div></div>
  </div>
</section>
<section id="tl" class="tab">
  <div class="card row" style="align-items:center">
    <div><label for="tsplit">Test case</label><select id="tsplit"></select></div>
    <div><label for="tmeth">Method</label><select id="tmeth"><option>improved</option><option>baseline</option></select></div>
    <div style="flex:1;min-width:220px"><label for="stage">Construction stage</label><input id="stage" type="range" min="1" max="4" value="1" style="width:60%;vertical-align:middle"> <b id="sname"></b></div>
  </div>
  <div class="card" style="margin-top:14px"><div id="pt" class="plot"></div><div id="nt" class="num"></div></div>
</section>
<section id="res" class="tab"><div id="tables" class="card"></div></section>
</main>
<script>
const D=/*DATA*/;
const COL=["#1aa33f","#f2b20d","#d91a1a","#a6a6a6"],NAME=["built","deviated","missing","not visible"];
const dark=matchMedia("(prefers-color-scheme: dark)").matches,fg=dark?"#e8eaed":"#1b1f24";
document.querySelector(".legend").innerHTML=NAME.map((n,k)=>`<span><i style="background:${COL[k]}"></i>${n}</span>`).join("");
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{document.querySelectorAll("nav button,.tab").forEach(e=>e.classList.remove("on"));
  b.classList.add("on");document.getElementById(b.dataset.t).classList.add("on");window.dispatchEvent(new Event("resize"));});
function fmt(v,d=3){return v==null?"–":(typeof v==="number"?v.toFixed(d):String(v));}
function draw(div,codes,title){
  if(!codes||!codes.length){Plotly.react(div,[],{title:{text:title+": no result",font:{color:fg}},paper_bgcolor:"rgba(0,0,0,0)"});return;}
  const tr=NAME.map((n,k)=>({type:"scatter3d",mode:"markers",name:n,x:[],y:[],z:[],marker:{size:1.6,color:COL[k]}}));
  for(let j=0;j<D.lab.length;j++){const c=codes[D.lab[j]];if(c>=0&&c<4){tr[c].x.push(D.x[j]);tr[c].y.push(D.y[j]);tr[c].z.push(D.z[j]);}}
  Plotly.react(div,tr.filter(t=>t.x.length),{title:{text:title,font:{color:fg}},margin:{l:0,r:0,t:40,b:0},showlegend:false,
    paper_bgcolor:"rgba(0,0,0,0)",scene:{aspectmode:"data",xaxis:{visible:false},yaxis:{visible:false},zaxis:{visible:false}}},{responsive:true});
}
function numHtml(m,r){if(!r)return `<b>${m}</b>: no result`;const n=r.num,c=n.counts||{};
  return `<b>${m}</b><br>status macro-F1 <b>${fmt(n.macro_f1)}</b> · accuracy ${fmt(n.accuracy)}<br>
  missing recall ${fmt(n.missing_recall)} · deviated recall ${fmt(n.deviated_recall)} · progress error ${fmt(n.progress_err,1)} pp<br>
  <span class="mut">placement: ${n.reg_method||"–"} · rotation error ${fmt(n.rot_deg,2)}° · shift ${fmt(n.shift_m,2)} m · scale ${fmt(n.scale)}</span><br>
  <span class="mut">now: ${Object.entries(c).map(([k,v])=>k+" "+v).join(" · ")}</span>`;}
const sel=document.getElementById("split"),tsel=document.getElementById("tsplit");
D.splits.forEach(s=>{sel.add(new Option(s,s));tsel.add(new Option(s,s));});
if(D.splits.includes("dark_severe"))sel.value="dark_severe";
function cmp(){const s=sel.value;["baseline","improved"].forEach((m,k)=>{const r=D.runs[m+"/"+s];
  draw(k?"pi":"pb",r&&r.status,(k?"Improved":"Baseline")+" · "+s);document.getElementById(k?"ni":"nb").innerHTML=numHtml(m,r);});}
function tl(){const r=D.runs[document.getElementById("tmeth").value+"/"+tsel.value],k=+document.getElementById("stage").value,n=D.stages[k-1];
  document.getElementById("sname").textContent=n;const st=r&&r.stages[n];draw("pt",st&&st.status,n);
  document.getElementById("nt").innerHTML=st&&st.true!=null?`true progress <b>${fmt(st.true,0)} %</b> · detected <b>${fmt(st.pred,0)} %</b> · element accuracy ${fmt(st.acc==null?null:100*st.acc,0)} % (test elements)`:"no result";}
sel.onchange=cmp;tsel.onchange=tl;document.getElementById("tmeth").onchange=tl;document.getElementById("stage").oninput=tl;
function md(t){const out=[];let tb=null;for(const l of t.split("\n")){if(/^\s*\|/.test(l)){if(/^\s*\|[\s:|-]+\|\s*$/.test(l))continue;
  const c=l.trim().replace(/^\||\|$/g,"").split("|").map(x=>x.trim().replace(/\*\*/g,""));if(!tb){tb=[`<tr>${c.map(x=>`<th>${x}</th>`).join("")}</tr>`];}else tb.push(`<tr>${c.map(x=>`<td>${x}</td>`).join("")}</tr>`);}
  else{if(tb){out.push(`<table>${tb.join("")}</table>`);tb=null;}if(l.startsWith("#"))out.push(`<h3>${l.replace(/^#+\s*/,"")}</h3>`);else if(l.trim())out.push(`<p>${l}</p>`);}}
  if(tb)out.push(`<table>${tb.join("")}</table>`);return out.join("");}
document.getElementById("tables").innerHTML=Object.entries(D.images).map(([k,v])=>`<h3>${k}</h3><img src="${v}" alt="${k}">`).join("")+
  (Object.entries(D.tables).map(([k,v])=>`<h2>${k}</h2>`+md(v)).join("")||"<p>No tables found. Run the evaluation step first.</p>");
cmp();tl();
</script></body></html>
"""

if __name__ == "__main__":
    main()
