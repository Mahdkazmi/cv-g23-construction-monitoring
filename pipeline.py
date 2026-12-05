"""The whole pipeline in one place: the notebooks only call these functions.

Every function skips work that is already finished (its output file exists), so after a Colab disconnect you just
run the same cell again and it continues where it stopped.

Methods compared (README, "What is baseline and what is improved"):
  baseline         AMB3R on the raw images -> RAP -> rigid ICP -> element status          (the papers, reproduced)
  improved         enhance images -> AMB3R + DA3 fusion -> confidence/outlier filter -> BIM-guided scale -> RAP
                   -> structural similarity ICP -> crop to BIM box -> element status        (our fix)
  abl_no_enhance   improved without image enhancement           } ablations: each one removes one part
  abl_no_fusion    improved without DA3 fusion                   } of the improved method
  abl_no_filter    improved without confidence/outlier filter    }
  abl_no_bimscale  improved without BIM-guided scale (rigid RAP + rigid ICP, as the baseline)
  oracle           AMB3R raw, aligned with the TRUE camera poses (upper bound for registration; not a method)
"""
import json
import os
import shutil
import subprocess
import sys
import time

import config

CODE = config.CODE
PY = os.path.join(config.WORK, "venv", "bin", "python")
VIEWS_STD = os.path.join(config.DATA, "views_std")
STRESS = os.path.join(config.DATA, "stress")
SCAN = os.path.join(config.DATA, "scan_sub100.npz")
IFC = os.path.join(config.DATA, config.IFC_NAME)
BIM1 = os.path.join(config.OUT_ROOT, "bim", "step1_points")
BIM2 = os.path.join(config.OUT_ROOT, "bim", "step2_scan_frame")
ELEMENTS = os.path.join(BIM1, "bim_elements.json")

METHODS = {
    #                images     models            fuse   filter  bim_scale+sim3
    "baseline":        dict(img="raw", da3=False, fuse=False, filt=False, bim=False, crop=False),
    "improved":        dict(img="enh", da3=True, fuse=True, filt=True, bim=True, crop=True),
    "abl_no_enhance":  dict(img="raw", da3=True, fuse=True, filt=True, bim=True, crop=True),
    "abl_no_fusion":   dict(img="enh", da3=False, fuse=False, filt=True, bim=True, crop=True),
    "abl_no_filter":   dict(img="enh", da3=True, fuse=True, filt=False, bim=True, crop=True),
    "abl_no_bimscale": dict(img="enh", da3=True, fuse=True, filt=True, bim=False, crop=True),
    "oracle":          dict(img="raw", da3=False, fuse=False, filt=False, bim=False, crop=False, gt_poses=True),
}


def sh(args, log=None, cwd=None, check=True):
    """Run a command; print the last lines on failure."""
    t = time.time()
    r = subprocess.run([str(x) for x in args], capture_output=True, text=True, cwd=cwd)
    if log:
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "a") as f:
            f.write("$ " + " ".join(map(str, args)) + "\n" + r.stdout + "\n" + r.stderr + "\n")
    if r.returncode != 0 and check:
        raise RuntimeError(f"FAILED ({round(time.time() - t)} s): {' '.join(map(str, args[:3]))} ...\n"
                           f"{r.stdout[-1500:]}\n{r.stderr[-2500:]}")
    return r


def done(path):
    return os.path.exists(path)


def views_dir(split):
    return VIEWS_STD if split == "std" else os.path.join(STRESS, split)


# ----------------------------------------------------------------------------------------- shared, once
def prepare_bim():
    """Steps 1 + 2 + the laser-scan reference status (CPU, ~2-5 min, once)."""
    if not done(os.path.join(BIM1, "bim_points.npz")):
        print(sh([PY, f"{CODE}/step1_bim_to_points/s1_bim_to_points.py", "--ifc", IFC, "--out", BIM1]).stdout[-1500:])
    if not done(os.path.join(BIM2, "bim_scan_frame.npz")):
        manual = os.path.join(config.DATA, "manual_T_scan_from_bim.txt")
        extra = ["--manual", manual] if os.path.exists(manual) else []
        print(sh([PY, f"{CODE}/step2_align_bim_to_scan/s2_align_bim_to_scan.py", "--bim", BIM1, "--scan", SCAN,
                  "--out", BIM2] + extra).stdout[-2500:])
    ref = config.out("reference_scan", "std")
    if not done(os.path.join(ref, "summary.json")):
        print(sh([PY, f"{CODE}/step5_element_status/s5_element_status.py", "--source", "scan", "--bim", BIM2,
                  "--elements", ELEMENTS, "--views", VIEWS_STD, "--scan", SCAN, "--out", ref]).stdout[-1500:])


def make_stress_splits():
    """Step 6: the 14 hard versions of the standard views (CPU, ~1 min, deterministic)."""
    if not done(os.path.join(STRESS, "stress_manifest.json")):
        print(sh([PY, f"{CODE}/step6_stress_tests/s6a_make_stress_splits.py", VIEWS_STD, STRESS]).stdout[-2000:])


# ----------------------------------------------------------------------------------------- per split
def images_for(split, variant):
    src = views_dir(split)
    if variant == "raw":
        return src
    dst = os.path.join(config.DATA, "enhanced", split)
    if not done(os.path.join(dst, "views.json")):
        sh([PY, f"{CODE}/step8_improved/s8a_enhance_images.py", "--images", src, "--out", dst])
    return dst


def recon(split, variant, model):
    """Step 3 on one split: AMB3R or DA3 on raw or enhanced images (GPU). Returns the output folder."""
    out = config.out("recon", f"{model}_{variant}", split)
    if done(os.path.join(out, "meta.json")):
        return out
    imgs = images_for(split, variant)
    log = os.path.join(out, "log.txt")
    if model == "amb3r":
        sh([PY, f"{CODE}/step3_reconstruction/s3a_run_amb3r.py", "--amb3r_root", os.path.join(config.WORK, "amb3r"),
            "--images", imgs, "--out", out], log=log)
    else:
        sh([PY, f"{CODE}/step3_reconstruction/s3b_run_da3.py", "--images", imgs, "--out", out,
            "--model", config.DA3_MODEL], log=log)
    return out


def recon_eval(recon_dir, split):
    """Step 9a: camera / cloud accuracy of a reconstruction vs the laser scan (up to similarity and metric)."""
    out = os.path.join(recon_dir, "eval")
    if not done(os.path.join(out, "metrics.json")):
        sh([PY, f"{CODE}/step9_evaluation/s9a_eval_reconstruction.py", "--pred", recon_dir, "--gt", views_dir(split),
            "--scan", SCAN, "--out", out], log=os.path.join(recon_dir, "log.txt"))
    return out


def run_method(method, split, gpu=True):
    """Full chain for one method on one split. Returns the run folder."""
    m = METHODS[method]
    run = config.out("runs", method, split)
    log = os.path.join(run, "log.txt")
    if done(os.path.join(run, "sim", "status_metrics.json")):
        return run
    t = time.time()
    amb = recon(split, m["img"], "amb3r")
    recon_eval(amb, split)
    pred = amb
    if m["fuse"] or m["filt"]:
        pred = os.path.join(run, "fused")
        if not done(os.path.join(pred, "meta.json")):
            args = [PY, f"{CODE}/step8_improved/s8b_fuse_and_filter.py", "--amb3r", amb,
                    "--images", images_for(split, m["img"]), "--out", pred]
            if m["fuse"]:
                args += ["--da3", recon(split, m["img"], "da3")]
            else:
                args += ["--no_fusion"]
            if not m["filt"]:
                args += ["--no_filter"]
            sh(args, log=log)
    reg = os.path.join(run, "reg")
    if not done(os.path.join(reg, "aligned.npz")):
        args = [PY, f"{CODE}/step4_registration/s4_register_to_bim.py", "--pred", pred, "--bim", BIM2,
                "--elements", ELEMENTS, "--out", reg, "--views", views_dir(split), "--gt_views", views_dir(split),
                "--rap_root", os.path.join(config.WORK, "RAP"), "--python", PY]
        if m.get("gt_poses"):
            args += ["--method", "gt_poses", "--refine", "none"]
        elif m["bim"]:
            args += ["--bim_scale", "--refine", "sim3"]
        else:
            args += ["--refine", "rigid"]
        if m["crop"]:
            args += ["--crop"]
        sh(args, log=log)
    status = os.path.join(run, "status")
    if not done(os.path.join(status, "summary.json")):
        sh([PY, f"{CODE}/step5_element_status/s5_element_status.py", "--aligned", reg, "--bim", BIM2,
            "--elements", ELEMENTS, "--views", views_dir(split), "--scan", SCAN, "--out", status], log=log)
    sim = os.path.join(run, "sim")
    sh([PY, f"{CODE}/step7_simulate_progress/s7_simulate_progress.py", "--aligned", reg, "--bim", BIM2,
        "--elements", ELEMENTS, "--views", views_dir(split), "--scan", SCAN, "--out", sim,
        "--vis_cache", os.path.join(status, "visibility.npy")], log=log)
    print(f"  {method:16s} {split:18s} done in {round(time.time() - t)} s")
    return run


def run_many(methods, splits):
    """Run every (method, split); a failure is reported and the loop goes on."""
    failed = []
    for split in splits:
        for method in methods:
            try:
                run_method(method, split)
            except Exception as e:                      # keep going: one bad split must not stop the rest
                failed.append((method, split))
                msg = str(e)
                print(f"  {method:16s} {split:18s} FAILED: {msg[:300]}\n   ...\n{msg[-1200:]}")
    print("failed:", failed if failed else "none")
    return failed


def collect():
    """Step 9c: all tables and plots into OUT_ROOT/results."""
    print(sh([PY, f"{CODE}/step9_evaluation/s9c_collect_results.py", "--out_root", config.OUT_ROOT,
              "--scan", SCAN]).stdout[-6000:])


def tune_thresholds(method="baseline", split="std"):
    """Step 9d: choose status thresholds on the TUNING elements (even ids) of one run; writes the json all steps use."""
    run = config.out("runs", method, split)
    print(sh([PY, f"{CODE}/step9_evaluation/s9d_tune_thresholds.py", "--aligned", os.path.join(run, "reg"),
              "--bim", BIM2, "--elements", ELEMENTS, "--views", views_dir(split), "--scan", SCAN,
              "--vis_cache", os.path.join(run, "status", "visibility.npy"),
              "--out", config.OUT_ROOT]).stdout[-3000:])


def clear_status_results():
    """After tuning: delete status/sim results (not reconstructions/registrations) so they are recomputed."""
    root = os.path.join(config.OUT_ROOT, "runs")
    n = 0
    for method in os.listdir(root) if os.path.isdir(root) else []:
        for split in os.listdir(os.path.join(root, method)):
            for sub in ("status", "sim"):
                p = os.path.join(root, method, split, sub)
                if os.path.isdir(p):
                    shutil.rmtree(p)
                    n += 1
    print(f"removed {n} status/sim folders; run run_many(...) again (fast, CPU only)")


def reset_registration():
    """After the registration fix: keep the old (RAP-only) tables as evidence, then delete reg/status/sim of every
    run except the oracle, and the thresholds tuned on the broken baseline. 3D reconstructions are kept."""
    old = os.path.join(config.OUT_ROOT, "results")
    if os.path.isdir(old) and not os.path.isdir(old + "_rap_only"):
        shutil.move(old, old + "_rap_only")
        print("old tables kept in", old + "_rap_only")
    th = os.path.join(config.OUT_ROOT, "tuned_status_thresholds.json")
    if os.path.exists(th):
        os.remove(th)
    root = os.path.join(config.OUT_ROOT, "runs")
    n = 0
    for method in os.listdir(root) if os.path.isdir(root) else []:
        for split in os.listdir(os.path.join(root, method)):
            subs = ("status", "sim") if method == "oracle" else ("reg", "status", "sim")
            for sub in subs:
                p = os.path.join(root, method, split, sub)
                if os.path.isdir(p):
                    shutil.rmtree(p)
                    n += 1
    print(f"removed {n} reg/status/sim folders; 3D reconstructions and fused clouds are kept")


# ----------------------------------------------------------------------------------------- Pix4D drone demo
def pix4d(n_images=24):
    """Real drone images (no BIM, no ground truth): baseline vs improved reconstruction, for the demo/slides."""
    src = os.path.join(config.DATA, "pix4d_views")
    if not done(os.path.join(src, "selection.json")):
        sh([PY, f"{CODE}/step0_data_prep/s0e_prepare_pix4d.py", "--src", os.path.join(config.DATA, "pix4d"),
            "--out", src, "--n", n_images])
    out = config.out("pix4d")
    res = {}
    for name, variant in (("baseline", "raw"), ("improved", "enh")):
        d = os.path.join(out, name)
        imgs = src if variant == "raw" else os.path.join(config.DATA, "pix4d_enh")
        if variant == "enh" and not done(os.path.join(imgs, "selection.json")):
            sh([PY, f"{CODE}/step8_improved/s8a_enhance_images.py", "--images", src, "--out", imgs])
        amb = os.path.join(out, f"amb3r_{variant}")
        if not done(os.path.join(amb, "meta.json")):
            sh([PY, f"{CODE}/step3_reconstruction/s3a_run_amb3r.py", "--amb3r_root",
                os.path.join(config.WORK, "amb3r"), "--images", imgs, "--out", amb], log=os.path.join(out, "log.txt"))
        if name == "improved":
            da3 = os.path.join(out, "da3_enh")
            if not done(os.path.join(da3, "meta.json")):
                sh([PY, f"{CODE}/step3_reconstruction/s3b_run_da3.py", "--images", imgs, "--out", da3,
                    "--model", config.DA3_MODEL], log=os.path.join(out, "log.txt"))
            if not done(os.path.join(d, "meta.json")):
                sh([PY, f"{CODE}/step8_improved/s8b_fuse_and_filter.py", "--amb3r", amb, "--da3", da3,
                    "--images", imgs, "--out", d], log=os.path.join(out, "log.txt"))
        else:
            if not done(os.path.join(d, "points.ply")):
                os.makedirs(d, exist_ok=True)
                shutil.copy2(os.path.join(amb, "points.ply"), os.path.join(d, "points.ply"))
                shutil.copy2(os.path.join(amb, "meta.json"), os.path.join(d, "meta.json"))
        res[name] = json.load(open(os.path.join(d, "meta.json")))
    sh([PY, f"{CODE}/step10_demo/render_views.py", "--pix4d", out], check=False)
    print(json.dumps({k: {kk: v.get(kk) for kk in ("n_images", "inference_seconds", "scene_extent_m")}
                      for k, v in res.items()}, indent=1))
