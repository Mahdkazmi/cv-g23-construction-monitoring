"""Download the data into config.DATA (run by the notebook's "Data" cell; plain Colab Python is enough).

1. Your private Kaggle dataset (config.KAGGLE_DATASET) with the 36 standard views, poses, intrinsics, views.json,
   scan_sub100.npz and - if you added it - L3_HW_C102.ifc. Uses kagglehub (preinstalled on Colab) with the
   KAGGLE_USERNAME / KAGGLE_KEY Colab secrets.
2. If the IFC file is not in the Kaggle dataset: take it from Google Drive (config.IFC_DRIVE_PATH);
   only if it is not there either, download LivingBIM L3_C102.zip from Zenodo (CC BY 4.0, 859 MB)
   and extract only the IFC.
3. --pix4d: the Pix4D drone images (from config.KAGGLE_PIX4D_DATASET if set, else the public Pix4D zip, 1.7 GB).

Usage: python setup/get_data.py [--pix4d]
"""
import argparse
import glob
import os
import shutil
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

NEEDED = ["views.json", "poses_c2w.npy", "intrinsics.npy", "scan_sub100.npz"]


def kaggle_download(slug):
    if not slug or slug.startswith("YOUR_KAGGLE_USERNAME"):
        raise SystemExit("Set KAGGLE_DATASET in config.py (e.g. 'mahdkazmi/g23-views-std') first.")
    import kagglehub
    path = kagglehub.dataset_download(slug)
    print("kaggle dataset:", path)
    return path


def download(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    print("downloading", url)
    tmp = dst + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pix4d", action="store_true")
    a = ap.parse_args()
    D = config.DATA
    views = os.path.join(D, "views_std")
    os.makedirs(views, exist_ok=True)

    if not all(os.path.exists(os.path.join(views if n != "scan_sub100.npz" else D, n)) for n in NEEDED):
        src = kaggle_download(config.KAGGLE_DATASET)
        vj = glob.glob(os.path.join(src, "**", "views.json"), recursive=True)
        if not vj:
            raise SystemExit("views.json not found in the Kaggle dataset")
        vdir = os.path.dirname(vj[0])
        for f in os.listdir(vdir):
            p = os.path.join(vdir, f)
            if os.path.isfile(p) and (f.lower().endswith(".jpg") or f in NEEDED[:3]):
                shutil.copy2(p, os.path.join(views, f))
        for name in ("scan_sub100.npz", config.IFC_NAME, "manual_T_scan_from_bim.txt"):
            m = glob.glob(os.path.join(src, "**", name), recursive=True)
            if m:
                shutil.copy2(m[0], os.path.join(D, name))
        if not os.path.exists(os.path.join(D, "scan_sub100.npz")):
            raise SystemExit("scan_sub100.npz is not in the Kaggle dataset: add it (New Version) and run again")

    ifc = os.path.join(D, config.IFC_NAME)
    if not os.path.exists(ifc):                         # 2nd source: Google Drive (or inside this project folder)
        for p in (config.IFC_DRIVE_PATH, os.path.join(config.CODE, config.IFC_NAME)):
            if p and os.path.exists(p):
                shutil.copy2(p, ifc)
                print(f"{config.IFC_NAME} copied from {p}")
                break
    if not os.path.exists(ifc):
        print(f"{config.IFC_NAME} not in the Kaggle dataset or on Drive -> getting it from Zenodo (LivingBIM, CC BY 4.0)")
        z = download(config.LIVINGBIM_ZIP_URL, os.path.join(D, "L3_C102.zip"))
        with zipfile.ZipFile(z) as zf:
            m = [n for n in zf.namelist() if n.endswith(".ifc")]
            if not m:
                raise SystemExit("no .ifc inside L3_C102.zip")
            with zf.open(m[0]) as fi, open(ifc, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        os.remove(z)
        try:                                            # keep a copy on Drive so the next session skips Zenodo
            os.makedirs(os.path.dirname(config.IFC_DRIVE_PATH), exist_ok=True)
            shutil.copy2(ifc, config.IFC_DRIVE_PATH)
            print(f"saved a copy to {config.IFC_DRIVE_PATH}")
        except OSError:
            pass

    n_img = len([f for f in os.listdir(views) if f.lower().endswith(".jpg")])
    print(f"standard views: {n_img} images in {views}")
    print("scan:", os.path.exists(os.path.join(D, "scan_sub100.npz")), "| ifc:", os.path.exists(os.path.join(D, config.IFC_NAME)))
    if n_img != 36:
        print("WARNING: expected 36 images")

    if a.pix4d:
        pdir = os.path.join(D, "pix4d")
        if not glob.glob(os.path.join(pdir, "**", "*.[jJ][pP][gG]"), recursive=True):
            os.makedirs(pdir, exist_ok=True)
            if config.KAGGLE_PIX4D_DATASET:
                src = kaggle_download(config.KAGGLE_PIX4D_DATASET)
                for p in glob.glob(os.path.join(src, "**", "*.[jJ][pP][gG]"), recursive=True):
                    shutil.copy2(p, pdir)
            else:
                z = download(config.PIX4D_ZIP_URL, os.path.join(D, "pix4d.zip"))
                with zipfile.ZipFile(z) as zf:
                    for n in zf.namelist():
                        if n.lower().endswith(".jpg"):
                            with zf.open(n) as fi, open(os.path.join(pdir, os.path.basename(n)), "wb") as fo:
                                shutil.copyfileobj(fi, fo)
                os.remove(z)
        print("pix4d images:", len(glob.glob(os.path.join(pdir, "**", "*.[jJ][pP][gG]"), recursive=True)))


if __name__ == "__main__":
    main()
