"""STEP 1 - Turn the BIM (IFC file) into a labelled point cloud.

Every IFC element with geometry (walls, slab, columns, beams, ceilings, door, curtain wall, ...) is triangulated
with ifcopenshell and points are sampled on its surface (area-weighted, BIM_POINTS_PER_M2 per square metre).
Each point keeps the index of the element it came from, so later steps can say "wall 3 is missing".

Output (in --out):
  bim_points.npz      xyz (N,3) metres in the BIM's own frame, label (N,) element index, normal (N,3)
  bim_elements.json   one entry per element: index, guid, ifc_type, name, area_m2, n_points, bbox
  bim_points.ply      for viewing (CloudCompare / Open3D), coloured by element

Usage: python step1_bim_to_points/s1_bim_to_points.py --ifc <file.ifc> --out <dir>
"""
import argparse
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from common.io_utils import save_json, save_ply  # noqa: E402

SKIP = {"IfcSpace", "IfcOpeningElement", "IfcSite", "IfcBuilding", "IfcBuildingStorey", "IfcAnnotation",
        "IfcGrid", "IfcVirtualElement", "IfcProject", "IfcFurnishingElement", "IfcFurniture"}


def geom_settings():
    import ifcopenshell.geom
    s = ifcopenshell.geom.settings()
    try:
        s.set("use-world-coords", True)                           # ifcopenshell 0.8
    except Exception:
        s.set(s.USE_WORLD_COORDS, True)                           # ifcopenshell 0.7
    return s


def element_mesh(settings, el):
    import ifcopenshell.geom
    shape = ifcopenshell.geom.create_shape(settings, el)
    g = shape.geometry
    v = np.asarray(g.verts, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(g.faces, dtype=np.int64).reshape(-1, 3)
    # ifcopenshell returns metres (SI) unless "convert-back-units" is set; keep a guard for millimetre exports
    return v, f


def sample_mesh(v, f, density, rng, min_points=50):
    tri = v[f]                                                     # (F,3,3)
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    total = float(area.sum())
    if total <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), 0.0
    n = max(min_points, int(round(total * density)))
    pick = rng.choice(len(f), size=n, p=area / total)
    r1, r2 = rng.random(n), rng.random(n)
    s1 = np.sqrt(r1)
    a, b, c = tri[pick, 0], tri[pick, 1], tri[pick, 2]
    pts = (1 - s1)[:, None] * a + (s1 * (1 - r2))[:, None] * b + (s1 * r2)[:, None] * c
    nrm = cr[pick] / np.maximum(np.linalg.norm(cr[pick], axis=1, keepdims=True), 1e-12)
    return pts, nrm, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ifc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--density", type=float, default=config.BIM_POINTS_PER_M2, help="points per m^2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import ifcopenshell

    f = ifcopenshell.open(a.ifc)
    print("IFC schema:", f.schema)
    settings = geom_settings()
    rng = np.random.default_rng(a.seed)
    xyz, lab, nrm, elements = [], [], [], []
    skipped = Counter()
    for el in f.by_type("IfcProduct"):
        t = el.is_a()
        if t in SKIP or not getattr(el, "Representation", None):
            continue
        try:
            v, fa = element_mesh(settings, el)
        except Exception as e:                                    # no body geometry (e.g. curtain wall container)
            skipped[f"{t} (no geometry: {type(e).__name__})"] += 1
            continue
        if len(fa) == 0:
            skipped[f"{t} (empty mesh)"] += 1
            continue
        p, n, area = sample_mesh(v, fa, a.density, rng)
        if len(p) == 0:
            continue
        idx = len(elements)
        elements.append(dict(index=idx, guid=el.GlobalId, ifc_type=t, name=el.Name or "", area_m2=round(area, 3),
                             n_points=int(len(p)), bbox_min=p.min(0).round(3).tolist(),
                             bbox_max=p.max(0).round(3).tolist()))
        xyz.append(p), nrm.append(n), lab.append(np.full(len(p), idx, np.int32))
    if not elements:
        raise SystemExit("no element geometry found in the IFC file")
    xyz, nrm, lab = np.concatenate(xyz), np.concatenate(nrm), np.concatenate(lab)
    ext = xyz.max(0) - xyz.min(0)
    if ext.max() > 500:                                           # looks like millimetres
        print(f"WARNING: extent {ext.round(1)} looks like millimetres; converting to metres")
        xyz = xyz / 1000.0
        for e in elements:
            e["bbox_min"] = (np.array(e["bbox_min"]) / 1000).round(3).tolist()
            e["bbox_max"] = (np.array(e["bbox_max"]) / 1000).round(3).tolist()
            e["area_m2"] = round(e["area_m2"] / 1e6, 3)

    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "bim_points.npz"), xyz=xyz.astype(np.float32), label=lab,
                        normal=nrm.astype(np.float32))
    save_json(os.path.join(a.out, "bim_elements.json"), dict(source=os.path.basename(a.ifc), schema=f.schema,
                                                             density_per_m2=a.density, elements=elements))
    pal = np.random.default_rng(1).random((len(elements), 3)) * 0.8 + 0.2
    save_ply(os.path.join(a.out, "bim_points.ply"), xyz, pal[lab])

    counts = Counter(e["ifc_type"] for e in elements)
    print(f"{len(elements)} elements, {len(xyz)} points, extent {ext.round(2)} m")
    for t, c in counts.most_common():
        print(f"  {t:28s} {c}")
    if skipped:
        print("skipped:", dict(skipped))


if __name__ == "__main__":
    main()
