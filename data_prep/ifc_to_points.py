"""Sample an IFC (BIM) model into a labelled point cloud: every point knows which BIM element it came from.

Geometry comes from IfcOpenShell (triangulated, world coordinates, metres). Points are sampled uniformly
on each element's surface (area-weighted triangles) at a target density.

Outputs
  <out>.npz   xyz (N,3) float64 in IFC coordinates (metres), elem (N,) int element index,
              mesh_verts (V,3), mesh_faces (F,3), mesh_elem (F,) -- the triangles, for ray-cast visibility
  <out>.json  per element: index, GlobalId, IFC class, name, surface area (m2), point count, bbox

Usage: python data_prep/ifc_to_points.py data/L3_C102/L3_HW_C102.ifc data/derived/bim_points --spacing 0.02
"""
import argparse
import json

import ifcopenshell
import ifcopenshell.geom
import numpy as np


def sample_mesh(verts, faces, spacing, rng):
    tri = verts[faces]                                               # (F,3,3)
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    total = areas.sum()
    n = max(1, int(round(total / spacing ** 2)))
    pick = rng.choice(len(tri), size=n, p=areas / total)
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w0, w1, w2 = 1 - s, s * (1 - r2), s * r2
    t = tri[pick]
    return w0[:, None] * t[:, 0] + w1[:, None] * t[:, 1] + w2[:, None] * t[:, 2], float(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ifc")
    ap.add_argument("out", help="output path without extension")
    ap.add_argument("--spacing", type=float, default=0.02, help="target mean point spacing (m)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    f = ifcopenshell.open(a.ifc)
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    it = ifcopenshell.geom.iterator(settings, f)
    pts, labels, elements = [], [], []
    mv, mf, me, nv = [], [], [], 0
    if not it.initialize():
        raise SystemExit("IfcOpenShell could not triangulate any element")
    while True:
        shape = it.get()
        e = f.by_id(shape.id)
        v = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
        fc = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
        if len(fc):
            p, area = sample_mesh(v, fc, a.spacing, rng)
            idx = len(elements)
            elements.append(dict(index=idx, guid=e.GlobalId, ifc_class=e.is_a(), name=e.Name or "",
                                 area_m2=round(area, 4), n_points=int(len(p)),
                                 bbox_min=v.min(0).round(4).tolist(), bbox_max=v.max(0).round(4).tolist()))
            pts.append(p)
            mv.append(v); mf.append(fc + nv); me.append(np.full(len(fc), idx, dtype=np.int32)); nv += len(v)
            labels.append(np.full(len(p), idx, dtype=np.int32))
        if not it.next():
            break
    xyz = np.concatenate(pts)
    np.savez_compressed(a.out + ".npz", xyz=xyz, elem=np.concatenate(labels), mesh_verts=np.concatenate(mv),
                        mesh_faces=np.concatenate(mf), mesh_elem=np.concatenate(me))
    json.dump(dict(source=a.ifc, spacing_m=a.spacing, n_points=int(len(xyz)), elements=elements),
              open(a.out + ".json", "w"), indent=1)
    by = {}
    for el in elements:
        by.setdefault(el["ifc_class"], [0, 0.0, 0])
        by[el["ifc_class"]][0] += 1; by[el["ifc_class"]][1] += el["area_m2"]; by[el["ifc_class"]][2] += el["n_points"]
    for k, (n, ar, npt) in sorted(by.items()):
        print(f"{k:26s} {n:3d} elements {ar:8.1f} m2 {npt:9d} pts")
    print(f"total {len(elements)} elements, {len(xyz)} points -> {a.out}.npz / .json")


if __name__ == "__main__":
    main()
