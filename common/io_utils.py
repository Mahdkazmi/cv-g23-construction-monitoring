"""Small file helpers shared by all steps (no Open3D needed, so they also work on a plain CPU Python).

PLY: binary little-endian writer for xyz (+ rgb) and a reader that understands what Open3D, CloudCompare
and RAP write (binary or ascii, float/double/uchar/int properties).
"""
import json
import os

import numpy as np

_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def save_ply(path, xyz, rgb=None):
    """xyz (N,3) metres; rgb (N,3) in [0,1] floats or 0..255 uint8."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if rgb is not None:
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8:
            rgb = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.empty(len(xyz), dtype=fields)
    arr["x"], arr["y"], arr["z"] = xyz.T
    if rgb is not None:
        arr["red"], arr["green"], arr["blue"] = rgb.reshape(-1, 3).T
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}"]
    header += [f"property {'float' if t == '<f4' else 'uchar'} {n}" for n, t in fields]
    header += ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        f.write(arr.tobytes())


def load_ply(path, with_colors=False):
    """Return xyz (N,3) float64, and rgb (N,3) float in [0,1] (or None) if with_colors."""
    with open(path, "rb") as f:
        fmt, n, props, in_vertex = None, 0, [], False
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element"):
                _, name, cnt = line.split()
                in_vertex = name == "vertex"
                if in_vertex:
                    n = int(cnt)
            elif line.startswith("property") and in_vertex:
                parts = line.split()
                if parts[1] == "list":
                    raise ValueError("list properties in the vertex element are not supported")
                props.append((parts[2], _PLY_TYPES[parts[1]]))
            elif line == "end_header":
                break
        if fmt == "ascii":
            data = np.loadtxt(f, max_rows=n, ndmin=2)
            cols = {name: data[:, i] for i, (name, _) in enumerate(props)}
        else:
            end = "<" if fmt == "binary_little_endian" else ">"
            dt = np.dtype([(name, end + t) for name, t in props])
            arr = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
            cols = {name: arr[name] for name, _ in props}
    xyz = np.stack([cols["x"], cols["y"], cols["z"]], 1).astype(np.float64)
    if not with_colors:
        return xyz
    rgb = None
    if all(k in cols for k in ("red", "green", "blue")):
        rgb = np.stack([cols["red"], cols["green"], cols["blue"]], 1).astype(np.float64)
        rgb = rgb / 255.0 if rgb.max() > 1.0 else rgb
    return xyz, rgb


def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def load_recon(pred_dir):
    """Load a reconstruction folder written by step 3 (AMB3R / DA3) or step 8 (fused).

    Returns dict with xyz (N,3), rgb (N,3) in [0,1], conf (N,) (ones if unknown), poses_c2w (T,4,4),
    and pix (N,) the flat pixel index (T*H*W) of each point when the folder has raw.npz with world_points.
    """
    poses = np.load(os.path.join(pred_dir, "poses_c2w.npy")).astype(np.float64)
    raw = os.path.join(pred_dir, "raw.npz")
    if os.path.exists(raw):
        r = np.load(raw)
        if "world_points" in r:
            wp = r["world_points"].astype(np.float64)
            xyz = wp.reshape(-1, 3)
            conf = r["conf"].reshape(-1).astype(np.float64) if "conf" in r else np.ones(len(xyz))
            rgb = r["colors"].reshape(-1, 3).astype(np.float64) if "colors" in r else np.full_like(xyz, 0.6)
            keep = np.isfinite(xyz).all(1)
            if "valid" in r:
                keep &= r["valid"].reshape(-1).astype(bool)
            pix = np.flatnonzero(keep)
            return dict(xyz=xyz[keep], rgb=rgb[keep], conf=conf[keep], poses_c2w=poses, pix=pix,
                        image_shape=wp.shape[:3])
    xyz, rgb = load_ply(os.path.join(pred_dir, "points.ply"), with_colors=True)
    keep = np.isfinite(xyz).all(1)
    rgb = rgb if rgb is not None else np.full_like(xyz, 0.6)
    return dict(xyz=xyz[keep], rgb=rgb[keep], conf=np.ones(keep.sum()), poses_c2w=poses,
                pix=np.flatnonzero(keep), image_shape=None)


def find_file(root, name):
    """First file called `name` anywhere under root (or None)."""
    for d, _, files in os.walk(root):
        if name in files:
            return os.path.join(d, name)
    return None
