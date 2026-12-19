"""Ephemeris-based screening (CCSDS OCM), for the TraCSS IV&V test set and operator ephemerides.

Reading: an OCM carries META (object designator, useable start/stop), a CARTPV trajectory block
(time, x, y, z, vx, vy, vz in km, km/s, EME2000) and optional covariance / orbit-determination blocks
(the OD block gives OD_EPOCH).

Grid: every ephemeris is resampled onto one shared uniform time grid (default 60 s) by cubic Hermite
interpolation between its own samples (positions and velocities are both used, so the interpolation
error is ~1 m or less for LEO samples ~1 min apart). Outside its useable span an object is NaN. The grid
is stored object-major as float32 (n_objects x n_steps x 6) in a memory-mapped file, so a 27,000-object
week (~6.5 GB) never has to sit in memory; float32 keeps positions to ~0.5 m in LEO.

Sampling: the screening engine asks for states at arbitrary times; GridSampler interpolates the grid
(Hermite again) for all objects at once. Refinement of each approach uses the same interpolation in
float64 arithmetic.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

KW = re.compile(r"^\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$")


def parse_ocm(text):
    """-> (meta dict, times as datetime64[ns] array, states (n, 6) float64)."""
    meta, rows, times = {}, [], []
    block = None
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("COMMENT"):
            continue
        if s.endswith("_START") and "=" not in s:
            block = s[:-6]
            continue
        if s.endswith("_STOP") and "=" not in s:
            block = None
            continue
        m = KW.match(s)
        if m:
            k, v = m.group(1), m.group(2)
            if block == "OD":
                meta.setdefault("OD_" + k if not k.startswith("OD_") else k, v)
            elif block in ("COV", "PHYS", "PERT", "MAN", "USER"):
                meta.setdefault(f"{block}_{k}", v)
            else:
                meta.setdefault(k, v)
            continue
        if block == "TRAJ":
            parts = s.split()
            if len(parts) >= 7:
                times.append(parts[0])
                rows.append(parts[1:7])
    t = pd.to_datetime(pd.Series(times), format="ISO8601").to_numpy("datetime64[ns]") if times else np.array([], "datetime64[ns]")
    x = np.array(rows, float) if rows else np.zeros((0, 6))
    return meta, t, x


def _block(text, name):
    a = text.find(name + "_START")
    if a < 0:
        return ""
    b = text.find(name + "_STOP", a)
    return text[a + len(name) + 6: b if b >= 0 else len(text)]


def _kv(seg):
    out = {}
    for m in re.finditer(r"^\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$", seg, flags=re.M):
        out.setdefault(m.group(1), m.group(2))
    return out


def _traj_blocks(text):
    out, pos = [], 0
    while True:
        a = text.find("TRAJ_START", pos)
        if a < 0:
            return out
        b = text.find("TRAJ_STOP", a)
        b = b if b >= 0 else len(text)
        out.append(text[a + 10:b])
        pos = b + 9


def _segment(traj):
    import io
    lines = traj.splitlines()
    meta = _kv("\n".join(l for l in lines if "=" in l))
    data = "\n".join(l for l in lines if l.strip() and "=" not in l and not l.lstrip().startswith("COMMENT"))
    if not data:
        return meta, np.array([], "datetime64[ns]"), np.zeros((0, 6))
    df = pd.read_csv(io.StringIO(data), sep=r"\s+", header=None, usecols=range(7), engine="c")
    t = pd.to_datetime(df[0], format="ISO8601").to_numpy("datetime64[ns]")
    return meta, t, df.iloc[:, 1:7].to_numpy(float)


def parse_ocm_segments(text):
    """META/OD keywords and every trajectory block of an OCM as a separate segment
    [(segment meta, times, states)]. Manoeuvring ephemerides split the trajectory at each burn into
    blocks with their own useable spans; the covariance blocks are skipped."""
    meta = _kv(_block(text, "META"))
    od = _kv(_block(text, "OD"))
    if "OD_EPOCH" in od:
        meta["OD_EPOCH"] = od["OD_EPOCH"]
    return meta, [_segment(b) for b in _traj_blocks(text)]


def parse_ocm_fast(text):
    """Same result as parse_ocm for a single-block OCM (first trajectory block)."""
    meta, segs = parse_ocm_segments(text)
    if not segs:
        return meta, np.array([], "datetime64[ns]"), np.zeros((0, 6))
    m, t, x = segs[0]
    meta = dict(meta, **m)
    return meta, t, x


def _ts(s):
    return pd.Timestamp(s).to_datetime64() if s else None


def hermite(t, t0, t1, p0, v0, p1, v1):
    """Cubic Hermite on [t0, t1] (seconds); p (km), v (km/s). Broadcasts over leading axes."""
    h = (t1 - t0)
    s = (t - t0) / h
    s2, s3 = s * s, s * s * s
    h00, h10, h01, h11 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s, -2 * s3 + 3 * s2, s3 - s2
    p = h00[..., None] * p0 + (h10 * h)[..., None] * v0 + h01[..., None] * p1 + (h11 * h)[..., None] * v1
    d00, d10, d01, d11 = (6 * s2 - 6 * s) / h, 3 * s2 - 4 * s + 1, (-6 * s2 + 6 * s) / h, 3 * s2 - 2 * s
    v = d00[..., None] * p0 + d10[..., None] * v0 + d01[..., None] * p1 + d11[..., None] * v1
    return p, v


def resample(t, x, grid_s, t_ref, lo=None, hi=None):
    """Resample one ephemeris (times datetime64, states (n,6)) onto grid seconds since t_ref.
    Grid points outside [lo, hi] (useable span) or outside the samples are NaN."""
    ts = (t - np.datetime64(t_ref)).astype("timedelta64[ns]").astype(np.int64) / 1e9
    order = np.argsort(ts)
    ts, x = ts[order], x[order]
    keep = np.r_[True, np.diff(ts) > 0]
    ts, x = ts[keep], x[keep]
    out = np.full((len(grid_s), 6), np.nan)
    if len(ts) < 2:
        return out
    a = max(ts[0], (np.datetime64(lo) - np.datetime64(t_ref)).astype("timedelta64[ns]").astype(np.int64) / 1e9) if lo is not None else ts[0]
    b = min(ts[-1], (np.datetime64(hi) - np.datetime64(t_ref)).astype("timedelta64[ns]").astype(np.int64) / 1e9) if hi is not None else ts[-1]
    m = (grid_s >= a) & (grid_s <= b)
    if not m.any():
        return out
    g = grid_s[m]
    k = np.clip(np.searchsorted(ts, g, side="right") - 1, 0, len(ts) - 2)
    p, v = hermite(g, ts[k], ts[k + 1], x[k, :3], x[k, 3:], x[k + 1, :3], x[k + 1, 3:])
    out[m, :3], out[m, 3:] = p, v
    return out


class GridStore:
    """Object-major float32 memmap (n_objects, n_steps, 6) + JSON index."""

    def __init__(self, root, t_ref, dt_s, n_steps, n_max):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.t_ref, self.dt_s, self.n_steps, self.n_max = pd.Timestamp(t_ref), float(dt_s), int(n_steps), int(n_max)
        self.data = np.lib.format.open_memmap(self.root / "grid.npy", mode="w+", dtype=np.float32,
                                              shape=(self.n_max, self.n_steps, 6))
        self.objects = []

    @property
    def grid_s(self):
        return np.arange(self.n_steps) * self.dt_s

    def add(self, meta, t, x, file):
        k = len(self.objects)
        if k >= self.n_max:
            raise RuntimeError("grid store full")
        g = resample(t, x, self.grid_s, self.t_ref, _ts(meta.get("USEABLE_START_TIME")), _ts(meta.get("USEABLE_STOP_TIME")))
        self.data[k] = g.astype(np.float32)
        self.objects.append(dict(k=k, file=file, designator=str(meta.get("OBJECT_DESIGNATOR", "")).strip(),
                                 name=meta.get("OBJECT_NAME", ""), od_epoch=meta.get("OD_EPOCH") or meta.get("OD_OD_EPOCH"),
                                 useable=[meta.get("USEABLE_START_TIME"), meta.get("USEABLE_STOP_TIME")],
                                 frame=meta.get("TRAJ_REF_FRAME"), valid_steps=int(np.isfinite(g[:, 0]).sum())))
        return k

    def add_segments(self, meta, segments, file):
        """Several trajectory blocks of one ephemeris: each resampled within its own useable span;
        where spans overlap (a burn), the later block takes over from its start."""
        k = len(self.objects)
        if k >= self.n_max:
            raise RuntimeError("grid store full")
        g = np.full((self.n_steps, 6), np.nan)
        spans = []
        for m, t, x in segments:
            if len(t) < 2:
                continue
            lo, hi = _ts(m.get("USEABLE_START_TIME")) or t.min(), _ts(m.get("USEABLE_STOP_TIME")) or t.max()
            gs = resample(t, x, self.grid_s, self.t_ref, lo, hi)
            ok = np.isfinite(gs[:, 0])
            g[ok] = gs[ok]
            spans.append([str(lo), str(hi)])
        self.data[k] = g.astype(np.float32)
        self.objects.append(dict(k=k, file=file, designator=str(meta.get("OBJECT_DESIGNATOR", "")).strip(),
                                 name=meta.get("OBJECT_NAME", ""), od_epoch=meta.get("OD_EPOCH"),
                                 useable=spans, segments=len(spans), valid_steps=int(np.isfinite(g[:, 0]).sum())))
        return k

    def close(self):
        self.data.flush()
        (self.root / "index.json").write_text(json.dumps(dict(t_ref=str(self.t_ref), dt_s=self.dt_s, n_steps=self.n_steps,
                                                              n=len(self.objects), objects=self.objects)))


class GridSampler:
    """States of every object at arbitrary times (seconds since t_ref) by Hermite on the stored grid."""

    def __init__(self, root, select=None):
        self.root = Path(root)
        idx = json.loads((self.root / "index.json").read_text())
        self.t_ref, self.dt_s, self.n_steps = pd.Timestamp(idx["t_ref"]), idx["dt_s"], idx["n_steps"]
        self.objects = idx["objects"]
        self.data = np.load(self.root / "grid.npy", mmap_mode="r")
        self.sel = np.arange(idx["n"]) if select is None else np.asarray(select, int)

    def __len__(self):
        return len(self.sel)

    def states(self, t_s):
        """t_s: (m,) seconds -> r (n, m, 3), v (n, m, 3) float64 (NaN where unavailable)."""
        t_s = np.asarray(t_s, float)
        k = np.clip(np.floor(t_s / self.dt_s).astype(int), 0, self.n_steps - 2)
        lo, hi = k.min(), k.max() + 2
        blk = np.asarray(self.data[self.sel, lo:hi], dtype=np.float64)         # (n, w, 6)
        kk = k - lo
        a, b = blk[:, kk], blk[:, kk + 1]                                       # (n, m, 6)
        t0 = (k * self.dt_s)[None, :]
        p, v = hermite(np.broadcast_to(t_s, a.shape[:2]), t0, t0 + self.dt_s, a[..., :3], a[..., 3:], b[..., :3], b[..., 3:])
        return p, v

    def state_one(self, j, t_s):
        """State of selected object j at a scalar time (float64)."""
        k = int(np.clip(np.floor(t_s / self.dt_s), 0, self.n_steps - 2))
        a = np.asarray(self.data[self.sel[j], k], np.float64)
        b = np.asarray(self.data[self.sel[j], k + 1], np.float64)
        p, v = hermite(np.array(t_s), k * self.dt_s, (k + 1) * self.dt_s, a[:3], a[3:], b[:3], b[3:])
        return p, v


def write_ocm(designator, times, states, useable=None, name="TEST", od_epoch=None):
    """Minimal OCM (for tests and for exporting our own ephemerides)."""
    t = pd.DatetimeIndex(times)
    us = useable or (t[0], t[-1])
    L = ["CCSDS_OCM_VERS = 502.0-B-3", "META_START", f"OBJECT_NAME = {name}", f"OBJECT_DESIGNATOR = {designator}",
         "TIME_SYSTEM = UTC", f"START_TIME = {t[0]:%Y-%m-%dT%H:%M:%S.%f}", f"STOP_TIME = {t[-1]:%Y-%m-%dT%H:%M:%S.%f}",
         "META_STOP", "TRAJ_START", "TRAJ_REF_FRAME = EME2000",
         f"USEABLE_START_TIME = {pd.Timestamp(us[0]):%Y-%m-%dT%H:%M:%S.%f}",
         f"USEABLE_STOP_TIME = {pd.Timestamp(us[1]):%Y-%m-%dT%H:%M:%S.%f}", "TRAJ_TYPE = CARTPV"]
    for ti, s in zip(t, states):
        L.append(f"{ti:%Y-%m-%dT%H:%M:%S.%f} " + " ".join(f"{x:.10f}" for x in s))
    L.append("TRAJ_STOP")
    if od_epoch is not None:
        L += ["OD_START", f"OD_EPOCH = {pd.Timestamp(od_epoch):%Y-%m-%dT%H:%M:%S.%f}", "OD_STOP"]
    return "\n".join(L) + "\n"
