"""Reference baseline methods for head-to-head benchmarking and ablation studies.

Implements:
  1. `naive_radial_raycast_baseline`: Standard straight-ray peak-counting from the
     scroll umbilicus across the binarized surface prediction volume (no merger
     splitting, no normal transport, no cohomology).
  2. `local_normal_ray_no_cohomology`: Stage 1 + Stage 2 edges directly WITHOUT
     Stage 3 cellular cohomology repair/pruning/witness certification (exact ablation
     isolating the contribution of the cohomology solver!).
  3. `raw_cc_same_winding_baseline`: Raw 26-connected components of m7 > 0 without
     merger-safe planarity/thickness splitting or cohomology (shows how a single
     merger bridge fuses many adjacent windings into one false same-winding component).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import ndimage


@dataclass
class BaselinePair:
    """One predicted relative or same-winding point pair in global ZYX coordinates."""

    p_u_zyx: np.ndarray
    p_v_zyx: np.ndarray
    pred_dw: int


def naive_radial_raycast_baseline(
    surface_vol: np.ndarray,
    origin_zyx: tuple[int, int, int],
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    *,
    z_stride: int = 4,
    num_angles: int = 120,
    step_voxels: float = 0.75,
    min_run_gap: float = 2.5,
    surface_threshold: float = 0.0,
) -> list[BaselinePair]:
    """Cast straight outward rays from the umbilicus across m7 > 0 and count sequential peaks.

    Every consecutive pair of foreground runs along a ray is emitted as pred_dw = +1,
    and multi-hop pairs along the same ray (i -> j) are emitted as pred_dw = j - i.
    This directly represents the standard naive ray-counting approach before merger
    splitting, spacing adaptation, or cellular cohomology.
    """
    Z, Y, X = surface_vol.shape
    oz, oy, ox = origin_zyx
    mask = surface_vol > surface_threshold
    pairs: list[BaselinePair] = []

    # Determine angular span covered by the ROI corners around the mid-z umbilicus
    mid_z = oz + 0.5 * Z
    cy, cx = umbilicus_fn(mid_z)
    corners_y = np.array([oy, oy, oy + Y - 1, oy + Y - 1], dtype=np.float64)
    corners_x = np.array([ox, ox + X - 1, ox, ox + X - 1], dtype=np.float64)
    ang = np.arctan2(corners_y - cy, corners_x - cx)
    # Check if umbilicus lies inside ROI
    if oy <= cy <= oy + Y - 1 and ox <= cx <= ox + X - 1:
        thetas = np.linspace(-np.pi, np.pi, num_angles, endpoint=False)
    else:
        # Unwrap corner angles around ROI center angle
        center_ang = float(np.arctan2(oy + 0.5 * Y - cy, ox + 0.5 * X - cx))
        diffs = (ang - center_ang + np.pi) % (2.0 * np.pi) - np.pi
        thetas = np.linspace(center_ang + float(diffs.min()), center_ang + float(diffs.max()), num_angles)

    r_min = max(5.0, float(np.min(np.hypot(corners_y - cy, corners_x - cx))) - 50.0)
    if oy <= cy <= oy + Y - 1 and ox <= cx <= ox + X - 1:
        r_min = 5.0
    r_max = float(np.max(np.hypot(corners_y - cy, corners_x - cx))) + 5.0
    rs = np.arange(r_min, r_max, step_voxels, dtype=np.float64)

    for lz in range(0, Z, max(1, z_stride)):
        gz = oz + lz
        uy, ux = umbilicus_fn(gz)
        sl = mask[lz]
        for th in thetas:
            ys = uy + rs * np.sin(th) - oy
            xs = ux + rs * np.cos(th) - ox
            in_b = (ys >= 0) & (ys < Y - 0.5) & (xs >= 0) & (xs < X - 0.5)
            if not np.any(in_b):
                continue
            iy = np.rint(ys[in_b]).astype(np.int32)
            ix = np.rint(xs[in_b]).astype(np.int32)
            r_in = rs[in_b]
            vals = sl[iy, ix]
            if not np.any(vals):
                continue
            # Extract contiguous foreground intervals along ray
            padded = np.concatenate([[False], vals, [False]])
            starts = np.flatnonzero(~padded[:-1] & padded[1:])
            ends = np.flatnonzero(padded[:-1] & ~padded[1:])
            peaks_zyx: list[np.ndarray] = []
            peaks_r: list[float] = []
            for s, e in zip(starts, ends):
                rmid = 0.5 * (r_in[s] + r_in[e - 1])
                if peaks_r and (rmid - peaks_r[-1]) < min_run_gap:
                    continue
                ymid = uy + rmid * np.sin(th)
                xmid = ux + rmid * np.cos(th)
                peaks_r.append(rmid)
                peaks_zyx.append(np.array([float(gz), float(ymid), float(xmid)], dtype=np.float64))

            # Emit adjacent (1-hop) pairs along this ray
            for i in range(len(peaks_zyx) - 1):
                pairs.append(BaselinePair(peaks_zyx[i], peaks_zyx[i + 1], 1))
    return pairs


def naive_radial_raycast_multihop(
    surface_vol: np.ndarray,
    origin_zyx: tuple[int, int, int],
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    *,
    z_stride: int = 4,
    num_angles: int = 120,
    step_voxels: float = 0.75,
    min_run_gap: float = 2.5,
    max_hop: int = 12,
    surface_threshold: float = 0.0,
) -> list[BaselinePair]:
    """Emit multi-hop (k = 1..max_hop) relative-winding pairs along naive umbilicus rays.

    Allows direct apples-to-apples multi-hop comparison against cohomowind's globally
    integrated winding potential W(v).
    """
    Z, Y, X = surface_vol.shape
    oz, oy, ox = origin_zyx
    mask = surface_vol > surface_threshold
    pairs: list[BaselinePair] = []

    mid_z = oz + 0.5 * Z
    cy, cx = umbilicus_fn(mid_z)
    corners_y = np.array([oy, oy, oy + Y - 1, oy + Y - 1], dtype=np.float64)
    corners_x = np.array([ox, ox + X - 1, ox, ox + X - 1], dtype=np.float64)
    ang = np.arctan2(corners_y - cy, corners_x - cx)
    if oy <= cy <= oy + Y - 1 and ox <= cx <= ox + X - 1:
        thetas = np.linspace(-np.pi, np.pi, num_angles, endpoint=False)
        r_min = 5.0
    else:
        center_ang = float(np.arctan2(oy + 0.5 * Y - cy, ox + 0.5 * X - cx))
        diffs = (ang - center_ang + np.pi) % (2.0 * np.pi) - np.pi
        thetas = np.linspace(center_ang + float(diffs.min()), center_ang + float(diffs.max()), num_angles)
        r_min = max(5.0, float(np.min(np.hypot(corners_y - cy, corners_x - cx))) - 50.0)
    r_max = float(np.max(np.hypot(corners_y - cy, corners_x - cx))) + 5.0
    rs = np.arange(r_min, r_max, step_voxels, dtype=np.float64)

    for lz in range(0, Z, max(1, z_stride)):
        gz = oz + lz
        uy, ux = umbilicus_fn(gz)
        sl = mask[lz]
        for th in thetas:
            ys = uy + rs * np.sin(th) - oy
            xs = ux + rs * np.cos(th) - ox
            in_b = (ys >= 0) & (ys < Y - 0.5) & (xs >= 0) & (xs < X - 0.5)
            if not np.any(in_b):
                continue
            iy = np.rint(ys[in_b]).astype(np.int32)
            ix = np.rint(xs[in_b]).astype(np.int32)
            r_in = rs[in_b]
            vals = sl[iy, ix]
            if not np.any(vals):
                continue
            padded = np.concatenate([[False], vals, [False]])
            starts = np.flatnonzero(~padded[:-1] & padded[1:])
            ends = np.flatnonzero(padded[:-1] & ~padded[1:])
            peaks_zyx: list[np.ndarray] = []
            peaks_r: list[float] = []
            for s, e in zip(starts, ends):
                rmid = 0.5 * (r_in[s] + r_in[e - 1])
                if peaks_r and (rmid - peaks_r[-1]) < min_run_gap:
                    continue
                peaks_r.append(rmid)
                peaks_zyx.append(
                    np.array([float(gz), float(uy + rmid * np.sin(th)), float(ux + rmid * np.cos(th))], dtype=np.float64)
                )
            n_pk = len(peaks_zyx)
            for i in range(n_pk):
                for j in range(i + 1, min(n_pk, i + max_hop + 1)):
                    pairs.append(BaselinePair(peaks_zyx[i], peaks_zyx[j], j - i))
    return pairs


def raw_cc_same_winding_baseline(
    surface_vol: np.ndarray,
    origin_zyx: tuple[int, int, int],
    *,
    num_sample_pairs: int = 1000,
    seed: int = 42,
    surface_threshold: float = 0.0,
) -> list[BaselinePair]:
    """Sample same-component pairs from raw 26-connected components of m7 > 0.

    Demonstrates why naive connected components without merger-splitting or
    cohomology catastrophically fail on real scroll surface predictions.
    """
    mask = surface_vol > surface_threshold
    labeled, n_cc = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=np.int8))
    if n_cc == 0:
        return []
    rng = np.random.default_rng(seed)
    counts = np.bincount(labeled.ravel())[1:]
    valid_ccs = np.flatnonzero(counts >= 50) + 1
    if len(valid_ccs) == 0:
        return []

    oz, oy, ox = origin_zyx
    origin_vec = np.array([oz, oy, ox], dtype=np.float64)
    pairs: list[BaselinePair] = []
    # Weight sampling by component size (matching uniform random foreground queries)
    weights = counts[valid_ccs - 1].astype(np.float64)
    weights /= weights.sum()
    chosen_ccs = rng.choice(valid_ccs, size=num_sample_pairs, p=weights)
    unique_c, cc_counts = np.unique(chosen_ccs, return_counts=True)
    for cc_id, n_draw in zip(unique_c, cc_counts):
        pts = np.argwhere(labeled == cc_id)
        if len(pts) < 2:
            continue
        i1 = rng.integers(0, len(pts), size=n_draw)
        i2 = rng.integers(0, len(pts), size=n_draw)
        for a, b in zip(i1, i2):
            if a == b:
                continue
            pairs.append(
                BaselinePair(
                    pts[a].astype(np.float64) + origin_vec,
                    pts[b].astype(np.float64) + origin_vec,
                    0,
                )
            )
    return pairs
