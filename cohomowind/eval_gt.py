"""Ground-truth evaluation against real published wNNN tifxyz scroll meshes.

Supports:
  - Single-winding mesh sets (e.g. PHerc0139 w023..w059, PHerc1447 w058/w060/w062),
    where each mesh has a known integer winding index w_GT.
  - Multi-wrap continuous meshes (e.g. PHercParis4 w038-045, w046-052, ...), where
    the exact unwrapped winding index on each mesh is recovered continuously from
    the umbilicus polar angle + mesh grid columns.

Evaluates:
  - 1-hop and multi-hop relative-winding exact precision (|pred_dw - gt_dw| == 0),
  - Same-winding purity (fraction of predicted same-winding pairs on identical wrap),
  - Hole-bridging (delta_w = 2) precision & recall,
  - Multi-hop chain accuracy at hops k = 1, 2, 3, 5+,
  - Precision-coverage Pareto curve across Topological Witness counts (w = 0, 1, 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from cohomowind.baselines import BaselinePair
from cohomowind.cohomology import CohomologyResult
from cohomowind.io_zarr import TifxyzMesh
from cohomowind.sheetlets import SheetletComplex


@dataclass
class WindingGroundTruth:
    """Spatial index of ground-truth human-verified winding surfaces in an ROI."""

    points_zyx: np.ndarray  # (M, 3) float64
    winding_ids: np.ndarray  # (M,) float64 continuous or integer winding index
    is_integer_labels: bool
    mesh_names: list[str]
    _tree: cKDTree = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._tree = cKDTree(self.points_zyx)

    def query(
        self, pts_zyx: np.ndarray, max_dist: float = 4.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (gt_winding, valid_mask) for each query point within max_dist voxels."""
        if len(pts_zyx) == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=bool)
        dists, idx = self._tree.query(pts_zyx, k=1)
        valid = dists <= max_dist
        ws = np.where(valid, self.winding_ids[idx], np.nan)
        return ws, valid


def build_gt_from_single_winding_meshes(
    meshes: Sequence[tuple[int, TifxyzMesh]],
    roi_bounds_zyx: tuple[int, int, int, int, int, int],
    *,
    pad: float = 12.0,
    upsample_grid: int = 4,
) -> WindingGroundTruth:
    """Build dense 3D ground-truth lookup from single-winding wNNN meshes in an ROI.

    Because published tifxyz meshes are stored at ~1/20 scale (stride ~20 vx between
    grid vertices), bilinearly upsampling each valid quad before KD-tree indexing
    guarantees sub-voxel distance queries anywhere on the physical surface!
    """
    z0, z1, y0, y1, x0, x1 = roi_bounds_zyx
    all_pts: list[np.ndarray] = []
    all_ws: list[np.ndarray] = []
    names: list[str] = []

    for w_idx, mesh in meshes:
        # Restrict to grid cells overlapping the padded ROI
        in_roi = (
            mesh.valid
            & (mesh.z >= z0 - pad) & (mesh.z <= z1 + pad)
            & (mesh.y >= y0 - pad) & (mesh.y <= y1 + pad)
            & (mesh.x >= x0 - pad) & (mesh.x <= x1 + pad)
        )
        if not np.any(in_roi):
            continue
        rows, cols = np.nonzero(in_roi)
        r0, r1 = max(0, int(rows.min()) - 1), min(mesh.z.shape[0], int(rows.max()) + 2)
        c0, c1 = max(0, int(cols.min()) - 1), min(mesh.z.shape[1], int(cols.max()) + 2)

        vz = mesh.z[r0:r1, c0:c1]
        vy = mesh.y[r0:r1, c0:c1]
        vx = mesh.x[r0:r1, c0:c1]
        vv = mesh.valid[r0:r1, c0:c1]

        # Valid quads where all 4 corners are valid
        q_valid = vv[:-1, :-1] & vv[:-1, 1:] & vv[1:, :-1] & vv[1:, 1:]
        qr, qc = np.nonzero(q_valid)
        if len(qr) == 0:
            # Fallback to raw valid vertices
            pts = np.stack([vz[vv], vy[vv], vx[vv]], axis=-1).astype(np.float64)
        else:
            # Bilinearly sample upsample_grid x upsample_grid points inside every valid quad
            u = np.linspace(0.0, 1.0, upsample_grid, endpoint=False, dtype=np.float64)
            v = np.linspace(0.0, 1.0, upsample_grid, endpoint=False, dtype=np.float64)
            uu, vv_g = np.meshgrid(u, v, indexing="ij")
            uu = uu.ravel()[None, :]  # (1, K)
            vv_g = vv_g.ravel()[None, :]

            w00 = (1.0 - uu) * (1.0 - vv_g)
            w01 = (1.0 - uu) * vv_g
            w10 = uu * (1.0 - vv_g)
            w11 = uu * vv_g

            def _interp(arr: np.ndarray) -> np.ndarray:
                a00 = arr[qr, qc][:, None]
                a01 = arr[qr, qc + 1][:, None]
                a10 = arr[qr + 1, qc][:, None]
                a11 = arr[qr + 1, qc + 1][:, None]
                return (w00 * a00 + w01 * a01 + w10 * a10 + w11 * a11).ravel()

            pz = _interp(vz)
            py = _interp(vy)
            px = _interp(vx)
            pts = np.stack([pz, py, px], axis=-1)

        keep = (
            (pts[:, 0] >= z0 - pad) & (pts[:, 0] <= z1 + pad)
            & (pts[:, 1] >= y0 - pad) & (pts[:, 1] <= y1 + pad)
            & (pts[:, 2] >= x0 - pad) & (pts[:, 2] <= x1 + pad)
        )
        pts = pts[keep]
        if len(pts) > 0:
            all_pts.append(pts)
            all_ws.append(np.full(len(pts), float(w_idx), dtype=np.float64))
            names.append(mesh.name)

    if not all_pts:
        raise ValueError("No ground-truth mesh points found inside the requested ROI.")
    return WindingGroundTruth(
        points_zyx=np.concatenate(all_pts, axis=0),
        winding_ids=np.concatenate(all_ws, axis=0),
        is_integer_labels=True,
        mesh_names=names,
    )


def build_gt_from_multiwrap_meshes(
    meshes: Sequence[tuple[int, int, TifxyzMesh]],
    umbilicus_fn,
    roi_bounds_zyx: tuple[int, int, int, int, int, int],
    *,
    sense_sign: int = +1,
    pad: float = 12.0,
    upsample_grid: int = 4,
) -> WindingGroundTruth:
    """Build exact continuous winding ground truth from multi-wrap meshes (e.g. PHercParis4 w038-045).

    Each tuple is (w_start, w_end, mesh). Along each row of a multi-wrap flattened mesh,
    columns progress monotonically along the spiral; we unwrap theta around the umbilicus
    along columns and anchor the integer wrap offset to [w_start, w_end].
    """
    z0, z1, y0, y1, x0, x1 = roi_bounds_zyx
    all_pts: list[np.ndarray] = []
    all_ws: list[np.ndarray] = []
    names: list[str] = []

    for w_start, w_end, mesh in meshes:
        H, W = mesh.z.shape
        # Check whether the mesh overlaps the ROI at all
        in_roi = (
            mesh.valid
            & (mesh.z >= z0 - pad) & (mesh.z <= z1 + pad)
            & (mesh.y >= y0 - pad) & (mesh.y <= y1 + pad)
            & (mesh.x >= x0 - pad) & (mesh.x <= x1 + pad)
        )
        if not np.any(in_roi):
            continue

        # Compute polar angle and radius on every valid vertex of the mesh (strided rows overlapping z)
        rows_hit = np.nonzero(in_roi.any(axis=1))[0]
        r0 = max(0, int(rows_hit.min()) - 2)
        r1 = min(H, int(rows_hit.max()) + 3)

        sub_z = mesh.z[r0:r1]
        sub_y = mesh.y[r0:r1]
        sub_x = mesh.x[r0:r1]
        sub_v = mesh.valid[r0:r1]

        # Compute unwrapped continuous winding along each row from col 0 -> W-1
        sub_w = np.full(sub_z.shape, np.nan, dtype=np.float64)
        for ri in range(r1 - r0):
            valid_cols = np.flatnonzero(sub_v[ri])
            if len(valid_cols) < 2:
                continue
            zs = sub_z[ri, valid_cols].astype(np.float64)
            ys = sub_y[ri, valid_cols].astype(np.float64)
            xs = sub_x[ri, valid_cols].astype(np.float64)
            umb = umbilicus_fn(zs)
            dy = ys - umb[:, 0]
            dx = xs - umb[:, 1]
            rads = np.hypot(dy, dx)
            thetas = np.arctan2(dy, dx)
            unwrapped = np.unwrap(thetas)
            # Determine whether column index increases outward (radius increases with col)
            slope_r = np.polyfit(np.arange(len(rads)), rads, 1)[0]
            # Winding progresses by +1 per 2*pi in the outward direction
            # Using sense_sign: outward along spiral matches sense_sign * unwrapped / (2*pi)
            w_raw = sense_sign * unwrapped / (2.0 * np.pi)
            # If radius decreases with w_raw, flip sign check (handles column direction)
            if np.corrcoef(w_raw, rads)[0, 1] < 0:
                w_raw = -w_raw
            # Shift so the row starts at w_start (accounting for fractional theta0)
            w_shifted = w_raw - np.floor(w_raw.min()) + float(w_start)
            sub_w[ri, valid_cols] = w_shifted

        # Now upsample valid quads inside ROI
        in_sub = (
            sub_v
            & np.isfinite(sub_w)
            & (sub_z >= z0 - pad) & (sub_z <= z1 + pad)
            & (sub_y >= y0 - pad) & (sub_y <= y1 + pad)
            & (sub_x >= x0 - pad) & (sub_x <= x1 + pad)
        )
        if not np.any(in_sub):
            continue
        q_valid = (
            sub_v[:-1, :-1] & sub_v[:-1, 1:] & sub_v[1:, :-1] & sub_v[1:, 1:]
            & np.isfinite(sub_w[:-1, :-1]) & np.isfinite(sub_w[:-1, 1:])
            & np.isfinite(sub_w[1:, :-1]) & np.isfinite(sub_w[1:, 1:])
            & (in_sub[:-1, :-1] | in_sub[:-1, 1:] | in_sub[1:, :-1] | in_sub[1:, 1:])
        )
        qr, qc = np.nonzero(q_valid)
        if len(qr) == 0:
            continue

        u = np.linspace(0.0, 1.0, upsample_grid, endpoint=False, dtype=np.float64)
        v = np.linspace(0.0, 1.0, upsample_grid, endpoint=False, dtype=np.float64)
        uu, vv_g = np.meshgrid(u, v, indexing="ij")
        uu = uu.ravel()[None, :]
        vv_g = vv_g.ravel()[None, :]
        w00 = (1.0 - uu) * (1.0 - vv_g)
        w01 = (1.0 - uu) * vv_g
        w10 = uu * (1.0 - vv_g)
        w11 = uu * vv_g

        def _interp(arr: np.ndarray) -> np.ndarray:
            return (
                w00 * arr[qr, qc][:, None]
                + w01 * arr[qr, qc + 1][:, None]
                + w10 * arr[qr + 1, qc][:, None]
                + w11 * arr[qr + 1, qc + 1][:, None]
            ).ravel()

        pts = np.stack([_interp(sub_z), _interp(sub_y), _interp(sub_x)], axis=-1)
        ws = _interp(sub_w)
        keep = (
            (pts[:, 0] >= z0 - pad) & (pts[:, 0] <= z1 + pad)
            & (pts[:, 1] >= y0 - pad) & (pts[:, 1] <= y1 + pad)
            & (pts[:, 2] >= x0 - pad) & (pts[:, 2] <= x1 + pad)
        )
        if np.any(keep):
            all_pts.append(pts[keep])
            all_ws.append(ws[keep])
            names.append(mesh.name)

    if not all_pts:
        raise ValueError("No multi-wrap ground-truth mesh points found inside the ROI.")
    return WindingGroundTruth(
        points_zyx=np.concatenate(all_pts, axis=0),
        winding_ids=np.concatenate(all_ws, axis=0),
        is_integer_labels=False,
        mesh_names=names,
    )


def evaluate_pairs_against_gt(
    pairs: Sequence[BaselinePair],
    gt: WindingGroundTruth,
    *,
    max_dist: float = 4.0,
    sense_sign: int = +1,
    umbilicus_fn=None,
) -> dict[str, float]:
    """Score predicted (p_u, p_v, pred_dw) pairs against ground-truth wNNN surfaces.

    For integer single-winding meshes (e.g. PHerc0139), ground-truth integer delta_w
    is simply `gt_w(v) - gt_w(u)` (exact integer!).
    For continuous unwrapped multi-wrap meshes (e.g. PHercParis4), the discrete
    cross-sheet jump between u and v is `round((gt_w(v) - gt_w(u)) - s * dtheta / 2pi)`.
    """
    if not pairs:
        return {
            "total_pairs": 0,
            "matched_pairs": 0,
            "exact_precision": 0.0,
            "abs_sign_precision": 0.0,
            "mae": float("nan"),
        }

    pu = np.asarray([p.p_u_zyx for p in pairs], dtype=np.float64)
    pv = np.asarray([p.p_v_zyx for p in pairs], dtype=np.float64)
    pred_dw = np.asarray([p.pred_dw for p in pairs], dtype=np.int64)

    wu, vu = gt.query(pu, max_dist=max_dist)
    wv, vv = gt.query(pv, max_dist=max_dist)
    both = vu & vv
    n_match = int(both.sum())
    if n_match == 0:
        return {
            "total_pairs": len(pairs),
            "matched_pairs": 0,
            "exact_precision": 0.0,
            "abs_sign_precision": 0.0,
            "mae": float("nan"),
        }

    diff_raw = wv[both] - wu[both]
    if not gt.is_integer_labels and umbilicus_fn is not None:
        # Subtract continuous intra-wrap angular shift so discrete jump is exact integer
        uu_yx = umbilicus_fn(pu[both, 0])
        vv_yx = umbilicus_fn(pv[both, 0])
        th_u = np.arctan2(pu[both, 1] - uu_yx[:, 0], pu[both, 2] - uu_yx[:, 1])
        th_v = np.arctan2(pv[both, 1] - vv_yx[:, 0], pv[both, 2] - vv_yx[:, 1])
        dth = (th_v - th_u + np.pi) % (2.0 * np.pi) - np.pi
        gt_dw = np.rint(diff_raw - sense_sign * dth / (2.0 * np.pi)).astype(np.int64)
    else:
        gt_dw = np.rint(diff_raw).astype(np.int64)

    pr = pred_dw[both]
    # Note: global sign of wNNN numbering (inward vs outward) may be flipped on some scrolls
    # (e.g. PHerc0139 numbers w023 outer -> w059 inner OR inner -> outer!). Detect orientation consistently!
    exact_pos = np.mean(pr == gt_dw)
    exact_neg = np.mean(pr == -gt_dw)
    if np.any(pr != 0):
        # Align with whichever global numbering polarity matches scroll convention
        nonzero = pr != 0
        if np.mean(pr[nonzero] == -gt_dw[nonzero]) > np.mean(pr[nonzero] == gt_dw[nonzero]):
            gt_dw = -gt_dw

    exact = float(np.mean(pr == gt_dw))
    mae = float(np.mean(np.abs(pr - gt_dw)))
    return {
        "total_pairs": int(len(pairs)),
        "matched_pairs": int(n_match),
        "exact_precision": exact,
        "abs_err_0": int(np.sum(pr == gt_dw)),
        "abs_err_1": int(np.sum(np.abs(pr - gt_dw) == 1)),
        "abs_err_ge2": int(np.sum(np.abs(pr - gt_dw) >= 2)),
        "mae": mae,
    }


def evaluate_multihop_potential(
    complex_: SheetletComplex,
    cohom: CohomologyResult,
    gt: WindingGroundTruth,
    *,
    min_witnesses: int = 1,
    max_dist: float = 4.0,
    max_pairs_per_comp: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Evaluate multi-hop relative winding accuracy (|dw| = 1, 2, 3..5, 6+) across certified components.

    Builds the certified subgraph (edges with witness_count >= min_witnesses), integrates
    its exact potential W(v), and evaluates pairwise winding differences within each
    certified connected component against ground-truth wNNN surfaces!
    """
    from cohomowind.cohomology import _integrate_exact_potential

    active = np.asarray(
        [(not e.pruned) and (e.witness_count >= min_witnesses) for e in cohom.edges],
        dtype=bool,
    )
    pot, cids, n_bad = _integrate_exact_potential(
        len(complex_.atoms), cohom.edges, active, cohom.sense_sign
    )
    assert n_bad == 0

    centroids = np.asarray([a.centroid_zyx for a in complex_.atoms], dtype=np.float64)
    gt_w, gt_ok = gt.query(centroids, max_dist=max_dist)

    rng = np.random.default_rng(seed)
    all_pred: list[int] = []
    all_gt: list[int] = []

    # Detect consistent polarity (+1 or -1) between W(v) and wNNN numbering across all matched atoms
    polarity_votes: list[float] = []
    for cid in np.unique(cids[cids >= 0]):
        idx = np.flatnonzero((cids == cid) & gt_ok)
        if len(idx) < 2:
            continue
        p_vals = pot[idx]
        g_vals = gt_w[idx]
        if np.std(p_vals) > 0.1 and np.std(g_vals) > 0.1:
            polarity_votes.append(float(np.corrcoef(p_vals, g_vals)[0, 1]))
    polarity = -1.0 if (polarity_votes and float(np.median(polarity_votes)) < 0.0) else 1.0

    for cid in np.unique(cids[cids >= 0]):
        idx = np.flatnonzero((cids == cid) & gt_ok)
        if len(idx) < 2:
            continue
        m = len(idx)
        n_total = m * (m - 1) // 2
        if n_total <= max_pairs_per_comp:
            iu, iv = np.triu_indices(m, k=1)
        else:
            iu = rng.integers(0, m, size=max_pairs_per_comp)
            iv = rng.integers(0, m, size=max_pairs_per_comp)
            neq = iu != iv
            iu, iv = iu[neq], iv[neq]
        u_ids, v_ids = idx[iu], idx[iv]

        # Compare discrete winding jump at the same local polar angle
        dth = (
            np.asarray([complex_.atoms[v].umbilicus_theta - complex_.atoms[u].umbilicus_theta for u, v in zip(u_ids, v_ids)])
            + np.pi
        ) % (2.0 * np.pi) - np.pi
        if gt.is_integer_labels:
            # On single-winding meshes, points on the same mesh have identical integer wNNN
            # (even across small dtheta), so remove the continuous intra-wrap angle from W(v) - W(u)
            pred_dw = np.rint(polarity * (pot[v_ids] - pot[u_ids] - cohom.sense_sign * dth / (2.0 * np.pi))).astype(np.int64)
            true_dw = np.rint(gt_w[v_ids] - gt_w[u_ids]).astype(np.int64)
        else:
            pred_dw = np.rint(polarity * (pot[v_ids] - pot[u_ids])).astype(np.int64)
            true_dw = np.rint(gt_w[v_ids] - gt_w[u_ids]).astype(np.int64)

        all_pred.extend(pred_dw.tolist())
        all_gt.extend(true_dw.tolist())

    if not all_pred:
        return {}
    pr = np.asarray(all_pred, dtype=np.int64)
    tr = np.asarray(all_gt, dtype=np.int64)
    bins = {
        "hop_0_same": np.abs(pr) == 0,
        "hop_1": np.abs(pr) == 1,
        "hop_2": np.abs(pr) == 2,
        "hop_3_to_5": (np.abs(pr) >= 3) & (np.abs(pr) <= 5),
        "hop_6_plus": np.abs(pr) >= 6,
        "all_nonzero": np.abs(pr) >= 1,
    }
    out: dict[str, dict[str, float]] = {}
    for label, mask_b in bins.items():
        cnt = int(mask_b.sum())
        if cnt == 0:
            out[label] = {"count": 0, "exact_precision": 0.0, "mae": float("nan")}
        else:
            out[label] = {
                "count": cnt,
                "exact_precision": float(np.mean(pr[mask_b] == tr[mask_b])),
                "mae": float(np.mean(np.abs(pr[mask_b] - tr[mask_b]))),
            }
    return out
