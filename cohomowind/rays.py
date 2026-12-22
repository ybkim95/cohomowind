"""Stage 2: Bi-directional normal-ray transport, adaptive local wrap spacing h(x),
and multi-evidence cross-sheet winding-jump classifier (E_rel).

Instead of shooting straight rays from the umbilicus (which break on crushed or
folded regions), each sheetlet atom shoots dense anchor rays along +n and -n,
verifies reciprocity, normal alignment, distance parallelism, local adaptive
spacing ratio rho = d / h(x), merger-zone crossing, and optional raw CT gap
contrast to propose integer winding jumps omega in {+1, +2}.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from cohomowind.sheetlets import SheetletComplex


@dataclass
class RayConfig:
    """Parameters for bi-directional normal-ray transport and jump classification."""

    anchors_per_atom: int = 20
    step_voxels: float = 0.75
    min_ray_dist: float = 3.5
    max_ray_dist: float = 55.0
    min_hits_per_pair: int = 3
    min_normal_alignment: float = 0.78  # cos(38.7 deg)
    max_dist_iqr_ratio: float = 0.35
    spacing_knn: int = 18
    min_rho_single: float = 0.45
    max_rho_single: float = 2.35
    min_rho_double: float = 1.65
    max_rho_double: float = 2.48
    enable_double_hop_proposals: bool = False
    require_reciprocity_for_high_conf: bool = True


@dataclass
class CrossSheetEdge:
    """Directed cross-sheet jump edge u -> v along +n_u (expected omega >= 1)."""

    u: int
    v: int
    omega: int  # Proposed integer winding jump (+1 or +2)
    median_dist: float
    iqr_dist: float
    local_spacing: float
    spacing_ratio: float  # rho = median_dist / local_spacing
    forward_hits: int
    backward_hits: int
    is_reciprocal: bool
    normal_alignment: float
    crossed_merger_frac: float
    ct_trough_score: float  # >= 0, higher means clearer CT air/interface gap
    confidence: float


@dataclass
class RayTransportResult:
    """Outputs of Stage 2 cross-sheet ray transport."""

    edges: list[CrossSheetEdge]
    local_spacing_per_atom: np.ndarray  # (N_atoms,) float64
    global_median_spacing: float
    stats: dict[str, float] = field(default_factory=dict)


def _dilate_atom_lookup_along_normal(
    complex_: SheetletComplex,
) -> np.ndarray:
    """Create a 1-voxel-thick normal-padded atom ID lookup grid (vectorized)."""
    Z, Y, X = complex_.shape_zyx
    grid = complex_.atom_id_grid.copy()
    if not complex_.atoms:
        return grid
    all_pts = np.concatenate([a.local_indices_zyx for a in complex_.atoms], axis=0)
    all_ids = np.concatenate(
        [np.full(len(a.local_indices_zyx), a.atom_id, dtype=np.int32) for a in complex_.atoms]
    )
    all_n = np.concatenate(
        [np.repeat(a.normal_zyx[None, :], len(a.local_indices_zyx), axis=0) for a in complex_.atoms],
        axis=0,
    )
    for sign in (-1.0, 1.0):
        sh = np.rint(all_pts + sign * all_n).astype(np.int32)
        in_b = (
            (sh[:, 0] >= 0) & (sh[:, 0] < Z)
            & (sh[:, 1] >= 0) & (sh[:, 1] < Y)
            & (sh[:, 2] >= 0) & (sh[:, 2] < X)
        )
        sh_b = sh[in_b]
        id_b = all_ids[in_b]
        empty = grid[sh_b[:, 0], sh_b[:, 1], sh_b[:, 2]] < 0
        sh_e = sh_b[empty]
        grid[sh_e[:, 0], sh_e[:, 1], sh_e[:, 2]] = id_b[empty]
    return grid


def _sample_anchors(atom_pts_local: np.ndarray, k: int) -> np.ndarray:
    """Deterministically sample up to k well-spread anchor points from an atom."""
    n = len(atom_pts_local)
    if n <= k:
        return atom_pts_local.astype(np.float32)
    # Deterministic strided sampling sorted spatially by (z, y, x)
    idx = np.linspace(0, n - 1, k, dtype=np.int32)
    return atom_pts_local[idx].astype(np.float32)


def _trace_rays_vectorized(
    starts_local: np.ndarray,  # (R, 3) float32
    dirs_zyx: np.ndarray,  # (R, 3) float32
    src_atoms: np.ndarray,  # (R,) int32
    lookup_grid: np.ndarray,  # (Z, Y, X) int32
    merger_mask: np.ndarray,  # (Z, Y, X) bool
    cfg: RayConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """March all rays simultaneously through the 3D integer lookup grid.

    Returns:
      hit_src: (H,) int32 source atom IDs
      hit_dst: (H,) int32 target atom IDs
      hit_dist: (H,) float32 ray travel distance
      hit_crossed_merger: (H,) bool whether ray traversed rejected merger voxels
    """
    Z, Y, X = lookup_grid.shape
    R = len(starts_local)
    if R == 0:
        empty_i = np.empty(0, dtype=np.int32)
        return empty_i, empty_i, np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)

    active = np.arange(R, dtype=np.int32)
    hit_dst = np.full(R, -1, dtype=np.int32)
    hit_dist = np.zeros(R, dtype=np.float32)
    crossed_merger = np.zeros(R, dtype=bool)

    ts = np.arange(cfg.min_ray_dist, cfg.max_ray_dist + 1e-6, cfg.step_voxels, dtype=np.float32)
    for t in ts:
        if len(active) == 0:
            break
        pos = starts_local[active] + t * dirs_zyx[active]
        iz = np.rint(pos[:, 0]).astype(np.int32)
        iy = np.rint(pos[:, 1]).astype(np.int32)
        ix = np.rint(pos[:, 2]).astype(np.int32)

        in_b = (iz >= 0) & (iz < Z) & (iy >= 0) & (iy < Y) & (ix >= 0) & (ix < X)
        if not np.all(in_b):
            active = active[in_b]
            iz, iy, ix = iz[in_b], iy[in_b], ix[in_b]
            if len(active) == 0:
                break

        # Track whether ray walked through a rejected merger/junction zone
        m_hit = merger_mask[iz, iy, ix]
        if np.any(m_hit):
            crossed_merger[active[m_hit]] = True

        ids = lookup_grid[iz, iy, ix]
        found = (ids >= 0) & (ids != src_atoms[active])
        if np.any(found):
            done = active[found]
            hit_dst[done] = ids[found]
            hit_dist[done] = t
            active = active[~found]

    ok = hit_dst >= 0
    return src_atoms[ok], hit_dst[ok], hit_dist[ok], crossed_merger[ok]


def _compute_ct_trough_scores_batch(
    ct_vol: np.ndarray | None,
    starts_local: np.ndarray,  # (E, 3) float32
    ends_local: np.ndarray,  # (E, 3) float32
) -> np.ndarray:
    """Vectorized CT inter-sheet intensity trough contrast for all E candidate rays at once."""
    E = len(starts_local)
    if ct_vol is None or E == 0:
        return np.full(E, 0.5, dtype=np.float64)
    Z, Y, X = ct_vol.shape
    ts = np.linspace(0.0, 1.0, 11, dtype=np.float32)[None, :, None]  # (1, 11, 1)
    pts = (1.0 - ts) * starts_local[:, None, :] + ts * ends_local[:, None, :]  # (E, 11, 3)
    iz = np.clip(np.rint(pts[:, :, 0]).astype(np.int32), 0, Z - 1)
    iy = np.clip(np.rint(pts[:, :, 1]).astype(np.int32), 0, Y - 1)
    ix = np.clip(np.rint(pts[:, :, 2]).astype(np.int32), 0, X - 1)
    profs = ct_vol[iz, iy, ix].astype(np.float32)  # (E, 11)
    end_mean = 0.5 * (profs[:, :2].max(axis=1) + profs[:, -2:].max(axis=1))
    mid_min = profs[:, 2:-2].min(axis=1)
    contrast = np.maximum(0.0, end_mean - mid_min)
    return np.clip(contrast / 35.0, 0.0, 1.0).astype(np.float64)


def extract_cross_sheet_edges(
    complex_: SheetletComplex,
    ct_vol: np.ndarray | None = None,
    config: RayConfig | None = None,
) -> RayTransportResult:
    """Run bi-directional normal-ray transport and classify cross-sheet winding jumps."""
    cfg = config or RayConfig()
    n_atoms = len(complex_.atoms)
    if n_atoms < 2:
        return RayTransportResult(
            edges=[],
            local_spacing_per_atom=np.zeros(n_atoms, dtype=np.float64),
            global_median_spacing=0.0,
            stats={"raw_forward_pairs": 0, "edges": 0},
        )

    lookup_grid = _dilate_atom_lookup_along_normal(complex_)
    oz, oy, ox = complex_.origin_zyx
    origin_vec = np.array([oz, oy, ox], dtype=np.float64)

    # Assemble anchor rays for all atoms (+n outward, -n inward)
    starts_list: list[np.ndarray] = []
    dirs_pos_list: list[np.ndarray] = []
    src_list: list[np.ndarray] = []
    for atom in complex_.atoms:
        anc = _sample_anchors(atom.local_indices_zyx, cfg.anchors_per_atom)
        starts_list.append(anc)
        dirs_pos_list.append(np.repeat(atom.normal_zyx.astype(np.float32)[None, :], len(anc), axis=0))
        src_list.append(np.full(len(anc), atom.atom_id, dtype=np.int32))

    starts = np.concatenate(starts_list, axis=0)
    dirs_pos = np.concatenate(dirs_pos_list, axis=0)
    src_atoms = np.concatenate(src_list, axis=0)

    # Trace forward (+n) and backward (-n) rays in two fast vectorized passes
    f_src, f_dst, f_dist, f_mrg = _trace_rays_vectorized(
        starts, dirs_pos, src_atoms, lookup_grid, complex_.merger_mask, cfg
    )
    b_src, b_dst, b_dist, b_mrg = _trace_rays_vectorized(
        starts, -dirs_pos, src_atoms, lookup_grid, complex_.merger_mask, cfg
    )

    # Aggregate forward hits (u -> v along +n_u) and backward hits (v -> u along -n_v)
    fwd_map: dict[tuple[int, int], tuple[list[float], list[bool]]] = {}
    for u, v, d, m in zip(f_src, f_dst, f_dist, f_mrg):
        key = (int(u), int(v))
        if key not in fwd_map:
            fwd_map[key] = ([], [])
        fwd_map[key][0].append(float(d))
        fwd_map[key][1].append(bool(m))

    bwd_map: dict[tuple[int, int], tuple[list[float], list[bool]]] = {}
    for v, u, d, m in zip(b_src, b_dst, b_dist, b_mrg):
        # Backward ray from v along -n_v hitting u corresponds to directed outward edge u -> v
        key = (int(u), int(v))
        if key not in bwd_map:
            bwd_map[key] = ([], [])
        bwd_map[key][0].append(float(d))
        bwd_map[key][1].append(bool(m))

    # Exclude pairs already connected by a direct lateral same-winding edge
    lat_pairs = {(min(e.u, e.v), max(e.u, e.v)) for e in complex_.lateral_edges}

    all_keys = sorted(set(fwd_map.keys()) | set(bwd_map.keys()))
    prelim: list[dict] = []

    for u, v in all_keys:
        if (min(u, v), max(u, v)) in lat_pairs:
            continue
        f_ds, f_ms = fwd_map.get((u, v), ([], []))
        b_ds, b_ms = bwd_map.get((u, v), ([], []))
        n_f, n_b = len(f_ds), len(b_ds)
        if n_f + n_b < cfg.min_hits_per_pair:
            continue
        if max(n_f, n_b) < max(2, cfg.min_hits_per_pair // 2):
            continue

        atom_u = complex_.atoms[u]
        atom_v = complex_.atoms[v]
        # Reject opposite-facing (fold self-crossing) or strongly misaligned sheets
        n_align = float(np.dot(atom_u.normal_zyx, atom_v.normal_zyx))
        if n_align < cfg.min_normal_alignment:
            continue

        # Ensure u -> v truly points along +n_u (not sideways/backward)
        disp = atom_v.centroid_zyx - atom_u.centroid_zyx
        disp_norm = float(np.linalg.norm(disp))
        if disp_norm < cfg.min_ray_dist * 0.8:
            continue
        axis_align = float(np.dot(disp / disp_norm, 0.5 * (atom_u.normal_zyx + atom_v.normal_zyx)))
        if axis_align < 0.45:
            continue

        ds = np.asarray(f_ds + b_ds, dtype=np.float64)
        ms = np.asarray(f_ms + b_ms, dtype=bool)
        med_d = float(np.median(ds))
        q25, q75 = np.percentile(ds, [25.0, 75.0])
        iqr_d = float(q75 - q25)
        if med_d < cfg.min_ray_dist or (iqr_d / max(med_d, 1e-6)) > cfg.max_dist_iqr_ratio:
            continue

        is_recip = (n_f >= 2) and (n_b >= 2)
        prelim.append(
            {
                "u": u,
                "v": v,
                "med_d": med_d,
                "iqr_d": iqr_d,
                "n_f": n_f,
                "n_b": n_b,
                "is_recip": is_recip,
                "n_align": n_align,
                "axis_align": axis_align,
                "merger_frac": float(ms.mean()),
                "mid_zyx": 0.5 * (atom_u.centroid_zyx + atom_v.centroid_zyx),
            }
        )

    if not prelim:
        return RayTransportResult(
            edges=[],
            local_spacing_per_atom=np.zeros(n_atoms, dtype=np.float64),
            global_median_spacing=0.0,
            stats={"raw_pairs": len(all_keys), "prelim_pairs": 0, "edges": 0},
        )

    # 2. Estimate spatially adaptive local inter-sheet spacing field h(x)!
    #    Use only high-quality reciprocal, clean (non-merger) pairs to estimate h(x),
    #    filtering out upper-tail hole jumps (> 1.65x global median) iteratively.
    hq = [p for p in prelim if p["is_recip"] and p["merger_frac"] < 0.15 and p["n_align"] >= 0.88]
    if len(hq) < 5:
        hq = prelim
    hq_dists = np.asarray([p["med_d"] for p in hq], dtype=np.float64)
    # Robust mode/lower-median estimate (prevents occasional 2-wrap hole jumps from inflating h)
    g_med = float(np.median(hq_dists))
    inlier_hq = [p for p in hq if 0.45 * g_med <= p["med_d"] <= 1.55 * g_med]
    if len(inlier_hq) < 3:
        inlier_hq = hq
    g_med = float(np.median([p["med_d"] for p in inlier_hq]))

    hq_pts = np.asarray([p["mid_zyx"] for p in inlier_hq], dtype=np.float64)
    hq_d = np.asarray([p["med_d"] for p in inlier_hq], dtype=np.float64)
    tree = cKDTree(hq_pts)

    atom_centroids = np.asarray([a.centroid_zyx for a in complex_.atoms], dtype=np.float64)
    k_q = min(cfg.spacing_knn, len(hq_pts))
    _, nn_idx = tree.query(atom_centroids, k=k_q)
    if k_q == 1:
        local_h_atom = hq_d[nn_idx].astype(np.float64)
    else:
        local_h_atom = np.median(hq_d[nn_idx], axis=1).astype(np.float64)

    # 3. Classify each candidate pair into omega in {+1, +2} with multi-evidence confidence
    # Keep at most one best directed edge per unordered pair (u, v)
    best_by_pair: dict[tuple[int, int], CrossSheetEdge] = {}
    n_single = 0
    n_double = 0
    n_rejected_rho = 0

    # Precompute vectorized CT trough scores for all preliminary candidate pairs at once
    if prelim and ct_vol is not None:
        p_u_all = np.asarray(
            [complex_.atoms[p["u"]].centroid_zyx - origin_vec for p in prelim], dtype=np.float32
        )
        p_v_all = np.asarray(
            [complex_.atoms[p["v"]].centroid_zyx - origin_vec for p in prelim], dtype=np.float32
        )
        ct_scores_all = _compute_ct_trough_scores_batch(ct_vol, p_u_all, p_v_all)
    else:
        ct_scores_all = np.full(len(prelim), 0.5, dtype=np.float64)

    for idx_p, p in enumerate(prelim):
        u, v = p["u"], p["v"]
        h_loc = 0.5 * (local_h_atom[u] + local_h_atom[v])
        rho = p["med_d"] / max(h_loc, 1e-6)

        if cfg.enable_double_hop_proposals and cfg.min_rho_double < rho <= cfg.max_rho_double:
            if p["merger_frac"] > 0.25:
                n_rejected_rho += 1
                continue
            omega = 2
            rho_match = 0.65 * float(np.exp(-0.5 * ((rho - 2.0) / 0.28) ** 2))
            n_double += 1
        elif cfg.min_rho_single <= rho <= cfg.max_rho_single:
            omega = 1
            # Wide spacing (>1.45) stays omega=1 initially with softer confidence so
            # Stage-3 cohomology can either confirm a wide wrap or cycle-force omega=+2 across a hole!
            rho_match = float(np.exp(-0.5 * ((rho - 1.0) / 0.45) ** 2))
            n_single += 1
        else:
            n_rejected_rho += 1
            continue

        ct_score = float(ct_scores_all[idx_p])

        # Calibrated confidence score
        recip_factor = 1.0 if p["is_recip"] else 0.45
        hit_factor = min(1.0, (p["n_f"] + p["n_b"]) / float(cfg.anchors_per_atom))
        parallel_factor = float(np.clip(1.0 - (p["iqr_dist"] if "iqr_dist" in p else p["iqr_d"]) / max(p["med_d"], 1.0), 0.2, 1.0))
        merger_penalty = float(np.exp(-2.5 * p["merger_frac"]))
        ct_factor = 0.70 + 0.30 * ct_score if ct_vol is not None else 1.0

        conf = float(
            recip_factor
            * (0.35 + 0.65 * hit_factor)
            * p["n_align"]
            * parallel_factor
            * rho_match
            * merger_penalty
            * ct_factor
        )

        edge = CrossSheetEdge(
            u=u,
            v=v,
            omega=omega,
            median_dist=p["med_d"],
            iqr_dist=p["iqr_d"],
            local_spacing=float(h_loc),
            spacing_ratio=float(rho),
            forward_hits=p["n_f"],
            backward_hits=p["n_b"],
            is_reciprocal=p["is_recip"],
            normal_alignment=p["n_align"],
            crossed_merger_frac=p["merger_frac"],
            ct_trough_score=ct_score,
            confidence=conf,
        )
        pk = (min(u, v), max(u, v))
        if pk not in best_by_pair or edge.confidence > best_by_pair[pk].confidence:
            best_by_pair[pk] = edge

    edges = sorted(best_by_pair.values(), key=lambda e: (e.u, e.v))
    return RayTransportResult(
        edges=edges,
        local_spacing_per_atom=local_h_atom,
        global_median_spacing=g_med,
        stats={
            "raw_pairs": int(len(all_keys)),
            "prelim_pairs": int(len(prelim)),
            "edges": int(len(edges)),
            "single_hop_proposals": int(n_single),
            "double_hop_proposals": int(n_double),
            "rejected_spacing_ratio": int(n_rejected_rho),
            "global_median_spacing": float(g_med),
            "reciprocal_fraction": float(sum(1 for e in edges if e.is_reciprocal) / max(len(edges), 1)),
        },
    )
