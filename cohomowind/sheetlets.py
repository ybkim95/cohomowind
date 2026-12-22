"""Stage 1: Merger-safe oriented medial sheetlet atomization and spatial tiling.

Extracts sub-voxel refined medial surfaces from 3D surface predictions (e.g. m7),
computes 3D Hessian normals & Frangi-Sato plate planarity, actively splits sheet
mergers and Y-junctions using local thickness + planarity + normal coherence, and
partitions clean sheets into compact geodesic sheetlet atoms linked by explicit
same-winding lateral edges (E_same, omega = 0).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class SheetletConfig:
    """Parameters for merger-safe sheetlet atomization."""

    surface_threshold: float = 0.0
    sigma_xy: float = 1.4
    sigma_z: float = 1.0
    min_planarity: float = 0.64
    min_normal_coherence: float = 0.78
    max_thickness_ratio: float = 1.65
    min_thickness_floor: float = 2.35
    max_neighbor_normal_angle_deg: float = 25.0
    max_tangent_normal_angle_deg: float = 34.0
    tile_size_xy: int = 28
    tile_size_z: int = 12
    min_tile_voxels: int = 16
    max_tile_radius: float = 28.0


@dataclass
class SheetletAtom:
    """One compact, locally flat, orientation-coherent patch of papyrus sheet."""

    atom_id: int
    component_id: int
    centroid_zyx: np.ndarray  # (3,) float64 medoid lying on the physical ridge
    normal_zyx: np.ndarray  # (3,) float64 unit outward normal
    points_zyx: np.ndarray  # (N, 3) float32 sub-voxel ridge points in GLOBAL coords
    local_indices_zyx: np.ndarray  # (N, 3) int32 voxel indices in ROI coords
    area_voxels: int
    mean_planarity: float
    mean_coherence: float
    mean_half_thickness: float
    umbilicus_theta: float = 0.0
    umbilicus_radius: float = 0.0


@dataclass
class LateralEdge:
    """Intra-sheet same-winding edge (omega = 0) between adjacent sheetlet atoms."""

    u: int
    v: int
    contact_voxels: int
    normal_alignment: float
    mean_planarity: float
    confidence: float


@dataclass
class SheetletComplex:
    """Result of Stage 1: sheetlet atoms, lateral edges, and dense lookup grids."""

    origin_zyx: tuple[int, int, int]
    shape_zyx: tuple[int, int, int]
    atoms: list[SheetletAtom]
    lateral_edges: list[LateralEdge]
    atom_id_grid: np.ndarray  # (Z, Y, X) int32, -1 where empty
    merger_mask: np.ndarray  # (Z, Y, X) bool, rejected merger/junction ridge voxels
    ridge_mask: np.ndarray  # (Z, Y, X) bool, all raw medial ridge voxels
    planarity_grid: np.ndarray  # (Z, Y, X) float32
    half_thickness_grid: np.ndarray  # (Z, Y, X) float32
    median_half_thickness: float
    stats: dict[str, float] = field(default_factory=dict)


_POS_26_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 1),
    (0, 1, -1),
    (0, 1, 0),
    (0, 1, 1),
    (1, -1, -1),
    (1, -1, 0),
    (1, -1, 1),
    (1, 0, -1),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, -1),
    (1, 1, 0),
    (1, 1, 1),
)


def _compute_hessian_normals_and_planarity(
    field: np.ndarray, fg_zyx: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 3D Hessian sheet normals and Frangi-Sato planarity on foreground voxels.

    Returns:
      normals: (M, 3) float32 unit eigenvectors for most negative eigenvalue lambda_0
      planarity: (M,) float32 in [0, 1]
      lambda0: (M,) float32 most negative eigenvalue
    """
    gz, gy, gx = np.gradient(field)
    fzz, fzy, fzx = np.gradient(gz)
    _, fyy, fyx = np.gradient(gy)
    _, _, fxx = np.gradient(gx)

    zz, yy, xx = fg_zyx[:, 0], fg_zyx[:, 1], fg_zyx[:, 2]
    m = len(zz)
    H = np.empty((m, 3, 3), dtype=np.float32)
    H[:, 0, 0] = fzz[zz, yy, xx]
    H[:, 0, 1] = H[:, 1, 0] = fzy[zz, yy, xx]
    H[:, 0, 2] = H[:, 2, 0] = fzx[zz, yy, xx]
    H[:, 1, 1] = fyy[zz, yy, xx]
    H[:, 1, 2] = H[:, 2, 1] = fyx[zz, yy, xx]
    H[:, 2, 2] = fxx[zz, yy, xx]

    # eigh returns eigenvalues in ascending order: lam0 <= lam1 <= lam2
    evals, evecs = np.linalg.eigh(H)
    lam0 = evals[:, 0]
    lam1 = evals[:, 1]
    normals = evecs[:, :, 0].astype(np.float32)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-8))

    neg0 = np.maximum(-lam0, 0.0)
    neg1 = np.maximum(-lam1, 0.0)
    planarity = np.where(neg0 > 1e-6, np.clip((neg0 - neg1) / (neg0 + 1e-8), 0.0, 1.0), 0.0)
    return normals, planarity.astype(np.float32), lam0.astype(np.float32)


def _compute_local_normal_coherence(
    shape_zyx: tuple[int, int, int],
    ridge_zyx: np.ndarray,
    ridge_normals: np.ndarray,
) -> np.ndarray:
    """Compute local orientation coherence via 3x3x3 orientation tensor E[n n^T].

    At a clean single sheet, E[n n^T] is rank-1 -> largest eigenvalue ~ 1.0.
    At a Y-junction / crossing merger, two orientations mix -> largest eigenvalue drops.
    """
    Z, Y, X = shape_zyx
    zz, yy, xx = ridge_zyx[:, 0], ridge_zyx[:, 1], ridge_zyx[:, 2]
    w = np.zeros((Z, Y, X), dtype=np.float32)
    w[zz, yy, xx] = 1.0
    w_sum = ndimage.uniform_filter(w, size=3, mode="constant") * 27.0

    # Symmetric 6 components of n n^T
    nz, ny, nx = ridge_normals[:, 0], ridge_normals[:, 1], ridge_normals[:, 2]
    comps = [
        nz * nz,
        nz * ny,
        nz * nx,
        ny * ny,
        ny * nx,
        nx * nx,
    ]
    T = np.empty((len(zz), 3, 3), dtype=np.float32)
    idx_pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    denom = np.maximum(w_sum[zz, yy, xx], 1e-6)
    for comp, (a, b) in zip(comps, idx_pairs):
        vol = np.zeros((Z, Y, X), dtype=np.float32)
        vol[zz, yy, xx] = comp
        mean_val = (ndimage.uniform_filter(vol, size=3, mode="constant") * 27.0)[zz, yy, xx] / denom
        T[:, a, b] = mean_val
        if a != b:
            T[:, b, a] = mean_val

    evals = np.linalg.eigvalsh(T)
    # Trace(E[n n^T]) = 1, so max eigenvalue in [1/3, 1]. Map linearly or use raw max eig.
    return np.clip(evals[:, 2], 0.0, 1.0).astype(np.float32)


def extract_sheetlet_complex(
    surface_vol: np.ndarray,
    origin_zyx: tuple[int, int, int] = (0, 0, 0),
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray] | None = None,
    config: SheetletConfig | None = None,
) -> SheetletComplex:
    """Extract merger-safe oriented sheetlet atoms and lateral edges from a 3D surface volume."""
    cfg = config or SheetletConfig()
    Z, Y, X = surface_vol.shape
    mask = surface_vol > cfg.surface_threshold
    if not np.any(mask):
        return SheetletComplex(
            origin_zyx=origin_zyx,
            shape_zyx=(Z, Y, X),
            atoms=[],
            lateral_edges=[],
            atom_id_grid=np.full((Z, Y, X), -1, dtype=np.int32),
            merger_mask=np.zeros((Z, Y, X), dtype=bool),
            ridge_mask=np.zeros((Z, Y, X), dtype=bool),
            planarity_grid=np.zeros((Z, Y, X), dtype=np.float32),
            half_thickness_grid=np.zeros((Z, Y, X), dtype=np.float32),
            median_half_thickness=0.0,
            stats={"fg_voxels": 0, "ridge_voxels": 0, "clean_voxels": 0, "merger_voxels": 0},
        )

    # 1. Exact 3D Euclidean distance transform (local sheet half-thickness)
    half_thick = ndimage.distance_transform_edt(mask).astype(np.float32)

    # 2. Smooth scalar sheet field for Hessian normals and directional NMS
    if surface_vol.max() > 1 and len(np.unique(surface_vol)) > 2:
        raw_f = np.where(mask, surface_vol.astype(np.float32) / float(surface_vol.max()), 0.0)
    else:
        raw_f = mask.astype(np.float32)
    field = ndimage.gaussian_filter(
        raw_f, sigma=(cfg.sigma_z, cfg.sigma_xy, cfg.sigma_xy), mode="nearest"
    ).astype(np.float32)

    fg_zyx = np.argwhere(mask)
    fg_normals, fg_planarity, fg_lam0 = _compute_hessian_normals_and_planarity(field, fg_zyx)

    # 3. Directional non-maximum suppression along sheet normal +/- n
    pts_f = fg_zyx.astype(np.float32)
    f0 = field[fg_zyx[:, 0], fg_zyx[:, 1], fg_zyx[:, 2]]
    p_plus = np.clip(pts_f + fg_normals, [0, 0, 0], [Z - 1, Y - 1, X - 1])
    p_minus = np.clip(pts_f - fg_normals, [0, 0, 0], [Z - 1, Y - 1, X - 1])
    f_plus = ndimage.map_coordinates(field, p_plus.T, order=1, mode="nearest")
    f_minus = ndimage.map_coordinates(field, p_minus.T, order=1, mode="nearest")

    is_ridge = (fg_lam0 < -1e-4) & (f0 >= f_plus - 1e-5) & (f0 >= f_minus - 1e-5)
    ridge_idx = np.flatnonzero(is_ridge)
    if len(ridge_idx) == 0:
        return SheetletComplex(
            origin_zyx=origin_zyx,
            shape_zyx=(Z, Y, X),
            atoms=[],
            lateral_edges=[],
            atom_id_grid=np.full((Z, Y, X), -1, dtype=np.int32),
            merger_mask=np.zeros((Z, Y, X), dtype=bool),
            ridge_mask=np.zeros((Z, Y, X), dtype=bool),
            planarity_grid=np.zeros((Z, Y, X), dtype=np.float32),
            half_thickness_grid=half_thick,
            median_half_thickness=0.0,
            stats={"fg_voxels": int(len(fg_zyx)), "ridge_voxels": 0, "clean_voxels": 0, "merger_voxels": 0},
        )

    r_zyx = fg_zyx[ridge_idx]
    r_normals = fg_normals[ridge_idx]
    r_planarity = fg_planarity[ridge_idx]
    r_thick = half_thick[r_zyx[:, 0], r_zyx[:, 1], r_zyx[:, 2]]

    # Sub-voxel quadratic peak refinement along +/- normal
    denom = f_minus[ridge_idx] - 2.0 * f0[ridge_idx] + f_plus[ridge_idx]
    sub_shift = np.where(np.abs(denom) > 1e-6, 0.5 * (f_minus[ridge_idx] - f_plus[ridge_idx]) / denom, 0.0)
    sub_shift = np.clip(sub_shift, -0.5, 0.5).astype(np.float32)
    r_sub_zyx = r_zyx.astype(np.float32) + sub_shift[:, None] * r_normals

    # 4. Local orientation coherence & merger/junction gate
    r_coherence = _compute_local_normal_coherence((Z, Y, X), r_zyx, r_normals)
    median_d = float(np.median(r_thick))
    thick_cap = max(cfg.min_thickness_floor, cfg.max_thickness_ratio * median_d)

    is_clean = (
        (r_planarity >= cfg.min_planarity)
        & (r_coherence >= cfg.min_normal_coherence)
        & (r_thick <= thick_cap)
    )

    ridge_mask = np.zeros((Z, Y, X), dtype=bool)
    ridge_mask[r_zyx[:, 0], r_zyx[:, 1], r_zyx[:, 2]] = True
    merger_mask = np.zeros((Z, Y, X), dtype=bool)
    m_zyx = r_zyx[~is_clean]
    if len(m_zyx) > 0:
        merger_mask[m_zyx[:, 0], m_zyx[:, 1], m_zyx[:, 2]] = True

    planarity_grid = np.zeros((Z, Y, X), dtype=np.float32)
    planarity_grid[fg_zyx[:, 0], fg_zyx[:, 1], fg_zyx[:, 2]] = fg_planarity

    c_idx = np.flatnonzero(is_clean)
    n_clean = len(c_idx)
    if n_clean == 0:
        return SheetletComplex(
            origin_zyx=origin_zyx,
            shape_zyx=(Z, Y, X),
            atoms=[],
            lateral_edges=[],
            atom_id_grid=np.full((Z, Y, X), -1, dtype=np.int32),
            merger_mask=merger_mask,
            ridge_mask=ridge_mask,
            planarity_grid=planarity_grid,
            half_thickness_grid=half_thick,
            median_half_thickness=median_d,
            stats={
                "fg_voxels": int(len(fg_zyx)),
                "ridge_voxels": int(len(r_zyx)),
                "clean_voxels": 0,
                "merger_voxels": int(len(m_zyx)),
            },
        )

    c_zyx = r_zyx[c_idx]
    c_sub_zyx = r_sub_zyx[c_idx]
    c_normals = r_normals[c_idx]
    c_planarity = r_planarity[c_idx]
    c_coherence = r_coherence[c_idx]
    c_thick = r_thick[c_idx]

    # Map clean ridge voxel coordinates -> compact index [0 .. n_clean-1]
    vox_id_grid = np.full((Z, Y, X), -1, dtype=np.int32)
    vox_id_grid[c_zyx[:, 0], c_zyx[:, 1], c_zyx[:, 2]] = np.arange(n_clean, dtype=np.int32)

    # Spatial bucket key per clean ridge voxel for compact sheetlet tiling
    bz = c_zyx[:, 0] // max(1, cfg.tile_size_z)
    by = c_zyx[:, 1] // max(1, cfg.tile_size_xy)
    bx = c_zyx[:, 2] // max(1, cfg.tile_size_xy)
    n_by = (Y // max(1, cfg.tile_size_xy)) + 1
    n_bx = (X // max(1, cfg.tile_size_xy)) + 1
    bucket_id = (bz * n_by + by) * n_bx + bx

    cos_norm_thr = float(np.cos(np.deg2rad(cfg.max_neighbor_normal_angle_deg)))
    sin_tang_thr = float(np.sin(np.deg2rad(cfg.max_tangent_normal_angle_deg)))

    # 5. Vectorized 26-neighbor orientation-consistent adjacency (intra-bucket + cross-bucket)
    intra_u: list[np.ndarray] = []
    intra_v: list[np.ndarray] = []
    cross_u: list[np.ndarray] = []
    cross_v: list[np.ndarray] = []
    cross_align: list[np.ndarray] = []

    for dz, dy, dx in _POS_26_OFFSETS:
        nz_coord = c_zyx[:, 0] + dz
        ny_coord = c_zyx[:, 1] + dy
        nx_coord = c_zyx[:, 2] + dx
        in_b = (
            (nz_coord >= 0) & (nz_coord < Z)
            & (ny_coord >= 0) & (ny_coord < Y)
            & (nx_coord >= 0) & (nx_coord < X)
        )
        src = np.flatnonzero(in_b)
        if len(src) == 0:
            continue
        dst = vox_id_grid[nz_coord[src], ny_coord[src], nx_coord[src]]
        hit = dst >= 0
        if not np.any(hit):
            continue
        src = src[hit]
        dst = dst[hit]

        # Normal alignment up to sign
        n_src = c_normals[src]
        n_dst = c_normals[dst]
        dot_n = np.abs(np.sum(n_src * n_dst, axis=1))
        ok = dot_n >= cos_norm_thr
        if not np.any(ok):
            continue
        src, dst, dot_n = src[ok], dst[ok], dot_n[ok]

        # Tangent orthogonality check: step direction must lie near tangent plane
        step = np.array([dz, dy, dx], dtype=np.float32)
        step /= np.linalg.norm(step)
        t_src = np.abs(c_normals[src] @ step)
        t_dst = np.abs(c_normals[dst] @ step)
        ok_t = (t_src <= sin_tang_thr) & (t_dst <= sin_tang_thr)
        if not np.any(ok_t):
            continue
        src, dst, dot_n = src[ok_t], dst[ok_t], dot_n[ok_t]

        same_b = bucket_id[src] == bucket_id[dst]
        if np.any(same_b):
            intra_u.append(src[same_b])
            intra_v.append(dst[same_b])
        if np.any(~same_b):
            cross_u.append(src[~same_b])
            cross_v.append(dst[~same_b])
            cross_align.append(dot_n[~same_b])

    # Connected components within each spatial bucket -> compact sheetlet atoms
    if intra_u:
        iu = np.concatenate(intra_u)
        iv = np.concatenate(intra_v)
        adj_intra = coo_matrix(
            (np.ones(len(iu) * 2, dtype=np.int8), (np.concatenate([iu, iv]), np.concatenate([iv, iu]))),
            shape=(n_clean, n_clean),
        )
        n_raw_atoms, raw_labels = connected_components(adj_intra, directed=False)
    else:
        n_raw_atoms = n_clean
        raw_labels = np.arange(n_clean, dtype=np.int32)

    # Filter out tiny dust fragments (< min_tile_voxels)
    counts = np.bincount(raw_labels, minlength=n_raw_atoms)
    keep_raw = counts >= cfg.min_tile_voxels
    raw_to_atom = np.full(n_raw_atoms, -1, dtype=np.int32)
    kept_ids = np.flatnonzero(keep_raw)
    raw_to_atom[kept_ids] = np.arange(len(kept_ids), dtype=np.int32)
    vox_atom = raw_to_atom[raw_labels]
    n_atoms = len(kept_ids)

    atom_id_grid = np.full((Z, Y, X), -1, dtype=np.int32)
    valid_vox = vox_atom >= 0
    atom_id_grid[c_zyx[valid_vox, 0], c_zyx[valid_vox, 1], c_zyx[valid_vox, 2]] = vox_atom[valid_vox]

    if n_atoms == 0:
        return SheetletComplex(
            origin_zyx=origin_zyx,
            shape_zyx=(Z, Y, X),
            atoms=[],
            lateral_edges=[],
            atom_id_grid=atom_id_grid,
            merger_mask=merger_mask,
            ridge_mask=ridge_mask,
            planarity_grid=planarity_grid,
            half_thickness_grid=half_thick,
            median_half_thickness=median_d,
            stats={
                "fg_voxels": int(len(fg_zyx)),
                "ridge_voxels": int(len(r_zyx)),
                "clean_voxels": int(n_clean),
                "merger_voxels": int(len(m_zyx)),
                "atoms": 0,
            },
        )

    # 6. Aggregate atom geometry (medoid centroid + principal normal via n n^T)
    order = np.argsort(vox_atom[valid_vox], kind="mergesort")
    v_idx_sorted = np.flatnonzero(valid_vox)[order]
    atom_sorted = vox_atom[v_idx_sorted]
    splits = np.searchsorted(atom_sorted, np.arange(n_atoms + 1))

    oz, oy, ox = origin_zyx
    origin_vec = np.array([oz, oy, ox], dtype=np.float64)

    atom_centroids = np.zeros((n_atoms, 3), dtype=np.float64)
    atom_normals = np.zeros((n_atoms, 3), dtype=np.float64)
    atom_points: list[np.ndarray] = []
    atom_local_idx: list[np.ndarray] = []
    atom_areas = np.zeros(n_atoms, dtype=np.int32)
    atom_plan = np.zeros(n_atoms, dtype=np.float64)
    atom_coh = np.zeros(n_atoms, dtype=np.float64)
    atom_ht = np.zeros(n_atoms, dtype=np.float64)

    for aid in range(n_atoms):
        s0, s1 = int(splits[aid]), int(splits[aid + 1])
        members = v_idx_sorted[s0:s1]
        pts_global = c_sub_zyx[members].astype(np.float64) + origin_vec[None, :]
        loc_idx = c_zyx[members].astype(np.int32)
        ns = c_normals[members].astype(np.float64)

        # Medoid: closest actual ridge point to arithmetic mean (guaranteed ON sheet!)
        mean_p = pts_global.mean(axis=0)
        d2 = np.sum((pts_global - mean_p[None, :]) ** 2, axis=1)
        medoid = pts_global[int(np.argmin(d2))]

        # Principal normal of orientation tensor sum(n n^T) (sign-invariant!)
        M = ns.T @ ns
        _, evecs = np.linalg.eigh(M)
        n_vec = evecs[:, 2]
        n_vec /= max(float(np.linalg.norm(n_vec)), 1e-12)

        atom_centroids[aid] = medoid
        atom_normals[aid] = n_vec
        atom_points.append(pts_global.astype(np.float32))
        atom_local_idx.append(loc_idx)
        atom_areas[aid] = len(members)
        atom_plan[aid] = float(c_planarity[members].mean())
        atom_coh[aid] = float(c_coherence[members].mean())
        atom_ht[aid] = float(c_thick[members].mean())

    # 7. Aggregate cross-bucket lateral edges E_same between atoms
    pair_contacts: dict[tuple[int, int], list[float]] = {}
    if cross_u:
        cu = vox_atom[np.concatenate(cross_u)]
        cv = vox_atom[np.concatenate(cross_v)]
        ca = np.concatenate(cross_align)
        ok_p = (cu >= 0) & (cv >= 0) & (cu != cv)
        cu, cv, ca = cu[ok_p], cv[ok_p], ca[ok_p]
        lo = np.minimum(cu, cv)
        hi = np.maximum(cu, cv)
        # Group efficiently by encoded key
        keys = lo.astype(np.int64) * n_atoms + hi.astype(np.int64)
        k_ord = np.argsort(keys, kind="mergesort")
        keys_s = keys[k_ord]
        ca_s = ca[k_ord]
        uniq_k, first_i, cnts = np.unique(keys_s, return_index=True, return_counts=True)
        for uk, fi, cnt in zip(uniq_k, first_i, cnts):
            u_id = int(uk // n_atoms)
            v_id = int(uk % n_atoms)
            # Check atom-level normal consistency (up to sign)
            atom_align = abs(float(np.dot(atom_normals[u_id], atom_normals[v_id])))
            if atom_align < cos_norm_thr:
                continue
            mean_vox_align = float(ca_s[fi : fi + cnt].mean())
            pair_contacts[(u_id, v_id)] = [int(cnt), min(atom_align, mean_vox_align)]

    # 8. Build lateral connected components & propagate globally coherent outward normals!
    #    Normal transport along the maximum-contact spanning forest preserves consistent
    #    recto-facing side even through >90 deg folds!
    adj_lat: list[list[tuple[int, float]]] = [[] for _ in range(n_atoms)]
    for (u_id, v_id), (cnt, align) in pair_contacts.items():
        w_edge = float(cnt) * align
        adj_lat[u_id].append((v_id, w_edge))
        adj_lat[v_id].append((u_id, w_edge))

    comp_id = np.full(n_atoms, -1, dtype=np.int32)
    cur_comp = 0
    for start in range(n_atoms):
        if comp_id[start] >= 0:
            continue
        # BFS/Prim-like coherent orientation propagation across this sheet component
        comp_nodes: list[int] = [start]
        comp_id[start] = cur_comp
        q = deque([start])
        while q:
            u = q.popleft()
            # Sort neighbors descending by weight for deterministic max-weight propagation
            for v, _w in sorted(adj_lat[u], key=lambda item: (-item[1], item[0])):
                if comp_id[v] >= 0:
                    continue
                if float(np.dot(atom_normals[u], atom_normals[v])) < 0.0:
                    atom_normals[v] = -atom_normals[v]
                comp_id[v] = cur_comp
                comp_nodes.append(v)
                q.append(v)

        # Orient entire coherent component outward relative to umbilicus (or +y/+x fallback)
        if umbilicus_fn is not None:
            pts_c = atom_centroids[comp_nodes]
            umb_yx = umbilicus_fn(pts_c[:, 0])
            rad_yx = pts_c[:, 1:3] - umb_yx
            rad_norm = np.linalg.norm(rad_yx, axis=1, keepdims=True)
            rad_unit = np.divide(rad_yx, np.maximum(rad_norm, 1e-6))
            # Area-weighted radial vote so the broad non-folded sheet orients any small fold!
            dots = np.sum(atom_normals[comp_nodes, 1:3] * rad_unit, axis=1)
            vote = float(np.sum(dots * atom_areas[comp_nodes]))
            if vote < 0.0:
                atom_normals[comp_nodes] = -atom_normals[comp_nodes]
        else:
            # Deterministic canonical orientation when no umbilicus is given: align with global centroid
            roi_center = origin_vec + np.array([Z / 2.0, Y / 2.0, X / 2.0])
            rad_yx = atom_centroids[comp_nodes, 1:3] - roi_center[1:3]
            rad_norm = np.linalg.norm(rad_yx, axis=1, keepdims=True)
            rad_unit = np.divide(rad_yx, np.maximum(rad_norm, 1e-6))
            vote = float(np.sum(np.sum(atom_normals[comp_nodes, 1:3] * rad_unit, axis=1) * atom_areas[comp_nodes]))
            if vote < 0.0:
                atom_normals[comp_nodes] = -atom_normals[comp_nodes]
        cur_comp += 1

    # Compute umbilicus polar coordinates (theta, radius) for each atom
    thetas = np.zeros(n_atoms, dtype=np.float64)
    radii = np.zeros(n_atoms, dtype=np.float64)
    if umbilicus_fn is not None:
        umb_yx = umbilicus_fn(atom_centroids[:, 0])
        dy = atom_centroids[:, 1] - umb_yx[:, 0]
        dx = atom_centroids[:, 2] - umb_yx[:, 1]
        thetas = np.arctan2(dy, dx)
        radii = np.hypot(dy, dx)

    # Finalize atoms and lateral edges (checking oriented normal dot > 0 after transport)
    atoms: list[SheetletAtom] = []
    for aid in range(n_atoms):
        atoms.append(
            SheetletAtom(
                atom_id=aid,
                component_id=int(comp_id[aid]),
                centroid_zyx=atom_centroids[aid],
                normal_zyx=atom_normals[aid],
                points_zyx=atom_points[aid],
                local_indices_zyx=atom_local_idx[aid],
                area_voxels=int(atom_areas[aid]),
                mean_planarity=float(atom_plan[aid]),
                mean_coherence=float(atom_coh[aid]),
                mean_half_thickness=float(atom_ht[aid]),
                umbilicus_theta=float(thetas[aid]),
                umbilicus_radius=float(radii[aid]),
            )
        )

    lateral_edges: list[LateralEdge] = []
    for (u_id, v_id), (cnt, align) in sorted(pair_contacts.items()):
        oriented_dot = float(np.dot(atom_normals[u_id], atom_normals[v_id]))
        if oriented_dot < cos_norm_thr:
            continue
        mean_p = 0.5 * (atom_plan[u_id] + atom_plan[v_id])
        mean_c = 0.5 * (atom_coh[u_id] + atom_coh[v_id])
        # Calibrated onto [0, 1] matching cross-sheet edge confidence so cohomology
        # cuts narrow/weak lateral sheet-switch bridges rather than clean cross-sheet rays!
        contact_factor = min(1.0, float(cnt) / 28.0)
        conf = float(contact_factor * (oriented_dot ** 2) * mean_p * mean_c)
        lateral_edges.append(
            LateralEdge(
                u=u_id,
                v=v_id,
                contact_voxels=int(cnt),
                normal_alignment=oriented_dot,
                mean_planarity=float(mean_p),
                confidence=conf,
            )
        )

    return SheetletComplex(
        origin_zyx=origin_zyx,
        shape_zyx=(Z, Y, X),
        atoms=atoms,
        lateral_edges=lateral_edges,
        atom_id_grid=atom_id_grid,
        merger_mask=merger_mask,
        ridge_mask=ridge_mask,
        planarity_grid=planarity_grid,
        half_thickness_grid=half_thick,
        median_half_thickness=median_d,
        stats={
            "fg_voxels": int(len(fg_zyx)),
            "ridge_voxels": int(len(r_zyx)),
            "clean_voxels": int(n_clean),
            "merger_voxels": int(len(m_zyx)),
            "merger_fraction": float(len(m_zyx) / max(len(r_zyx), 1)),
            "atoms": int(n_atoms),
            "lateral_edges": int(len(lateral_edges)),
            "sheet_components": int(cur_comp),
            "median_half_thickness": float(median_d),
        },
    )
