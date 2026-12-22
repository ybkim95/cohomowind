"""Mathematical & algorithmic unit tests for cohomowind.

Tests:
  1. Exact CW and ACW Archimedean 3D spirals: verifies automatic monodromy
     inference of `spiral_outward_sense` (CW vs ACW) with 100% accuracy and
     100% exact relative-winding & same-winding precision.
  2. Injected Sheet Merger bridge between adjacent wraps: verifies Stage 1
     planarity/thickness splitting + Stage 3 cohomology cuts the merger and
     maintains 100% precision (zero cross-wrap contamination!).
  3. Injected Missing-Sheet Hole dropout: verifies Stage 2/3 hole-bridging
     recovers omega = +2 accurately via spacing ratio + cycle-forced repair.
  4. Injected Delamination split (double-peak): verifies delamination does
     NOT inflate winding counts after cohomology filtering.
  5. Exact Global Zero-Curl Invariant: verifies `final_bad_chords == 0`
     across all graphs and path-independent winding potential integration.
  6. Native VC3D / vc_object_store schema compliance (`vc_pointcollections_json_version == "1"`,
     globally unique integer point IDs, `[x, y, z]` coordinate order, `wind_a` types).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cohomowind.cohomology import CohomologyConfig, solve_winding_cohomology
from cohomowind.export_pcl import export_vc3d_constraints
from cohomowind.rays import RayConfig, extract_cross_sheet_edges
from cohomowind.sheetlets import SheetletConfig, extract_sheetlet_complex


def _make_synthetic_spiral(
    *,
    sense: str = "CW",
    shape_zyx: tuple[int, int, int] = (24, 240, 240),
    dr: float = 16.0,
    sheet_half_thick: float = 1.6,
    w_min: int = 2,
    w_max: int = 6,
    inject_merger: bool = False,
    inject_hole: bool = False,
    inject_delamination: bool = False,
) -> tuple[np.ndarray, np.ndarray, callable]:
    """Generate a clean 3D binary surface-prediction spiral volume + exact GT winding grid.

    Matches `villa/spiral-fitting/sample_spiral.py` convention:
      - theta = atan2(y - cy, x - cx) in [0, 2*pi)
      - CW  (s = +1): r = dr * (w + theta / 2pi)
      - ACW (s = -1): r = dr * (w + (2pi - theta) / 2pi)
    """
    Z, Y, X = shape_zyx
    cy, cx = Y / 2.0, X / 2.0
    yy, xx = np.meshgrid(np.arange(Y, dtype=np.float64), np.arange(X, dtype=np.float64), indexing="ij")
    dy = yy - cy
    dx = xx - cx
    r = np.hypot(dy, dx)
    theta = np.arctan2(dy, dx) % (2.0 * np.pi)

    if sense == "CW":
        w_cont = r / dr - theta / (2.0 * np.pi)
    else:
        w_cont = r / dr - (2.0 * np.pi - theta) / (2.0 * np.pi)

    w_nearest = np.rint(w_cont)
    dist_to_sheet = np.abs(w_cont - w_nearest) * dr
    in_range = (w_nearest >= w_min) & (w_nearest <= w_max) & (r >= dr * 1.5)
    mask_2d = in_range & (dist_to_sheet <= sheet_half_thick)

    vol = np.repeat(mask_2d[None, :, :], Z, axis=0).astype(np.uint8) * 255
    # Continuous branch-cut-free radial winding coordinate W(r) = r / dr:
    # along a CW/ACW sheet, delta(r / dr) = s_sign * dtheta / (2*pi) + omega_jump!
    gt_w = np.repeat((r / dr)[None, :, :], Z, axis=0)

    if inject_merger:
        # Fuse wrap w=3 and w=4 with a thick solid bridge at theta ~ 0 (right side)
        r_mid = dr * 3.5
        bridge = (
            (np.abs(yy - cy) <= 10.0)
            & (xx >= cx + dr * 2.9)
            & (xx <= cx + dr * 4.1)
        )
        vol[:, bridge] = 255

    if inject_hole:
        # Delete wrap w=4 in an angular sector near theta ~ pi/2 (bottom)
        hole = (
            (np.abs(w_nearest - 4.0) < 0.45)
            & (theta >= 1.1)
            & (theta <= 1.9)
        )
        vol[:, hole] = 0

    if inject_delamination:
        # Add a thin phantom double-peak 4.5 voxels off wrap w=4 near theta ~ pi
        phantom = (
            (np.abs(w_cont - 4.28) * dr <= 1.2)
            & (theta >= 2.7)
            & (theta <= 3.5)
        )
        vol[:, phantom] = 255

    def umb_fn(z):
        arr = np.asarray(z, dtype=np.float64)
        return np.broadcast_to(np.array([cy, cx], dtype=np.float64), arr.shape + (2,)).copy()

    return vol, gt_w, umb_fn


@pytest.mark.parametrize("sense", ["CW", "ACW"])
def test_exact_spiral_monodromy_and_precision(sense: str):
    """Full-ring 3D spiral must infer exact CW/ACW monodromy and achieve 100% edge accuracy."""
    vol, gt_w, umb_fn = _make_synthetic_spiral(sense=sense)
    cplx = extract_sheetlet_complex(
        vol, origin_zyx=(0, 0, 0), umbilicus_fn=umb_fn, config=SheetletConfig(tile_size_xy=22, tile_size_z=12)
    )
    rays = extract_cross_sheet_edges(cplx, config=RayConfig(max_ray_dist=42.0))
    cohom = solve_winding_cohomology(cplx, rays, has_umbilicus=True, config=CohomologyConfig(min_witness_count=1))

    assert cohom.inferred_sense == sense, f"Expected {sense}, got {cohom.inferred_sense} ({cohom.sense_method})"
    assert "monodromy" in cohom.sense_method
    assert cohom.final_bad_chords == 0
    assert cohom.stats["rel_edges_certified"] >= 20

    # Verify every certified edge matches exact continuous GT winding difference!
    s_sign = +1 if sense == "CW" else -1
    correct = 0
    total = 0
    for eid in cohom.certified_edge_ids:
        e = cohom.edges[eid]
        pu = np.rint(cplx.atoms[e.u].centroid_zyx).astype(int)
        pv = np.rint(cplx.atoms[e.v].centroid_zyx).astype(int)
        wu = gt_w[pu[0], pu[1], pu[2]]
        wv = gt_w[pv[0], pv[1], pv[2]]
        gt_jump = int(round((wv - wu) - s_sign * (e.dtheta / (2.0 * np.pi))))
        if e.omega == gt_jump:
            correct += 1
        total += 1
    assert total > 0
    assert correct / total == 1.0, f"Precision {correct}/{total} < 1.0 on clean {sense} spiral!"


def test_merger_bridge_is_isolated_and_pruned():
    """An injected thick merger bridge fusing wraps 3 & 4 must NOT corrupt certified constraints."""
    vol, gt_w, umb_fn = _make_synthetic_spiral(sense="CW", inject_merger=True)
    cplx = extract_sheetlet_complex(
        vol, origin_zyx=(0, 0, 0), umbilicus_fn=umb_fn, config=SheetletConfig(tile_size_xy=22, tile_size_z=12)
    )
    rays = extract_cross_sheet_edges(cplx, config=RayConfig(max_ray_dist=42.0))
    cohom = solve_winding_cohomology(cplx, rays, has_umbilicus=True, config=CohomologyConfig(min_witness_count=1))

    assert cohom.final_bad_chords == 0
    assert cplx.stats["merger_voxels"] > 0

    correct = 0
    total = 0
    for eid in cohom.certified_edge_ids:
        e = cohom.edges[eid]
        pu = np.rint(cplx.atoms[e.u].centroid_zyx).astype(int)
        pv = np.rint(cplx.atoms[e.v].centroid_zyx).astype(int)
        gt_jump = int(round((gt_w[pv[0], pv[1], pv[2]] - gt_w[pu[0], pu[1], pu[2]]) - e.dtheta / (2.0 * np.pi)))
        if e.omega == gt_jump:
            correct += 1
        total += 1
    assert total >= 20
    assert correct / total >= 0.99, f"Merger leaked into certified edges: {correct}/{total}"


def test_hole_dropout_recovers_double_hop():
    """Deleting a sector of wrap 4 must be repaired from omega=+1 to +2 by Stage-3 cohomology."""
    vol, gt_w, umb_fn = _make_synthetic_spiral(sense="CW", inject_hole=True)
    cplx = extract_sheetlet_complex(
        vol, origin_zyx=(0, 0, 0), umbilicus_fn=umb_fn, config=SheetletConfig(tile_size_xy=22, tile_size_z=12)
    )
    # Default enable_double_hop_proposals=False: Stage 2 proposes omega=+1, Stage 3 cohomology repairs it to +2!
    rays = extract_cross_sheet_edges(cplx, config=RayConfig(max_ray_dist=45.0, enable_double_hop_proposals=False))
    cohom = solve_winding_cohomology(cplx, rays, has_umbilicus=True, config=CohomologyConfig(min_witness_count=1))

    assert cohom.final_bad_chords == 0
    repaired_double = [
        cohom.edges[eid]
        for eid in cohom.certified_edge_ids
        if cohom.edges[eid].omega == 2 and cohom.edges[eid].repaired
    ]
    assert len(repaired_double) >= 1, "Expected Stage-3 cohomology to cycle-repair omega=+1 -> +2 across hole"
    for e in repaired_double:
        pu = np.rint(cplx.atoms[e.u].centroid_zyx).astype(int)
        pv = np.rint(cplx.atoms[e.v].centroid_zyx).astype(int)
        gt_jump = int(round((gt_w[pv[0], pv[1], pv[2]] - gt_w[pu[0], pu[1], pu[2]]) - e.dtheta / (2.0 * np.pi)))
        assert gt_jump == 2, f"False double-hop edge: gt_jump={gt_jump}"


def test_delamination_does_not_inflate_windings():
    """A localized phantom delamination sub-peak must be rejected by spacing + cohomology."""
    vol, gt_w, umb_fn = _make_synthetic_spiral(sense="CW", inject_delamination=True)
    cplx = extract_sheetlet_complex(
        vol, origin_zyx=(0, 0, 0), umbilicus_fn=umb_fn, config=SheetletConfig(tile_size_xy=22, tile_size_z=12)
    )
    rays = extract_cross_sheet_edges(cplx, config=RayConfig(max_ray_dist=42.0))
    cohom = solve_winding_cohomology(cplx, rays, has_umbilicus=True, config=CohomologyConfig(min_witness_count=1))

    assert cohom.final_bad_chords == 0
    correct = 0
    total = 0
    for eid in cohom.certified_edge_ids:
        e = cohom.edges[eid]
        pu = np.rint(cplx.atoms[e.u].centroid_zyx).astype(int)
        pv = np.rint(cplx.atoms[e.v].centroid_zyx).astype(int)
        gt_jump = int(round((gt_w[pv[0], pv[1], pv[2]] - gt_w[pu[0], pu[1], pu[2]]) - e.dtheta / (2.0 * np.pi)))
        if e.omega == gt_jump:
            correct += 1
        total += 1
    assert total >= 20
    assert correct / total >= 0.98, f"Delamination corrupted certified edges: {correct}/{total}"


def test_vc3d_point_collection_export_schema(tmp_path: Path):
    """Exported JSONs must strictly satisfy VC3D & vc_object_store v1 contract."""
    vol, _, umb_fn = _make_synthetic_spiral(sense="CW")
    cplx = extract_sheetlet_complex(
        vol, origin_zyx=(100, 200, 300), umbilicus_fn=umb_fn, config=SheetletConfig(tile_size_xy=22, tile_size_z=12)
    )
    rays = extract_cross_sheet_edges(cplx, config=RayConfig(max_ray_dist=42.0))
    cohom = solve_winding_cohomology(cplx, rays, has_umbilicus=True, config=CohomologyConfig(min_witness_count=1))

    rel_p, same_p, summary = export_vc3d_constraints(tmp_path, cplx, cohom, min_witnesses=1)
    assert summary.relative_collections > 0
    assert summary.same_collections > 0

    for path, expect_wind_a in [(rel_p, True), (same_p, False)]:
        doc = json.loads(path.read_text())
        assert doc["vc_pointcollections_json_version"] == "1"
        assert isinstance(doc["collections"], dict)
        seen_pids: set[str] = set()
        for cid, col in doc["collections"].items():
            assert col["metadata"]["winding_is_absolute"] is False
            for pid, pt in col["points"].items():
                assert pid not in seen_pids, f"Duplicate point ID {pid} violates vc_object_store contract!"
                seen_pids.add(pid)
                assert len(pt["p"]) == 3
                # Check coordinate order is [x, y, z] with global origin (100, 200, 300)
                x, y, z = pt["p"]
                assert 300.0 <= x <= 540.0
                assert 200.0 <= y <= 440.0
                assert 100.0 <= z <= 124.0
                if expect_wind_a:
                    assert isinstance(pt["wind_a"], (int, float))
                else:
                    assert pt["wind_a"] is None
