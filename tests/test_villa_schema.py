"""Integration tests verifying strict schema compatibility with ScrollPrize/villa.

Checks:
  1. Exported relative_windings.json and same_windings.json strictly match
     `vc_pointcollections_json_version: "1"` as parsed by VC3D (`PointCollections.cpp`)
     and `vc_object_store` (`PointCollectionInput.cpp` / `test_source_repairs.py`):
     - globally unique integer point IDs across all collections
     - finite [x, y, z] 3-vectors in `p`
     - numeric or null `wind_a`
     - boolean `metadata.winding_is_absolute`
  2. Exported JSONs round-trip cleanly through `villa/spiral-fitting/pcl_views.py`
     expectations (distinguishing relative_windings vs same_windings by `wind_a`).
  3. Umbilicus reader matches `villa/spiral-fitting/umbilicus.py` inside the control
     point range while safely clamping endpoints outside (preventing #2239 blowup).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cohomowind.io_zarr import load_umbilicus_fn, write_vc3d_point_collections


def test_point_collection_document_matches_vc_object_store_contract(tmp_path: Path):
    rel_path = tmp_path / "relative_windings.json"
    same_path = tmp_path / "same_windings.json"

    write_vc3d_point_collections(
        rel_path,
        [
            {
                "name": "rel_chain_1",
                "points_zyx": np.array([[100.0, 200.0, 300.0], [100.0, 215.0, 300.0], [100.0, 230.0, 300.0]]),
                "windings": [0.0, 1.0, 2.0],
            },
            {
                "name": "rel_chain_2",
                "points_zyx": np.array([[110.0, 200.0, 300.0], [110.0, 216.0, 300.0]]),
                "windings": [0.0, 1.0],
            },
        ],
        winding_is_absolute=False,
    )
    write_vc3d_point_collections(
        same_path,
        [
            {
                "name": "same_chain_1",
                "points_zyx": np.array([[100.0, 200.0, 300.0], [100.0, 200.0, 320.0], [100.0, 200.0, 340.0]]),
                "windings": None,
            }
        ],
        winding_is_absolute=False,
    )

    rel_doc = json.loads(rel_path.read_text())
    assert rel_doc["vc_pointcollections_json_version"] == "1"
    all_ids = []
    for col in rel_doc["collections"].values():
        assert col["metadata"]["winding_is_absolute"] is False
        for pid, pt in col["points"].items():
            int_pid = int(pid)
            assert int_pid > 0
            all_ids.append(int_pid)
            assert isinstance(pt["p"], list) and len(pt["p"]) == 3
            assert all(isinstance(v, (int, float)) and np.isfinite(v) for v in pt["p"])
            assert isinstance(pt["wind_a"], (int, float))
    # Globally unique point IDs across ALL collections in the document (vc_object_store requirement!)
    assert len(all_ids) == len(set(all_ids)) == 5
    # Verify ZYX -> XYZ coordinate conversion on point 1
    assert rel_doc["collections"]["1"]["points"]["1"]["p"] == [300.0, 200.0, 100.0]

    same_doc = json.loads(same_path.read_text())
    assert same_doc["vc_pointcollections_json_version"] == "1"
    for col in same_doc["collections"].values():
        assert col["metadata"]["winding_is_absolute"] is False
        for pt in col["points"].values():
            assert pt["wind_a"] is None


def test_umbilicus_matches_villa_interior_and_clamps_endpoints(tmp_path: Path):
    umb_path = tmp_path / "umbilicus.json"
    umb_path.write_text(
        json.dumps(
            {
                "control_points": [
                    {"x": 100.0, "y": 200.0, "z": 10.0},
                    {"x": 120.0, "y": 240.0, "z": 30.0},
                ]
            }
        )
    )
    fn = load_umbilicus_fn(umb_path, coord_scale=1.0, clamp_ends=True)
    # Exact midpoint interpolation (matches villa/spiral-fitting/umbilicus.py)
    np.testing.assert_allclose(fn(20.0), [220.0, 110.0], atol=1e-6)
    # Endpoint clamping outside control points (matches VC3D & fixes #2239)
    np.testing.assert_allclose(fn(0.0), [200.0, 100.0], atol=1e-6)
    np.testing.assert_allclose(fn(100.0), [240.0, 120.0], atol=1e-6)
