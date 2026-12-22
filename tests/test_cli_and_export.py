"""End-to-end CLI and local-Zarr integration test for cohomowind."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import zarr

from cohomowind.cli import main as cli_main


def test_cli_end_to_end_on_local_zarr(tmp_path: Path):
    """Verify `cohomowind` CLI runs end-to-end on a local Zarr v2 surface volume and exports VC3D JSONs."""
    # Build a synthetic CW 3D spiral in local Zarr v2 format
    Z, Y, X = 18, 220, 220
    cy, cx = Y / 2.0, X / 2.0
    yy, xx = np.meshgrid(np.arange(Y, dtype=np.float64), np.arange(X, dtype=np.float64), indexing="ij")
    r = np.hypot(yy - cy, xx - cx)
    th = np.arctan2(yy - cy, xx - cx) % (2.0 * np.pi)
    dr = 16.0
    w_cont = r / dr - th / (2.0 * np.pi)
    w_near = np.rint(w_cont)
    mask2d = (w_near >= 2) & (w_near <= 5) & (r >= dr * 1.5) & (np.abs(w_cont - w_near) * dr <= 1.6)
    vol = np.repeat(mask2d[None, :, :], Z, axis=0).astype(np.uint8) * 255

    surf_dir = tmp_path / "m7.zarr" / "0"
    arr = zarr.create_array(
        store=str(surf_dir),
        shape=vol.shape,
        chunks=(18, 110, 110),
        dtype=np.uint8,
        zarr_format=2,
    )
    arr[:] = vol

    umb_path = tmp_path / "umbilicus.json"
    umb_path.write_text(
        json.dumps(
            {
                "control_points": [
                    {"x": cx, "y": cy, "z": 0.0},
                    {"x": cx, "y": cy, "z": float(Z - 1)},
                ]
            }
        )
    )

    out_dir = tmp_path / "out"
    rc = cli_main(
        [
            "--surface-zarr",
            str(surf_dir),
            "--umbilicus",
            str(umb_path),
            "--roi",
            f"0,{Z},0,{Y},0,{X}",
            "--out-dir",
            str(out_dir),
            "--min-witnesses",
            "1",
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "cohomowind_report.json").read_text())
    assert report["inferred_spiral_outward_sense"] == "CW"
    assert report["cohomology_stats"]["final_bad_chords"] == 0
    assert (out_dir / "relative_windings.json").is_file()
    assert (out_dir / "same_windings.json").is_file()
    assert report["export_summary"]["relative_collections"] > 0
    assert report["export_summary"]["same_collections"] > 0
