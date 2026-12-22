"""CLI entrypoint for cohomowind: extract homology-certified winding constraints from OME-Zarr."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cohomowind.cohomology import CohomologyConfig, solve_winding_cohomology
from cohomowind.export_pcl import export_vc3d_constraints
from cohomowind.io_zarr import StreamingZarrVolume, load_umbilicus_fn
from cohomowind.rays import RayConfig, extract_cross_sheet_edges
from cohomowind.sheetlets import SheetletConfig, extract_sheetlet_complex


def parse_roi(spec: str) -> tuple[int, int, int, int, int, int]:
    parts = [int(x.strip()) for x in spec.split(",")]
    if len(parts) != 6:
        raise argparse.ArgumentTypeError("ROI must be z0,z1,y0,y1,x0,x1")
    return tuple(parts)  # type: ignore[return-value]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cohomowind",
        description="Homology-certified automated relative/same-winding constraint extractor for Vesuvius scrolls.",
    )
    parser.add_argument("--surface-zarr", required=True, help="Local path or HTTPS URL to surface prediction Zarr level (e.g. .../0)")
    parser.add_argument("--ct-zarr", default=None, help="Optional local path or HTTPS URL to matching CT Zarr level")
    parser.add_argument("--umbilicus", default=None, help="Optional local path or HTTPS URL to VC3D umbilicus.json")
    parser.add_argument("--umbilicus-scale", type=float, default=1.0, help="Coordinate scale factor applied to umbilicus control points")
    parser.add_argument("--roi", required=True, type=parse_roi, help="3D ROI as z0,z1,y0,y1,x0,x1")
    parser.add_argument("--out-dir", required=True, help="Output directory for relative_windings.json, same_windings.json, and report.json")
    parser.add_argument("--cache-dir", default=None, help="Optional local cache directory for remote HTTP/S3 chunks")
    parser.add_argument("--min-witnesses", type=int, default=1, help="Minimum independent zero-curl cycle witnesses per certified edge (default: 1)")
    parser.add_argument("--sense", choices=["CW", "ACW"], default=None, help="Optional manual spiral_outward_sense override (default: auto-infer)")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    z0, z1, y0, y1, x0, x1 = args.roi
    surf_reader = StreamingZarrVolume(args.surface_zarr, cache_dir=args.cache_dir)
    surf_vol = surf_reader.read_roi(z0, z1, y0, y1, x0, x1)

    ct_vol = None
    if args.ct_zarr:
        ct_reader = StreamingZarrVolume(args.ct_zarr, cache_dir=args.cache_dir)
        ct_vol = ct_reader.read_roi(z0, z1, y0, y1, x0, x1)

    umb_fn = None
    if args.umbilicus:
        umb_fn = load_umbilicus_fn(args.umbilicus, coord_scale=args.umbilicus_scale, cache_dir=args.cache_dir)

    t_io = time.perf_counter()
    cplx = extract_sheetlet_complex(surf_vol, origin_zyx=(z0, y0, x0), umbilicus_fn=umb_fn, config=SheetletConfig())
    t_s1 = time.perf_counter()
    rays = extract_cross_sheet_edges(cplx, ct_vol=ct_vol, config=RayConfig())
    t_s2 = time.perf_counter()
    cohom = solve_winding_cohomology(
        cplx,
        rays,
        has_umbilicus=umb_fn is not None,
        config=CohomologyConfig(forced_sense=args.sense, min_witness_count=args.min_witnesses),
    )
    t_s3 = time.perf_counter()

    out_dir = Path(args.out_dir)
    rel_path, same_path, exp_summary = export_vc3d_constraints(
        out_dir, cplx, cohom, min_witnesses=args.min_witnesses
    )
    t_end = time.perf_counter()

    report = {
        "roi_zyx": [z0, z1, y0, y1, x0, x1],
        "inferred_spiral_outward_sense": cohom.inferred_sense,
        "sense_method": cohom.sense_method,
        "sense_confidence": round(cohom.sense_confidence, 4),
        "sheetlet_stats": cplx.stats,
        "ray_stats": rays.stats,
        "cohomology_stats": cohom.stats,
        "export_summary": exp_summary.__dict__,
        "timing_sec": {
            "io": round(t_io - t0, 3),
            "stage1_sheetlets": round(t_s1 - t_io, 3),
            "stage2_rays": round(t_s2 - t_s1, 3),
            "stage3_cohomology": round(t_s3 - t_s2, 3),
            "stage4_export": round(t_end - t_s3, 3),
            "compute_total": round(t_end - t_io, 3),
        },
        "outputs": {
            "relative_windings_json": str(rel_path),
            "same_windings_json": str(same_path),
        },
    }
    (out_dir / "cohomowind_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
