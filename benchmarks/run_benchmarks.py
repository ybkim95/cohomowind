"""Comprehensive 4-scroll real-data benchmark & side-by-side figure suite for cohomowind.

Evaluates cohomowind head-to-head against:
  - Baseline 1: Naive radial umbilicus ray-casting on m7 (1-hop and multi-hop)
  - Baseline 2: Raw 26-connected components on m7 (same-winding purity)
  - Ablation  : Stage 1 + Stage 2 local normal-ray transport WITHOUT Stage 3 Hodge-L1 cohomology
  - cohomowind: Full Stage 1 (merger-safe sheetlets) + Stage 2 (normal rays + CT trough) +
                Stage 3 (2-Tier Global Hodge-L1 Cellular Z-Cohomology + witness certification)

Real AWS S3 Open Data scrolls benchmarked (zero synthetic toys):
  1. PHerc0139 (9.362 um, 113 keV, ACW) - Inner 12-wrap stack w023..w034 (z=4500..4532)
  2. PHerc0139 (9.362 um, 113 keV, ACW) - Outer  8-wrap stack w047..w054 (z=4500..4532, west flank)
  3. PHercParis4 / Scroll 1 (9.6 um L2, 78 keV, CW) - Continuous 10-wrap GT w028-037 (z=10000..10032)
  4. PHerc1447 (8.64 um, 116 keV) - Clean control block w058 / w060 / w062 (delta_w = +2, +4 multi-hop)
  5. PHerc0332 / Scroll 4 (9.6 um L2, 78 keV, unread Grand Prize scroll) - Full-ring monodromy +
     production VC3D relative_windings.json & same_windings.json export!
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cohomowind.baselines import (
    BaselinePair,
    naive_radial_raycast_baseline,
    naive_radial_raycast_multihop,
    raw_cc_same_winding_baseline,
)
from cohomowind.cohomology import CohomologyConfig, solve_winding_cohomology
from cohomowind.eval_gt import (
    WindingGroundTruth,
    build_gt_from_multiwrap_meshes,
    build_gt_from_single_winding_meshes,
    evaluate_multihop_potential,
    evaluate_pairs_against_gt,
)
from cohomowind.export_pcl import export_vc3d_constraints
from cohomowind.io_zarr import (
    S3_BASE_URL,
    StreamingZarrVolume,
    load_tifxyz,
    load_umbilicus_fn,
)
from cohomowind.rays import RayConfig, extract_cross_sheet_edges
from cohomowind.sheetlets import SheetletConfig, extract_sheetlet_complex
from cohomowind.visualize import render_side_by_side_comparison

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data_cache"
FIG_DIR = ROOT / "benchmarks" / "figures"
EXPORT_DIR = ROOT / "benchmarks" / "exports"
META_PATH = ROOT / "metadata.min.json"


def _eval_multihop_pairs(
    pairs: list[BaselinePair],
    gt: WindingGroundTruth,
    *,
    max_dist: float = 4.0,
    sense_sign: int = +1,
    umbilicus_fn=None,
) -> dict[str, dict[str, float]]:
    """Bin multi-hop predicted pairs (e.g. naive radial raycast) identically to evaluate_multihop_potential."""
    if not pairs:
        return {}
    pu = np.asarray([p.p_u_zyx for p in pairs], dtype=np.float64)
    pv = np.asarray([p.p_v_zyx for p in pairs], dtype=np.float64)
    pr_all = np.asarray([p.pred_dw for p in pairs], dtype=np.int64)
    wu, vu = gt.query(pu, max_dist=max_dist)
    wv, vv = gt.query(pv, max_dist=max_dist)
    both = vu & vv
    if not np.any(both):
        return {}
    diff_raw = wv[both] - wu[both]
    if not gt.is_integer_labels and umbilicus_fn is not None:
        uu_yx = umbilicus_fn(pu[both, 0])
        vv_yx = umbilicus_fn(pv[both, 0])
        th_u = np.arctan2(pu[both, 1] - uu_yx[:, 0], pu[both, 2] - uu_yx[:, 1])
        th_v = np.arctan2(pv[both, 1] - vv_yx[:, 0], pv[both, 2] - vv_yx[:, 1])
        dth = (th_v - th_u + np.pi) % (2.0 * np.pi) - np.pi
        tr = np.rint(diff_raw - sense_sign * dth / (2.0 * np.pi)).astype(np.int64)
    else:
        tr = np.rint(diff_raw).astype(np.int64)
    pr = pr_all[both]
    if np.mean(pr == -tr) > np.mean(pr == tr):
        tr = -tr

    bins = {
        "hop_1": np.abs(pr) == 1,
        "hop_2": np.abs(pr) == 2,
        "hop_3_to_5": (np.abs(pr) >= 3) & (np.abs(pr) <= 5),
        "hop_6_plus": np.abs(pr) >= 6,
        "all_nonzero": np.abs(pr) >= 1,
    }
    out: dict[str, dict[str, float]] = {}
    for label, mb in bins.items():
        cnt = int(mb.sum())
        if cnt == 0:
            out[label] = {"count": 0, "exact_precision": 0.0, "mae": float("nan")}
        else:
            out[label] = {
                "count": cnt,
                "exact_precision": float(np.mean(pr[mb] == tr[mb])),
                "mae": float(np.mean(np.abs(pr[mb] - tr[mb]))),
            }
    return out


def _run_roi_benchmark(
    name: str,
    *,
    surface_vol: np.ndarray,
    ct_vol: np.ndarray | None,
    origin_zyx: tuple[int, int, int],
    umbilicus_fn,
    gt: WindingGroundTruth,
    gt_sense_sign: int,
    fig_filename: str,
    fig_title: str,
    export_name: str | None = None,
    forced_sense: str | None = None,
) -> dict[str, Any]:
    """Run full benchmark + ablations + multi-hop eval + figure on one real scroll ROI."""
    t0 = time.perf_counter()
    cplx = extract_sheetlet_complex(surface_vol, origin_zyx=origin_zyx, umbilicus_fn=umbilicus_fn)
    t1 = time.perf_counter()
    rays = extract_cross_sheet_edges(cplx, ct_vol=ct_vol, config=RayConfig())
    t2 = time.perf_counter()
    cohom = solve_winding_cohomology(
        cplx,
        rays,
        has_umbilicus=umbilicus_fn is not None,
        config=CohomologyConfig(forced_sense=forced_sense, min_witness_count=1),
    )
    t3 = time.perf_counter()

    # Baselines
    naive_1hop = (
        naive_radial_raycast_baseline(surface_vol, origin_zyx, umbilicus_fn)
        if umbilicus_fn is not None
        else []
    )
    naive_mhop = (
        naive_radial_raycast_multihop(surface_vol, origin_zyx, umbilicus_fn)
        if umbilicus_fn is not None
        else []
    )
    raw_cc_same = raw_cc_same_winding_baseline(surface_vol, origin_zyx, num_sample_pairs=1200)

    # Ablation (Stage 1 + Stage 2 without Stage 3 Hodge-L1 cohomology)
    abl_rel = [BaselinePair(cplx.atoms[e.u].centroid_zyx, cplx.atoms[e.v].centroid_zyx, e.omega) for e in rays.edges]
    abl_same = [BaselinePair(cplx.atoms[e.u].centroid_zyx, cplx.atoms[e.v].centroid_zyx, 0) for e in cplx.lateral_edges]

    # cohomowind across witness tiers w=0, 1, 2
    cw_rel_by_w = {}
    cw_same_by_w = {}
    for w_min in (0, 1, 2):
        cw_rel = [
            BaselinePair(cplx.atoms[e.u].centroid_zyx, cplx.atoms[e.v].centroid_zyx, e.omega)
            for e in cohom.edges
            if (not e.pruned) and e.edge_type == "rel" and e.witness_count >= w_min
        ]
        cw_same = [
            BaselinePair(cplx.atoms[e.u].centroid_zyx, cplx.atoms[e.v].centroid_zyx, 0)
            for e in cohom.edges
            if (not e.pruned) and e.edge_type == "same" and e.witness_count >= w_min
        ]
        cw_rel_by_w[f"w>={w_min}"] = evaluate_pairs_against_gt(
            cw_rel, gt, sense_sign=gt_sense_sign, umbilicus_fn=umbilicus_fn
        )
        cw_same_by_w[f"w>={w_min}"] = evaluate_pairs_against_gt(
            cw_same, gt, sense_sign=gt_sense_sign, umbilicus_fn=umbilicus_fn
        )

    eval_naive_1 = evaluate_pairs_against_gt(
        naive_1hop, gt, sense_sign=gt_sense_sign, umbilicus_fn=umbilicus_fn
    )
    eval_abl_rel = evaluate_pairs_against_gt(
        abl_rel, gt, sense_sign=gt_sense_sign, umbilicus_fn=umbilicus_fn
    )
    eval_raw_cc = evaluate_pairs_against_gt(
        raw_cc_same, gt, sense_sign=gt_sense_sign, umbilicus_fn=umbilicus_fn
    )
    eval_abl_same = evaluate_pairs_against_gt(
        abl_same, gt, sense_sign=gt_sense_sign, umbilicus_fn=umbilicus_fn
    )

    mhop_naive = _eval_multihop_pairs(
        naive_mhop, gt, sense_sign=gt_sense_sign, umbilicus_fn=umbilicus_fn
    )
    mhop_cw = evaluate_multihop_potential(cplx, cohom, gt, min_witnesses=1)

    export_info = None
    if export_name is not None:
        rel_p, same_p, esum = export_vc3d_constraints(EXPORT_DIR / export_name, cplx, cohom, min_witnesses=1)
        export_info = {
            "relative_windings_json": str(rel_p),
            "same_windings_json": str(same_p),
            "summary": esum.__dict__,
        }

    fig_path = render_side_by_side_comparison(
        FIG_DIR / fig_filename,
        title=fig_title,
        ct_vol=ct_vol,
        surface_vol=surface_vol,
        complex_=cplx,
        cohom=cohom,
        naive_pairs=naive_1hop,
        gt=gt,
        min_witnesses=1,
    )

    res = {
        "name": name,
        "origin_zyx": list(origin_zyx),
        "shape_zyx": list(surface_vol.shape),
        "gt_meshes": gt.mesh_names,
        "timings_sec": {
            "stage1_sheetlets": round(t1 - t0, 3),
            "stage2_rays": round(t2 - t1, 3),
            "stage3_cohomology": round(t3 - t2, 3),
            "total": round(t3 - t0, 3),
        },
        "stats": {
            "sheetlets": cplx.stats,
            "rays": rays.stats,
            "cohomology": cohom.stats,
        },
        "relative_1hop": {
            "naive_radial": eval_naive_1,
            "ablation_no_cohom": eval_abl_rel,
            "cohomowind": cw_rel_by_w,
        },
        "same_winding": {
            "raw_26cc": eval_raw_cc,
            "ablation_no_cohom": eval_abl_same,
            "cohomowind": cw_same_by_w,
        },
        "multihop": {
            "naive_radial": mhop_naive,
            "cohomowind_w1": mhop_cw,
        },
        "export": export_info,
        "figure": str(fig_path),
    }
    print(f"\n[{name}] TOTAL={t3-t0:.2f}s (S1={t1-t0:.2f}s S2={t2-t1:.2f}s S3={t3-t2:.2f}s) | bad_chords={cohom.final_bad_chords}")
    print(f"  REL 1-hop : Naive={100*eval_naive_1['exact_precision']:.2f}% (n={eval_naive_1['matched_pairs']}) | "
          f"NoCohom={100*eval_abl_rel['exact_precision']:.2f}% | "
          f"cohomowind(w>=1)={100*cw_rel_by_w['w>=1']['exact_precision']:.2f}% (n={cw_rel_by_w['w>=1']['matched_pairs']})")
    print(f"  SAME-wind : RawCC={100*eval_raw_cc['exact_precision']:.2f}% | "
          f"NoCohom={100*eval_abl_same['exact_precision']:.2f}% | "
          f"cohomowind(w>=1)={100*cw_same_by_w['w>=1']['exact_precision']:.2f}% (n={cw_same_by_w['w>=1']['matched_pairs']})")
    for hk in ("hop_1", "hop_2", "hop_3_to_5", "hop_6_plus", "all_nonzero"):
        bn = mhop_naive.get(hk, {"exact_precision": 0.0, "count": 0})
        bc = mhop_cw.get(hk, {"exact_precision": 0.0, "count": 0})
        print(f"  MULTI {hk:10s}: Naive={100*bn['exact_precision']:5.1f}% (n={bn['count']:5d}) | "
              f"cohomowind={100*bc['exact_precision']:5.1f}% (n={bc['count']:5d})")
    return res


def _plot_summary_chart(results: list[dict[str, Any]], out_path: Path) -> None:
    """Create a clean publication-grade summary chart comparing methods across all scrolls."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#e2e8f0", labelsize=9)
        ax.grid(axis="y", color="#334155", alpha=0.5, linestyle="--")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    labels = [r["name"].replace("_", "\n") for r in results]
    x = np.arange(len(results))
    w = 0.25

    # Panel 1: Same-Winding Purity (Raw 26-CC vs cohomowind)
    ax = axes[0]
    raw_s = [100.0 * r["same_winding"]["raw_26cc"]["exact_precision"] for r in results]
    cw_s = [100.0 * r["same_winding"]["cohomowind"]["w>=1"]["exact_precision"] for r in results]
    ax.bar(x - 0.18, raw_s, width=0.34, color="#ef4444", label="Raw 26-CC on m7")
    ax.bar(x + 0.18, cw_s, width=0.34, color="#22c55e", label="cohomowind (w >= 1)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Exact Precision (%)", color="white")
    ax.set_title("Same-Winding Purity\n(Merger & Sheet-Switch Immunity)", color="white", fontsize=11)
    ax.legend(loc="upper center", ncol=2, facecolor="#0f1117", edgecolor="#334155", labelcolor="white", fontsize=8.0)
    for i, (a, b) in enumerate(zip(raw_s, cw_s)):
        ax.text(i - 0.18, a + 1.8, f"{a:.1f}%", ha="center", color="#fca5a5", fontsize=8)
        ax.text(i + 0.18, b + 1.8, f"{b:.1f}%", ha="center", color="#86efac", fontsize=8, fontweight="bold")

    # Panel 2: Relative-Winding 1-Hop Precision
    ax = axes[1]
    rel_results = [r for r in results if r["relative_1hop"]["naive_radial"]["matched_pairs"] > 0]
    rx = np.arange(len(rel_results))
    rlabels = [r["name"].replace("_", "\n") for r in rel_results]
    nv_r = [100.0 * r["relative_1hop"]["naive_radial"]["exact_precision"] for r in rel_results]
    ab_r = [100.0 * r["relative_1hop"]["ablation_no_cohom"]["exact_precision"] for r in rel_results]
    cw_r = [100.0 * r["relative_1hop"]["cohomowind"]["w>=1"]["exact_precision"] for r in rel_results]
    ax.bar(rx - w, nv_r, width=w, color="#f97316", label="Naive Radial")
    ax.bar(rx, ab_r, width=w, color="#38bdf8", label="S1+S2 (No Cohom)")
    ax.bar(rx + w, cw_r, width=w, color="#22c55e", label="cohomowind")
    ax.set_xticks(rx)
    ax.set_xticklabels(rlabels, fontsize=8.5)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Exact Precision (%)", color="white")
    ax.set_title("Relative-Winding 1-Hop Precision\n(Cross-Scroll Ground Truth)", color="white", fontsize=11)
    ax.legend(loc="upper center", ncol=3, facecolor="#0f1117", edgecolor="#334155", labelcolor="white", fontsize=7.5)
    for i, (a, b, c) in enumerate(zip(nv_r, ab_r, cw_r)):
        ax.text(i - w, a + 1.8, f"{a:.1f}", ha="center", color="#fdba74", fontsize=7.5)
        ax.text(i, b + 1.8, f"{b:.1f}", ha="center", color="#7dd3fc", fontsize=7.5)
        ax.text(i + w, c + 1.8, f"{c:.1f}", ha="center", color="#86efac", fontsize=7.5, fontweight="bold")

    # Panel 3: Multi-Hop Chain Accuracy (All Nonzero Hops, Naive vs cohomowind)
    ax = axes[2]
    mh_results = [r for r in results if r["multihop"]["cohomowind_w1"].get("all_nonzero", {}).get("count", 0) > 0]
    mx = np.arange(len(mh_results))
    mlabels = [r["name"].replace("_", "\n") for r in mh_results]
    nv_m = [100.0 * r["multihop"]["naive_radial"].get("all_nonzero", {}).get("exact_precision", 0.0) for r in mh_results]
    cw_m = [100.0 * r["multihop"]["cohomowind_w1"].get("all_nonzero", {}).get("exact_precision", 0.0) for r in mh_results]
    ax.bar(mx - 0.18, nv_m, width=0.34, color="#f97316", label="Naive Radial Multi-Hop")
    ax.bar(mx + 0.18, cw_m, width=0.34, color="#22c55e", label="cohomowind Potential W(v)")
    ax.set_xticks(mx)
    ax.set_xticklabels(mlabels, fontsize=8.5)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Exact Multi-Hop Precision (%)", color="white")
    ax.set_title("Multi-Hop Relative-Winding Accuracy\n(Global Chain Consistency Across Wraps)", color="white", fontsize=11)
    ax.legend(loc="upper center", ncol=2, facecolor="#0f1117", edgecolor="#334155", labelcolor="white", fontsize=7.5)
    for i, (a, b) in enumerate(zip(nv_m, cw_m)):
        ax.text(i - 0.18, a + 1.8, f"{a:.1f}%", ha="center", color="#fdba74", fontsize=8)
        ax.text(i + 0.18, b + 1.8, f"{b:.1f}%", ha="center", color="#86efac", fontsize=8, fontweight="bold")

    fig.suptitle(
        "cohomowind Multi-Scroll Real-Data Benchmark (AWS S3 Open Data, Apple M2 Max CPU)",
        color="white",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_PATH.read_text())

    all_results: list[dict[str, Any]] = []

    # =========================================================================
    # 1. PHerc0139 (9.362 um, 113 keV, ACW) — Inner Clean Stack w027..w034 & w023..w034
    # =========================================================================
    tf139 = json.loads(
        urllib.request.urlopen(
            S3_BASE_URL + "PHerc0139/transforms/20260102150214-to-20250728140407-r1/fit/transform.json",
            timeout=20,
        ).read()
    )
    umb139 = load_umbilicus_fn(
        S3_BASE_URL + "PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json",
        cache_dir=CACHE_DIR,
        affine_xyz=np.array(tf139["transformation_matrix"], dtype=np.float64),
    )
    m7_139 = StreamingZarrVolume(
        S3_BASE_URL + "PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
        cache_dir=CACHE_DIR,
    )
    ct_139 = StreamingZarrVolume(
        S3_BASE_URL + "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
        cache_dir=CACHE_DIR,
    )

    def _load_139_meshes(w_lo: int, w_hi: int):
        out = []
        for sk, sv in meta["samples"]["PHerc0139"]["segments"].items():
            suf = sv.get("suffix", "") or ""
            m = re.match(r"^w(\d+)_", suf)
            if m and w_lo <= int(m.group(1)) <= w_hi:
                wn = int(m.group(1))
                for dt in sv["data"]:
                    for o in dt.get("origins", []):
                        p = o.get("path", "")
                        if "on-20250728140407-9.362um-t2.tifxyz" in p:
                            out.append((wn, load_tifxyz(S3_BASE_URL + p, name=f"w{wn:03d}", cache_dir=CACHE_DIR)))
        out.sort(key=lambda t: t[0])
        return out

    roi_139_in = (4500, 4532, 2450, 2962, 2450, 2962)
    m_139_in = _load_139_meshes(23, 34)
    gt_139_in = build_gt_from_single_winding_meshes(m_139_in, roi_139_in)
    s_m7_139_in = m7_139.read_roi(*roi_139_in)
    s_ct_139_in = ct_139.read_roi(*roi_139_in)
    all_results.append(
        _run_roi_benchmark(
            "PHerc0139_inner_w23-34",
            surface_vol=s_m7_139_in,
            ct_vol=s_ct_139_in,
            origin_zyx=(4500, 2450, 2450),
            umbilicus_fn=umb139,
            gt=gt_139_in,
            gt_sense_sign=-1,
            fig_filename="fig1_pherc0139_inner.png",
            fig_title="PHerc. 0139 (9.362 µm, 113 keV) — Inner Stack w023–w034 (z=4500..4532)",
            export_name="PHerc0139_inner",
            forced_sense="ACW",
        )
    )

    # =========================================================================
    # 2. PHerc0139 — Outer Clean Stack w047..w054 (west flank, different quadrant!)
    # =========================================================================
    roi_139_out = (4500, 4532, 3100, 3612, 1520, 2032)
    m_139_out = _load_139_meshes(47, 54)
    gt_139_out = build_gt_from_single_winding_meshes(m_139_out, roi_139_out)
    s_m7_139_out = m7_139.read_roi(*roi_139_out)
    s_ct_139_out = ct_139.read_roi(*roi_139_out)
    all_results.append(
        _run_roi_benchmark(
            "PHerc0139_outer_w47-54",
            surface_vol=s_m7_139_out,
            ct_vol=s_ct_139_out,
            origin_zyx=(4500, 3100, 1520),
            umbilicus_fn=umb139,
            gt=gt_139_out,
            gt_sense_sign=-1,
            fig_filename="fig2_pherc0139_outer.png",
            fig_title="PHerc. 0139 (9.362 µm, 113 keV) — Outer West Flank w047–w054 (z=4500..4532)",
            export_name="PHerc0139_outer",
            forced_sense="ACW",
        )
    )

    # =========================================================================
    # 3. PHercParis4 (Scroll 1, 9.6 um L2, 78 keV, CW) — Multi-Wrap Continuous GT w028-037
    # =========================================================================
    umb_p4 = load_umbilicus_fn(
        S3_BASE_URL + "PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json",
        coord_scale=0.25,
        cache_dir=CACHE_DIR,
    )
    m7_p4 = StreamingZarrVolume(
        S3_BASE_URL + "PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr/0",
        cache_dir=CACHE_DIR,
    )
    ct_p4 = StreamingZarrVolume(
        S3_BASE_URL + "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2",
        cache_dir=CACHE_DIR,
    )
    mp4_w28_37 = load_tifxyz(
        S3_BASE_URL + "PHercParis4/segments/20260701183125-w028-037/mesh/20260701183125-on-20260411134726-2.4um.tifxyz/",
        name="w028-037",
        cache_dir=CACHE_DIR,
        coord_scale=0.25,
    )
    roi_p4 = (10000, 10032, 2768, 3280, 4172, 4684)
    gt_p4 = build_gt_from_multiwrap_meshes(
        [(28, 37, mp4_w28_37)],
        umb_p4,
        roi_p4,
        sense_sign=+1,
        upsample_grid=4,
    )
    s_m7_p4 = m7_p4.read_roi(*roi_p4)
    s_ct_p4 = ct_p4.read_roi(*roi_p4)
    all_results.append(
        _run_roi_benchmark(
            "PHercParis4_L2_w28-37",
            surface_vol=s_m7_p4,
            ct_vol=s_ct_p4,
            origin_zyx=(10000, 2768, 4172),
            umbilicus_fn=umb_p4,
            gt=gt_p4,
            gt_sense_sign=+1,
            fig_filename="fig3_phercparis4_scroll1.png",
            fig_title="PHerc. Paris 4 / Scroll 1 (9.6 µm L2, 78 keV, CW) — Multi-Wrap w028–w037 (z=10000..10032)",
            export_name="PHercParis4_L2",
            forced_sense="CW",
        )
    )

    # =========================================================================
    # 4. PHerc1447 (8.64 um, 116 keV) — Clean Control Block w058 / w060 / w062 (dw=+2,+4)
    # =========================================================================
    m7_1447 = StreamingZarrVolume(
        S3_BASE_URL + "PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
        cache_dir=CACHE_DIR,
    )
    ct_1447 = StreamingZarrVolume(
        S3_BASE_URL + "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0",
        cache_dir=CACHE_DIR,
    )
    m1447_list = []
    for sk, sv in meta["samples"]["PHerc1447"]["segments"].items():
        suf = sv.get("suffix", "") or ""
        if suf in ("w058", "w060", "w062"):
            wn = int(suf[1:])
            for dt in sv["data"]:
                for o in dt.get("origins", []):
                    p = o.get("path", "")
                    if "on-20250521151220-8.64um.tifxyz" in p:
                        m1447_list.append((wn, load_tifxyz(S3_BASE_URL + p, name=suf, cache_dir=CACHE_DIR)))
    m1447_list.sort(key=lambda t: t[0])
    # Clean control region of w058/w060/w062 (from #3076: rows 140..183, cols 40..83 -> z~13400, y~2600..3112, x~2200..2712)
    roi_1447 = (13400, 13432, 2600, 3112, 2200, 2712)
    gt_1447 = build_gt_from_single_winding_meshes(m1447_list, roi_1447)
    s_m7_1447 = m7_1447.read_roi(*roi_1447)
    s_ct_1447 = ct_1447.read_roi(*roi_1447)
    # PHerc1447 has no published umbilicus JSON; estimate approximate scroll center from w058-w062 bbox centroid
    all_pts_1447 = np.concatenate([m.points_zyx(stride=4) for _, m in m1447_list], axis=0)
    c1447_yx = np.array([float(np.median(all_pts_1447[:, 1])), float(np.median(all_pts_1447[:, 2]))], dtype=np.float64)
    umb_1447 = lambda z: np.broadcast_to(c1447_yx, np.asarray(z, dtype=np.float64).shape + (2,)).copy()
    all_results.append(
        _run_roi_benchmark(
            "PHerc1447_w58_60_62",
            surface_vol=s_m7_1447,
            ct_vol=s_ct_1447,
            origin_zyx=(13400, 2600, 2200),
            umbilicus_fn=umb_1447,
            gt=gt_1447,
            gt_sense_sign=+1,
            fig_filename="fig4_pherc1447_multihop.png",
            fig_title="PHerc. 1447 (8.64 µm, 116 keV) — Multi-Hop Control w058 / w060 / w062 (z=13400..13432)",
            export_name="PHerc1447_ctrl",
        )
    )

    # =========================================================================
    # 5. Cross-Scroll Automatic Full-Ring CW/ACW Monodromy & Unread PHerc0332 Export!
    # =========================================================================
    monodromy_results = []
    # 5A. PHerc0139 full-ring (GT = ACW)
    cy, cx = umb139(4508)
    r_139_box = (4500, 4516, int(cy - 550), int(cy + 550), int(cx - 550), int(cx + 550))
    v_139_ring = m7_139.read_roi(*r_139_box)
    t0 = time.perf_counter()
    c1 = extract_sheetlet_complex(v_139_ring, origin_zyx=(r_139_box[0], r_139_box[2], r_139_box[4]), umbilicus_fn=umb139, config=SheetletConfig(tile_size_xy=36, tile_size_z=16))
    r1 = extract_cross_sheet_edges(c1)
    h1 = solve_winding_cohomology(c1, r1, has_umbilicus=True)
    monodromy_results.append({
        "scroll": "PHerc0139",
        "gt_sense": "ACW",
        "inferred_sense": h1.inferred_sense,
        "correct": h1.inferred_sense == "ACW",
        "method": h1.sense_method,
        "confidence": round(h1.sense_confidence, 4),
        "E_cw": round(h1.monodromy_energy_cw, 2),
        "E_acw": round(h1.monodromy_energy_acw, 2),
        "runtime_sec": round(time.perf_counter() - t0, 2),
    })

    # 5B. PHercParis4 full-ring (GT = CW)
    cy, cx = umb_p4(10006)
    r_p4_box = (10000, 10012, int(cy - 750), int(cy + 750), int(cx - 750), int(cx + 750))
    v_p4_ring = m7_p4.read_roi(*r_p4_box)
    t0 = time.perf_counter()
    c2 = extract_sheetlet_complex(v_p4_ring, origin_zyx=(r_p4_box[0], r_p4_box[2], r_p4_box[4]), umbilicus_fn=umb_p4, config=SheetletConfig(tile_size_xy=44, tile_size_z=12))
    r2 = extract_cross_sheet_edges(c2)
    h2 = solve_winding_cohomology(c2, r2, has_umbilicus=True)
    monodromy_results.append({
        "scroll": "PHercParis4",
        "gt_sense": "CW",
        "inferred_sense": h2.inferred_sense,
        "correct": h2.inferred_sense == "CW",
        "method": h2.sense_method,
        "confidence": round(h2.sense_confidence, 4),
        "E_cw": round(h2.monodromy_energy_cw, 2),
        "E_acw": round(h2.monodromy_energy_acw, 2),
        "runtime_sec": round(time.perf_counter() - t0, 2),
    })

    # 5C. PHerc0332 (UNREAD Grand Prize Scroll 4, 9.6 um L2) — Full-ring monodromy + production VC3D export!
    umb_332 = load_umbilicus_fn(
        S3_BASE_URL + "PHerc0332/representations/umbilicus/20251211183505-umbilicus-20260828110920.json",
        coord_scale=0.25,
        cache_dir=CACHE_DIR,
    )
    m7_332 = StreamingZarrVolume(
        S3_BASE_URL + "PHerc0332/representations/predictions/surfaces/20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/0",
        cache_dir=CACHE_DIR,
    )
    ct_332 = StreamingZarrVolume(
        S3_BASE_URL + "PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2",
        cache_dir=CACHE_DIR,
    )
    cy, cx = umb_332(4508)
    r_332_box = (4500, 4516, int(cy - 500), int(cy + 500), int(cx - 500), int(cx + 500))
    v_332_ring = m7_332.read_roi(*r_332_box)
    ct_332_ring = ct_332.read_roi(*r_332_box)
    t0 = time.perf_counter()
    c3 = extract_sheetlet_complex(v_332_ring, origin_zyx=(r_332_box[0], r_332_box[2], r_332_box[4]), umbilicus_fn=umb_332, config=SheetletConfig(tile_size_xy=36, tile_size_z=16))
    r3 = extract_cross_sheet_edges(c3, ct_vol=ct_332_ring)
    h3 = solve_winding_cohomology(c3, r3, has_umbilicus=True)
    dt3 = time.perf_counter() - t0
    rel3_p, same3_p, exp3 = export_vc3d_constraints(EXPORT_DIR / "PHerc0332_unread", c3, h3, min_witnesses=1)
    render_side_by_side_comparison(
        FIG_DIR / "fig5_pherc0332_unread_fullring.png",
        title=f"PHerc. 0332 / Scroll 4 (UNREAD Grand Prize Scroll, 9.6 µm L2) — Full-Ring Monodromy ({h3.inferred_sense}) & VC3D Export",
        ct_vol=ct_332_ring,
        surface_vol=v_332_ring,
        complex_=c3,
        cohom=h3,
        naive_pairs=naive_radial_raycast_baseline(v_332_ring, (r_332_box[0], r_332_box[2], r_332_box[4]), umb_332, z_stride=8, num_angles=72),
        gt=None,
        min_witnesses=1,
    )
    monodromy_results.append({
        "scroll": "PHerc0332 (unread)",
        "gt_sense": "unlabeled_grand_prize",
        "inferred_sense": h3.inferred_sense,
        "method": h3.sense_method,
        "confidence": round(h3.sense_confidence, 4),
        "E_cw": round(h3.monodromy_energy_cw, 2),
        "E_acw": round(h3.monodromy_energy_acw, 2),
        "runtime_sec": round(dt3, 2),
        "exported_constraints": exp3.__dict__,
    })

    # Summary chart across all 4 ground-truth benchmarks
    _plot_summary_chart(all_results, FIG_DIR / "fig6_benchmark_summary.png")

    full_report = {
        "benchmarks": all_results,
        "full_ring_monodromy": monodromy_results,
    }
    report_path = ROOT / "benchmarks" / "benchmark_results.json"
    report_path.write_text(json.dumps(full_report, indent=2))
    print("\n=== FULL-RING MONODROMY SUMMARY ===")
    for mr in monodromy_results:
        print(" ", mr)
    print(f"\nSaved complete benchmark report to {report_path}")


if __name__ == "__main__":
    main()
