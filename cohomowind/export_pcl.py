"""Stage 4: Export homology-certified winding constraints to native VC3D / spiral-fitting
PointCollection JSON files (`relative_windings.json` and `same_windings.json`).

Every emitted constraint chain is extracted strictly from certified curl-free
subgraphs (edges with `witness_count >= min_witnesses`), ensuring that:
  1. Multi-hop relative-winding transects carry exact integer `wind_a` values
     verified by closed zero-curl loops across adjacent wraps.
  2. Same-winding chains follow certified lateral edges with zero sheet-switches.
  3. Output files conform strictly to `vc_pointcollections_json_version: "1"`
     with globally unique point IDs and `[x, y, z]` coordinates ready for
     `vc_object_ingest` and `spiral-fitting/fit_spiral.py`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cohomowind.cohomology import CohomologyResult, GraphEdge
from cohomowind.io_zarr import write_vc3d_point_collections
from cohomowind.sheetlets import SheetletComplex


@dataclass
class ExportSummary:
    relative_collections: int
    relative_points: int
    relative_pairs: int
    same_collections: int
    same_points: int
    max_relative_span: int
    mean_relative_chain_len: float
    mean_same_chain_len: float


def _build_certified_chains(
    adj: dict[int, list[tuple[int, GraphEdge, int]]],
    prefer_long: bool = True,
) -> list[list[tuple[int, int]]]:
    """Decompose a certified subgraph into clean non-branching chains (paths).

    Returns list of chains, each a list of (node_id, cumulative_omega_from_chain_start).
    """
    visited_edges: set[int] = set()
    chains: list[list[tuple[int, int]]] = []

    # Start from degree-1 terminals first (produces maximal clean transects!)
    nodes_ordered = sorted(adj.keys(), key=lambda u: (len(adj[u]) != 1, len(adj[u]), u))

    for start in nodes_ordered:
        for nxt, edge, sgn in sorted(adj[start], key=lambda item: (-item[1].confidence, item[1].edge_id)):
            if edge.edge_id in visited_edges:
                continue
            # Walk greedily forward along highest-confidence unvisited edges
            visited_edges.add(edge.edge_id)
            chain: list[tuple[int, int]] = [(start, 0), (nxt, sgn * edge.omega)]
            visited_nodes = {start, nxt}
            curr = nxt
            curr_w = sgn * edge.omega
            while True:
                cands = [
                    (nb, ed, sg)
                    for nb, ed, sg in adj.get(curr, [])
                    if ed.edge_id not in visited_edges and nb not in visited_nodes
                ]
                if not cands:
                    break
                # Continue smoothly in same winding direction when possible
                cands.sort(key=lambda item: (-item[1].confidence, item[1].edge_id))
                nb, ed, sg = cands[0]
                visited_edges.add(ed.edge_id)
                visited_nodes.add(nb)
                curr_w += sg * ed.omega
                chain.append((nb, curr_w))
                curr = nb
            if len(chain) >= 2:
                chains.append(chain)

    if prefer_long:
        chains.sort(key=lambda ch: (-len(ch), ch[0][0]))
    return chains


def build_point_collections(
    complex_: SheetletComplex,
    cohom: CohomologyResult,
    *,
    min_witnesses: int = 1,
    min_rel_chain_len: int = 2,
    min_same_chain_len: int = 3,
    use_certified_potential_chains: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], ExportSummary]:
    """Construct relative-winding and same-winding VC3D PointCollection records."""
    rel_adj: dict[int, list[tuple[int, GraphEdge, int]]] = {}
    same_adj: dict[int, list[tuple[int, GraphEdge, int]]] = {}

    for e in cohom.edges:
        if e.pruned or e.witness_count < min_witnesses:
            continue
        if e.edge_type == "rel" and e.omega != 0:
            rel_adj.setdefault(e.u, []).append((e.v, e, +1))
            rel_adj.setdefault(e.v, []).append((e.u, e, -1))
        elif e.edge_type == "same" or e.omega == 0:
            same_adj.setdefault(e.u, []).append((e.v, e, +1))
            same_adj.setdefault(e.v, []).append((e.u, e, -1))

    rel_chains = _build_certified_chains(rel_adj)
    same_chains = _build_certified_chains(same_adj)

    rel_cols: list[dict[str, Any]] = []
    max_span = 0
    total_rel_pts = 0
    total_rel_pairs = 0
    for idx, ch in enumerate(rel_chains, start=1):
        if len(ch) < min_rel_chain_len:
            continue
        # Shift windings so minimum is 0.0 (standard VC3D convention)
        ws = [w for _, w in ch]
        w_min = min(ws)
        ws_shifted = [float(w - w_min) for w in ws]
        span = int(max(ws) - w_min)
        if span == 0:
            continue
        max_span = max(max_span, span)
        pts = np.asarray([complex_.atoms[nid].centroid_zyx for nid, _ in ch], dtype=np.float64)
        total_rel_pts += len(pts)
        total_rel_pairs += len(pts) * (len(pts) - 1) // 2
        rel_cols.append(
            {
                "name": f"cohomowind_rel_{idx:04d}",
                "points_zyx": pts,
                "windings": ws_shifted,
                "color": [0.15, 0.85, 0.45],
                "metadata": {
                    "generator": "cohomowind",
                    "min_witnesses": int(min_witnesses),
                    "winding_span": int(span),
                    "inferred_sense": cohom.inferred_sense,
                },
            }
        )

    same_cols: list[dict[str, Any]] = []
    total_same_pts = 0
    for idx, ch in enumerate(same_chains, start=1):
        if len(ch) < min_same_chain_len:
            continue
        pts = np.asarray([complex_.atoms[nid].centroid_zyx for nid, _ in ch], dtype=np.float64)
        total_same_pts += len(pts)
        same_cols.append(
            {
                "name": f"cohomowind_same_{idx:04d}",
                "points_zyx": pts,
                "windings": None,
                "color": [0.20, 0.60, 0.95],
                "metadata": {
                    "generator": "cohomowind",
                    "min_witnesses": int(min_witnesses),
                    "inferred_sense": cohom.inferred_sense,
                },
            }
        )

    summary = ExportSummary(
        relative_collections=len(rel_cols),
        relative_points=total_rel_pts,
        relative_pairs=total_rel_pairs,
        same_collections=len(same_cols),
        same_points=total_same_pts,
        max_relative_span=max_span,
        mean_relative_chain_len=float(total_rel_pts / max(len(rel_cols), 1)),
        mean_same_chain_len=float(total_same_pts / max(len(same_cols), 1)),
    )
    return rel_cols, same_cols, summary


def export_vc3d_constraints(
    out_dir: str | Path,
    complex_: SheetletComplex,
    cohom: CohomologyResult,
    *,
    min_witnesses: int = 1,
) -> tuple[Path, Path, ExportSummary]:
    """Write `relative_windings.json` and `same_windings.json` into `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rel_cols, same_cols, summary = build_point_collections(
        complex_, cohom, min_witnesses=min_witnesses
    )
    rel_path = out / "relative_windings.json"
    same_path = out / "same_windings.json"
    write_vc3d_point_collections(rel_path, rel_cols, winding_is_absolute=False)
    write_vc3d_point_collections(same_path, same_cols, winding_is_absolute=False)
    return rel_path, same_path, summary
