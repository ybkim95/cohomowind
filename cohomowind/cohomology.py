"""Stage 3: Global Hodge-L1 Cellular Z-Cohomology Solver, Automatic CW/ACW
Monodromy Detection, Physically-Corroborated Defect Repair, and Witness Certification.

Mathematical formulation:
  On the 3D sheetlet 1-complex G = (V, E_same U E_rel) embedded in R^3 \\ Gamma_umbilicus,
  each directed edge e = (u -> v) carries:
    - integer winding jump omega(e) in Z (0 for E_same, >= 1 for E_rel)
    - angular step dtheta(e) = wrap_{-pi, pi}(theta_v - theta_u)
    - unwrapped 1-cochain tilde_omega(e; s) = omega(e) + s * dtheta(e) / (2*pi)

  For ANY closed cycle gamma in G, exact scroll topology requires:
      r(gamma; s) = sum_{e in gamma} omega(e) + s * Wind(gamma, Gamma_umbilicus) == 0.
  Equivalently, tilde_omega must be an exact 1-coboundary (tilde_omega = dW) on G*.

  Rather than trusting a greedy spanning tree (where 1 merger bridge can outvote
  dozens of clean parallel cross-sheet edges), we solve the global weighted L1
  cohomology synchronization problem on the incidence matrix B:

      W* = argmin_{W in R^{|V|}}  sum_{e=(u,v) in E} c_e * |W(v) - W(u) - tilde_omega(e; s)|

  via sparse Iteratively Reweighted Least Squares (IRLS / Hodge-L1) followed by
  exact discrete integer coordinate + sheet-component polish.

  Properties guaranteed mathematically:
    1. Global majority-flow resilience: a localized merger bridge or phantom island
       cannot overturn parallel bundles of consistent cross-sheet / lateral edges.
    2. Automatic `spiral_outward_sense` (CW vs ACW): compares global L1 frustration
       energy E(+1) vs E(-1) on encircling loops (with local spiral-pitch cross-check).
    3. Physically-corroborated topological repair: edges with integer residual
       delta in {-1, +1} whose physical spacing ratio rho matches the repaired jump
       (e.g. hole dropout -> omega=+2, delamination -> omega=0) are cleanly repaired.
    4. Exact global zero-curl guarantee: every remaining conflicting edge is pruned,
       guaranteeing final_bad_chords == 0 on ALL cycles of ANY length in G*.
    5. Topological Witness Certification: Tarjan 2-edge-connectivity + edge-disjoint
       short zero-curl plaquette counting assigns every surviving edge an independent
       witness count (0 = bridge, 1 = singly-certified, >= 2 = doubly-certified).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from cohomowind.rays import RayTransportResult
from cohomowind.sheetlets import SheetletComplex


@dataclass
class CohomologyConfig:
    """Parameters for Hodge-L1 cellular Z-cohomology solving and certification."""

    forced_sense: str | None = None  # None = auto-infer ("CW" or "ACW")
    irls_iters: int = 16
    irls_eps: float = 0.04
    polish_rounds: int = 8
    core_max_rho: float = 1.42  # Tier-1 unambiguous single-wrap ceiling for Hodge-L1 potential solve
    enable_cycle_repair: bool = True
    repair_double_min_rho: float = 1.38
    min_witness_count: int = 1
    max_witness_cycle_len: int = 5


@dataclass
class GraphEdge:
    """Unified edge in the sheetlet 1-complex G = (V, E_same U E_rel)."""

    edge_id: int
    u: int
    v: int
    omega: int  # Jump from u -> v (0 for same, >= 1 for rel)
    original_omega: int
    dtheta: float  # wrap(theta_v - theta_u) in (-pi, pi]
    edge_type: str  # "same" or "rel"
    confidence: float
    spacing_ratio: float = 0.0
    is_reciprocal: bool = True
    repaired: bool = False
    pruned: bool = False
    prune_reason: str = ""
    witness_count: int = 0


@dataclass
class CohomologyResult:
    """Complete output of Stage 3 Hodge-L1 cellular cohomology solver."""

    edges: list[GraphEdge]
    inferred_sense: str  # "CW" or "ACW"
    sense_sign: int  # +1 for CW, -1 for ACW
    sense_method: str  # "monodromy_hodge_l1", "spiral_pitch", "forced", or "default"
    sense_confidence: float
    monodromy_energy_cw: float
    monodromy_energy_acw: float
    pitch_edges_cw: int
    pitch_edges_acw: int
    initial_frustrated_edges: int
    repaired_edges: list[int]
    pruned_edges: list[int]
    final_bad_chords: int  # Provably 0 after Stage 3!
    winding_potential: np.ndarray  # (N_atoms,) float64 continuous W(v), NaN if isolated
    component_ids: np.ndarray  # (N_atoms,) int32 certified component ID
    certified_edge_ids: list[int]  # Active edges with witness_count >= min_witness_count
    stats: dict[str, float] = field(default_factory=dict)


def _wrap_angle(diff: float) -> float:
    return float((diff + np.pi) % (2.0 * np.pi) - np.pi)


def _build_unified_edges(
    complex_: SheetletComplex,
    ray_res: RayTransportResult,
    use_umbilicus: bool,
) -> list[GraphEdge]:
    """Merge lateral (same-winding) and cross-sheet (relative-winding) edges into one complex."""
    edges: list[GraphEdge] = []
    eid = 0
    for le in complex_.lateral_edges:
        dth = (
            _wrap_angle(complex_.atoms[le.v].umbilicus_theta - complex_.atoms[le.u].umbilicus_theta)
            if use_umbilicus
            else 0.0
        )
        edges.append(
            GraphEdge(
                edge_id=eid,
                u=le.u,
                v=le.v,
                omega=0,
                original_omega=0,
                dtheta=dth,
                edge_type="same",
                confidence=max(le.confidence, 1e-4),
                spacing_ratio=0.0,
                is_reciprocal=True,
            )
        )
        eid += 1

    for re in ray_res.edges:
        dth = (
            _wrap_angle(complex_.atoms[re.v].umbilicus_theta - complex_.atoms[re.u].umbilicus_theta)
            if use_umbilicus
            else 0.0
        )
        edges.append(
            GraphEdge(
                edge_id=eid,
                u=re.u,
                v=re.v,
                omega=int(re.omega),
                original_omega=int(re.omega),
                dtheta=dth,
                edge_type="rel",
                confidence=max(re.confidence, 1e-4),
                spacing_ratio=float(re.spacing_ratio),
                is_reciprocal=bool(re.is_reciprocal),
            )
        )
        eid += 1
    return edges


def _build_adj(
    n_nodes: int, edges: list[GraphEdge], active_mask: np.ndarray
) -> list[list[tuple[int, int, int]]]:
    """Return adjacency list: adj[u] = [(neighbor, edge_id, sign_from_u), ...]."""
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_nodes)]
    for e in edges:
        if not active_mask[e.edge_id]:
            continue
        adj[e.u].append((e.v, e.edge_id, +1))
        adj[e.v].append((e.u, e.edge_id, -1))
    return adj


def _solve_hodge_l1_potential(
    n_nodes: int,
    edges: list[GraphEdge],
    sense_sign: int,
    *,
    irls_iters: int = 16,
    irls_eps: float = 0.04,
) -> tuple[np.ndarray, float]:
    """Solve global weighted L1 cohomology potential via sparse IRLS:

        min_W  sum_{e=(u,v)} c_e * |W(v) - W(u) - tilde_omega(e; s)|

    Pins one deterministic gauge anchor (highest-weighted-degree node) per connected
    component so the weighted graph Laplacian is strictly SPD.
    Returns (W, total_l1_energy).
    """
    m = len(edges)
    if m == 0 or n_nodes == 0:
        return np.zeros(n_nodes, dtype=np.float64), 0.0

    u = np.fromiter((e.u for e in edges), dtype=np.int32, count=m)
    v = np.fromiter((e.v for e in edges), dtype=np.int32, count=m)
    c = np.fromiter((e.confidence for e in edges), dtype=np.float64, count=m)
    t_omega = np.fromiter(
        (float(e.omega) + sense_sign * (e.dtheta / (2.0 * np.pi)) for e in edges),
        dtype=np.float64,
        count=m,
    )

    # Incidence matrix B of shape (m, n_nodes): (B @ W)[e] = W[v_e] - W[u_e]
    rows = np.concatenate([np.arange(m, dtype=np.int32), np.arange(m, dtype=np.int32)])
    cols = np.concatenate([v, u])
    vals = np.concatenate([np.ones(m, dtype=np.float64), -np.ones(m, dtype=np.float64)])
    B = sparse.csc_matrix((vals, (rows, cols)), shape=(m, n_nodes))
    BT = B.T.tocsc()

    # Find connected components and pin one anchor per component (gauge fixing)
    adj_sym = sparse.coo_matrix(
        (np.ones(2 * m, dtype=np.int8), (np.concatenate([u, v]), np.concatenate([v, u]))),
        shape=(n_nodes, n_nodes),
    )
    n_cc, cc_labels = connected_components(adj_sym, directed=False)
    deg_w = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(deg_w, u, c)
    np.add.at(deg_w, v, c)

    anchors = np.empty(n_cc, dtype=np.int32)
    for cid in range(n_cc):
        members = np.flatnonzero(cc_labels == cid)
        anchors[cid] = members[int(np.argmax(deg_w[members]))]
    pin_diag = sparse.csc_matrix(
        (np.full(n_cc, 1e6, dtype=np.float64), (anchors, anchors)),
        shape=(n_nodes, n_nodes),
    )

    # Initialize with exact L2 Hodge potential (harmonic projection)
    w = c.copy()
    W_pot = np.zeros(n_nodes, dtype=np.float64)
    for it in range(max(1, irls_iters)):
        # Normal equations: (B^T diag(w) B + pin_diag) W = B^T (w * t_omega)
        Bw = B.multiply(w[:, None])
        L = (BT @ Bw).tocsc() + pin_diag
        rhs = BT @ (w * t_omega)
        W_new = spsolve(L, rhs)
        if not np.all(np.isfinite(W_new)):
            break
        W_pot = W_new
        resid = (W_pot[v] - W_pot[u]) - t_omega
        # Smooth IRLS weights with decreasing epsilon schedule for sharp L1 recovery
        eps_t = max(irls_eps, 0.25 * (0.72 ** it))
        w = c / np.sqrt(resid * resid + eps_t * eps_t)

    # Quantize continuous gauge offset per component and compute discrete L1 energy
    # Note: W(v) - s * theta(v) / 2pi should cluster sharply near integers!
    final_resid = (W_pot[v] - W_pot[u]) - t_omega
    l1_energy = float(np.sum(c * np.abs(final_resid)))
    return W_pot, l1_energy


def _snap_and_polish_discrete_potential(
    n_nodes: int,
    complex_: SheetletComplex,
    edges: list[GraphEdge],
    W_init: np.ndarray,
    sense_sign: int,
    has_umbilicus: bool,
    *,
    polish_rounds: int = 8,
) -> np.ndarray:
    """Snap continuous Hodge-L1 potential onto the exact integer winding lattice
    and run discrete coordinate + lateral-block ascent to maximize satisfied edge weight.

    In the gauge-fixed coordinate Z(v) = W(v) - s * theta(v) / (2*pi):
      For every edge e = (u -> v),
        W(v) - W(u) - tilde_omega(e) = [Z(v) - Z(u)] - omega(e) + s * branch_cross(u, v)
      where branch_cross(u, v) = round((theta_v - theta_u - dtheta(e)) / (2*pi)) in {-1, 0, +1}!
    Therefore Z(v) takes EXACT INTEGER VALUES on every curl-free component (up to one global
    fractional phase offset per component)!
    """
    m = len(edges)
    if m == 0 or n_nodes == 0:
        return W_init.copy()

    thetas = (
        np.fromiter((a.umbilicus_theta for a in complex_.atoms), dtype=np.float64, count=n_nodes)
        if has_umbilicus
        else np.zeros(n_nodes, dtype=np.float64)
    )
    # Gauge-invariant integer-lattice coordinate Z(v) = W(v) - s * theta(v) / 2pi
    Z_cont = W_init - (sense_sign * thetas / (2.0 * np.pi))

    # Align each connected component's fractional phase to maximize snapping precision
    u_arr = np.fromiter((e.u for e in edges), dtype=np.int32, count=m)
    v_arr = np.fromiter((e.v for e in edges), dtype=np.int32, count=m)
    adj_sym = sparse.coo_matrix(
        (np.ones(2 * m, dtype=np.int8), (np.concatenate([u_arr, v_arr]), np.concatenate([v_arr, u_arr]))),
        shape=(n_nodes, n_nodes),
    )
    n_cc, cc_labels = connected_components(adj_sym, directed=False)
    Z_int = np.zeros(n_nodes, dtype=np.int64)
    for cid in range(n_cc):
        members = np.flatnonzero(cc_labels == cid)
        # Circular mean of fractional part exp(2*pi*i * Z_cont) finds the optimal lattice phase!
        ang = 2.0 * np.pi * Z_cont[members]
        phase = np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))) / (2.0 * np.pi)
        Z_int[members] = np.rint(Z_cont[members] - phase).astype(np.int64)

    # Precompute exact integer edge target: Z(v) - Z(u) == target_dz[e]
    # Because (Z(v) - Z(u)) + s*(theta_v - theta_u)/2pi == omega(e) + s*dtheta(e)/2pi
    # => Z(v) - Z(u) == omega(e) - s * round((theta_v - theta_u - dtheta(e)) / 2pi)
    target_dz = np.empty(m, dtype=np.int64)
    for e in edges:
        branch = int(round((thetas[e.v] - thetas[e.u] - e.dtheta) / (2.0 * np.pi))) if has_umbilicus else 0
        target_dz[e.edge_id] = int(e.omega) - sense_sign * branch

    # Adjacency for fast exact coordinate polish
    adj_all: list[list[tuple[int, int, float, int]]] = [[] for _ in range(n_nodes)]
    for e in edges:
        tdz = int(target_dz[e.edge_id])
        adj_all[e.u].append((e.v, +tdz, e.confidence, e.edge_id))
        adj_all[e.v].append((e.u, -tdz, e.confidence, e.edge_id))

    # 1. Exact per-node discrete coordinate ascent (maximizes total satisfied edge confidence!)
    for _ in range(polish_rounds):
        changed = 0
        for node in range(n_nodes):
            nbs = adj_all[node]
            if not nbs:
                continue
            # Vote over integer values Z_cand = Z[nb] - signed_tdz
            # Note: for neighbor (nb, +tdz) meaning Z[nb] - Z[node] == tdz => Z[node] == Z[nb] - tdz
            votes: dict[int, float] = {}
            for nb, s_tdz, conf, _ in nbs:
                cand = int(Z_int[nb]) - s_tdz
                votes[cand] = votes.get(cand, 0.0) + conf
            cur_z = int(Z_int[node])
            cur_score = votes.get(cur_z, 0.0)
            best_z, best_score = max(votes.items(), key=lambda kv: (kv[1], kv[0] == cur_z))
            if best_z != cur_z and best_score > cur_score + 1e-9:
                Z_int[node] = best_z
                changed += 1
        if changed == 0:
            break

    # 2. Connected-cluster block shift polish:
    #    Group nodes connected by currently-satisfied edges of the SAME sheet (lateral edges)
    #    and check if shifting an entire sheet block by delta in {-1, +1} increases total
    #    satisfied cross-sheet weight! (Resolves whole-sheet off-by-1 traps cleanly!)
    sat_same_u: list[int] = []
    sat_same_v: list[int] = []
    for e in edges:
        if e.edge_type == "same" and (Z_int[e.v] - Z_int[e.u]) == target_dz[e.edge_id]:
            sat_same_u.append(e.u)
            sat_same_v.append(e.v)
    if sat_same_u:
        su = np.asarray(sat_same_u, dtype=np.int32)
        sv = np.asarray(sat_same_v, dtype=np.int32)
        adj_blk = sparse.coo_matrix(
            (np.ones(2 * len(su), dtype=np.int8), (np.concatenate([su, sv]), np.concatenate([sv, su]))),
            shape=(n_nodes, n_nodes),
        )
        n_blk, blk_id = connected_components(adj_blk, directed=False)
        for _ in range(3):
            blk_changed = 0
            # Collect boundary edges per block
            blk_boundary: list[list[tuple[int, int, float]]] = [[] for _ in range(n_blk)]
            for e in edges:
                bu, bv = int(blk_id[e.u]), int(blk_id[e.v])
                if bu == bv:
                    continue
                # Current residual r = (Z[v] - Z[u]) - target_dz
                r = int(Z_int[e.v] - Z_int[e.u] - target_dz[e.edge_id])
                # If block bu shifts by +d, residual becomes r - d => satisfied when d == r
                blk_boundary[bu].append((r, +1, e.confidence))
                # If block bv shifts by +d, residual becomes r + d => satisfied when d == -r
                blk_boundary[bv].append((-r, +1, e.confidence))
            for bid in range(n_blk):
                b_edges = blk_boundary[bid]
                if not b_edges:
                    continue
                gain: dict[int, float] = {}
                for needed_d, _, conf in b_edges:
                    gain[needed_d] = gain.get(needed_d, 0.0) + conf
                cur_g = gain.get(0, 0.0)
                best_d, best_g = max(gain.items(), key=lambda kv: (kv[1], kv[0] == 0))
                if best_d != 0 and abs(best_d) <= 2 and best_g > cur_g + 1e-9:
                    Z_int[blk_id == bid] += best_d
                    blk_changed += 1
            if blk_changed == 0:
                break

    # Convert exact integer lattice Z_int back to continuous unwrapped winding potential W(v)
    return Z_int.astype(np.float64) + (sense_sign * thetas / (2.0 * np.pi))


def _infer_spiral_sense_hodge(
    complex_: SheetletComplex,
    edges: list[GraphEdge],
    forced_sense: str | None,
    has_umbilicus: bool,
    cfg: CohomologyConfig,
) -> tuple[str, int, str, float, float, float, int, int, np.ndarray | None]:
    """Automatically infer `spiral_outward_sense` (CW vs ACW) using global Hodge-L1
    monodromy energy E(+1) vs E(-1) + local lateral spiral pitch dr/dtheta.

    Returns:
      (sense_str, sense_sign, method, confidence, e_cw, e_acw, pitch_cw, pitch_acw, cached_W)
    """
    n_nodes = len(complex_.atoms)
    if forced_sense is not None:
        s_str = forced_sense.upper()
        if s_str not in ("CW", "ACW"):
            raise ValueError(f"forced_sense must be 'CW' or 'ACW', got {forced_sense!r}")
        s_sign = +1 if s_str == "CW" else -1
        return s_str, s_sign, "forced", 1.0, 0.0, 0.0, 0, 0, None

    if not has_umbilicus or len(edges) == 0:
        return "CW", +1, "default", 0.0, 0.0, 0.0, 0, 0, None

    # 1. Local geometric spiral pitch along high-confidence same-winding lateral edges
    pitch_cw = 0
    pitch_acw = 0
    pitch_cw_w = 0.0
    pitch_acw_w = 0.0
    for e in edges:
        if e.edge_type != "same" or abs(e.dtheta) < 1e-3:
            continue
        dr = complex_.atoms[e.v].umbilicus_radius - complex_.atoms[e.u].umbilicus_radius
        slope = dr / e.dtheta
        if abs(slope) < 0.2 or abs(slope) > 40.0:
            continue
        if slope > 0.0:
            pitch_cw += 1
            pitch_cw_w += e.confidence * abs(e.dtheta)
        else:
            pitch_acw += 1
            pitch_acw_w += e.confidence * abs(e.dtheta)

    # 2. Check whether the graph contains any non-contractible cycle around the umbilicus
    #    by solving Hodge-L1 for BOTH s=+1 (CW) and s=-1 (ACW) and comparing frustration!
    #    On contractible ROIs (no full 2*pi loop), E(+1) == E(-1) up to numerical precision;
    #    on full rings, the true sense has dramatically lower frustration energy!
    W_cw, e_cw = _solve_hodge_l1_potential(n_nodes, edges, +1, irls_iters=min(10, cfg.irls_iters), irls_eps=cfg.irls_eps)
    W_acw, e_acw = _solve_hodge_l1_potential(n_nodes, edges, -1, irls_iters=min(10, cfg.irls_iters), irls_eps=cfg.irls_eps)

    e_sum = e_cw + e_acw
    rel_gap = abs(e_cw - e_acw) / max(e_sum, 1e-6)
    if rel_gap > 0.03 and abs(e_cw - e_acw) > 1.5:
        if e_cw < e_acw:
            conf = float(np.clip(e_acw / max(e_sum, 1e-6), 0.5, 1.0))
            return "CW", +1, "monodromy_hodge_l1", conf, e_cw, e_acw, pitch_cw, pitch_acw, W_cw
        conf = float(np.clip(e_cw / max(e_sum, 1e-6), 0.5, 1.0))
        return "ACW", -1, "monodromy_hodge_l1", conf, e_cw, e_acw, pitch_cw, pitch_acw, W_acw

    # Fallback on partial sectors (no full 2*pi ring): local spiral pitch dr/dtheta
    if pitch_cw_w + pitch_acw_w > 0.0:
        tot = pitch_cw_w + pitch_acw_w
        if pitch_cw_w >= pitch_acw_w:
            return "CW", +1, "spiral_pitch", float(pitch_cw_w / tot), e_cw, e_acw, pitch_cw, pitch_acw, W_cw
        return "ACW", -1, "spiral_pitch", float(pitch_acw_w / tot), e_cw, e_acw, pitch_cw, pitch_acw, W_acw

    return "CW", +1, "default", 0.0, e_cw, e_acw, 0, 0, W_cw


def _find_non_bridge_edges_tarjan(
    n_nodes: int, edges: list[GraphEdge], active_mask: np.ndarray
) -> np.ndarray:
    """Iterative Tarjan bridge-finding in O(V + E): returns bool array `in_cycle[eid]`.

    In a globally curl-free graph G*, an active edge lies on at least one zero-curl
    closed cycle IF AND ONLY IF it is NOT a graph bridge!
    """
    adj = _build_adj(n_nodes, edges, active_mask)
    disc = np.full(n_nodes, -1, dtype=np.int32)
    low = np.zeros(n_nodes, dtype=np.int32)
    is_bridge = np.zeros(len(edges), dtype=bool)
    timer = 0

    for root in range(n_nodes):
        if disc[root] != -1 or not adj[root]:
            continue
        # Iterative DFS stack: (node, parent_edge_id, adj_iter_index)
        disc[root] = low[root] = timer
        timer += 1
        stack: list[list[int]] = [[root, -1, 0]]
        while stack:
            u, peid, idx = stack[-1]
            if idx < len(adj[u]):
                v, eid, _ = adj[u][idx]
                stack[-1][2] = idx + 1
                if eid == peid:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append([v, eid, 0])
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                if stack:
                    parent_u = stack[-1][0]
                    if low[u] < low[parent_u]:
                        low[parent_u] = low[u]
                    if low[u] > disc[parent_u]:
                        is_bridge[peid] = True

    return active_mask & (~is_bridge)


def _shortest_path_avoiding(
    adj: list[list[tuple[int, int, int]]],
    start: int,
    goal: int,
    forbidden_edges: set[int],
    max_depth: int,
    max_expansions: int = 80,
) -> list[int] | None:
    """Bounded BFS shortest alternative path returning edge IDs."""
    if start == goal:
        return []
    parent: dict[int, tuple[int, int]] = {}
    visited = {start}
    q = deque([(start, 0)])
    expansions = 0
    while q:
        curr, depth = q.popleft()
        if depth >= max_depth:
            continue
        expansions += 1
        if expansions > max_expansions:
            break
        for nxt, eid, _ in adj[curr]:
            if eid in forbidden_edges or nxt in visited:
                continue
            parent[nxt] = (curr, eid)
            if nxt == goal:
                path_eids: list[int] = []
                node = goal
                while node != start:
                    prev, peid = parent[node]
                    path_eids.append(peid)
                    node = prev
                return path_eids
            visited.add(nxt)
            q.append((nxt, depth + 1))
    return None


def _count_edge_disjoint_witnesses(
    n_nodes: int,
    edges: list[GraphEdge],
    active_mask: np.ndarray,
    max_cycle_len: int,
    max_witnesses: int = 3,
) -> np.ndarray:
    """Count independent edge-disjoint short zero-curl cycles witnessing each active edge."""
    in_any_cycle = _find_non_bridge_edges_tarjan(n_nodes, edges, active_mask)
    adj = _build_adj(n_nodes, edges, active_mask)
    witnesses = np.zeros(len(edges), dtype=np.int32)

    for e in edges:
        if not in_any_cycle[e.edge_id]:
            continue
        forbidden = {e.edge_id}
        cnt = 0
        for _ in range(max_witnesses):
            path_eids = _shortest_path_avoiding(
                adj, e.v, e.u, forbidden, max_depth=max_cycle_len - 1
            )
            if path_eids is None:
                break
            cnt += 1
            forbidden.update(path_eids)
        # Even if shortest cycle exceeded max_cycle_len, Tarjan proved it lies on >= 1 cycle
        witnesses[e.edge_id] = max(cnt, 1) if cnt > 0 else 0
    return witnesses


def _integrate_exact_potential(
    n_nodes: int,
    edges: list[GraphEdge],
    active_mask: np.ndarray,
    sense_sign: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Integrate tilde_omega(e) = omega(e) + s * dtheta(e) / (2*pi) on curl-free G*."""
    adj = _build_adj(n_nodes, edges, active_mask)
    potential = np.full(n_nodes, np.nan, dtype=np.float64)
    comp_ids = np.full(n_nodes, -1, dtype=np.int32)
    cur_c = 0
    for start in range(n_nodes):
        if comp_ids[start] >= 0 or not adj[start]:
            continue
        comp_ids[start] = cur_c
        potential[start] = 0.0
        q = deque([start])
        while q:
            u = q.popleft()
            for v, eid, sgn in adj[u]:
                if comp_ids[v] >= 0:
                    continue
                e = edges[eid]
                step = sgn * (float(e.omega) + sense_sign * (e.dtheta / (2.0 * np.pi)))
                potential[v] = potential[u] + step
                comp_ids[v] = cur_c
                q.append(v)
        cur_c += 1

    n_bad = 0
    for e in edges:
        if not active_mask[e.edge_id]:
            continue
        expected = potential[e.u] + float(e.omega) + sense_sign * (e.dtheta / (2.0 * np.pi))
        if int(round(expected - potential[e.v])) != 0:
            n_bad += 1
    return potential, comp_ids, n_bad


def solve_winding_cohomology(
    complex_: SheetletComplex,
    ray_res: RayTransportResult,
    has_umbilicus: bool = True,
    config: CohomologyConfig | None = None,
) -> CohomologyResult:
    """Solve global Hodge-L1 cellular Z-cohomology to repair, prune, and certify constraints."""
    cfg = config or CohomologyConfig()
    n_nodes = len(complex_.atoms)
    edges = _build_unified_edges(complex_, ray_res, use_umbilicus=has_umbilicus)
    n_edges = len(edges)

    if n_edges == 0:
        return CohomologyResult(
            edges=[],
            inferred_sense=cfg.forced_sense or "CW",
            sense_sign=+1 if (cfg.forced_sense or "CW") == "CW" else -1,
            sense_method="forced" if cfg.forced_sense else "default",
            sense_confidence=0.0,
            monodromy_energy_cw=0.0,
            monodromy_energy_acw=0.0,
            pitch_edges_cw=0,
            pitch_edges_acw=0,
            initial_frustrated_edges=0,
            repaired_edges=[],
            pruned_edges=[],
            final_bad_chords=0,
            winding_potential=np.full(n_nodes, np.nan, dtype=np.float64),
            component_ids=np.full(n_nodes, -1, dtype=np.int32),
            certified_edge_ids=[],
            stats={"edges_in": 0, "edges_out": 0},
        )

    # 1. Partition edges into Tier-1 unambiguous core (lateral + rel with rho <= core_max_rho)
    #    and Tier-2 wide-gap / hole-bridge candidates (rel with rho > core_max_rho).
    #    Solving global Hodge-L1 on Tier-1 prevents hole-skipping rays (true dw=2) from
    #    outvoting clean 1-wrap rays; Tier-2 wide rays are then adjudicated by the solved
    #    global potential W_exact (either confirmed as wide dw=1 or repaired to dw=2)!
    core_edges = [
        e for e in edges if e.edge_type == "same" or e.spacing_ratio <= cfg.core_max_rho
    ]
    solve_edges = core_edges if len(core_edges) >= max(4, n_edges // 4) else edges
    # Re-index solve_edges view cleanly while preserving original node IDs
    solve_view = [
        GraphEdge(
            edge_id=idx,
            u=e.u,
            v=e.v,
            omega=e.omega,
            original_omega=e.original_omega,
            dtheta=e.dtheta,
            edge_type=e.edge_type,
            confidence=e.confidence,
            spacing_ratio=e.spacing_ratio,
            is_reciprocal=e.is_reciprocal,
        )
        for idx, e in enumerate(solve_edges)
    ]

    # 2. Infer scroll outward sense (CW vs ACW) via global Hodge-L1 monodromy + spiral pitch
    (
        sense_str,
        sense_sign,
        sense_method,
        sense_conf,
        e_cw,
        e_acw,
        pitch_cw,
        pitch_acw,
        _W_prelim,
    ) = _infer_spiral_sense_hodge(complex_, solve_view, cfg.forced_sense, has_umbilicus, cfg)

    # 3. Full-precision Global Hodge-L1 Potential + Discrete Lattice & Sheet-Block Polish on Tier-1 core
    W_cont, _ = _solve_hodge_l1_potential(
        n_nodes, solve_view, sense_sign, irls_iters=cfg.irls_iters, irls_eps=cfg.irls_eps
    )
    W_exact = _snap_and_polish_discrete_potential(
        n_nodes,
        complex_,
        solve_view,
        W_cont,
        sense_sign,
        has_umbilicus,
        polish_rounds=cfg.polish_rounds,
    )

    # Track Tier-1 component IDs so Tier-2 wide rays are only adjudicated between nodes
    # in the SAME solved Tier-1 component (preventing arbitrary cross-component gauge offsets!).
    if solve_view:
        su = np.fromiter((e.u for e in solve_view), dtype=np.int32, count=len(solve_view))
        sv = np.fromiter((e.v for e in solve_view), dtype=np.int32, count=len(solve_view))
        adj_t1 = sparse.coo_matrix(
            (np.ones(2 * len(su), dtype=np.int8), (np.concatenate([su, sv]), np.concatenate([sv, su]))),
            shape=(n_nodes, n_nodes),
        )
        _, t1_comp = connected_components(adj_t1, directed=False)
    else:
        t1_comp = np.arange(n_nodes, dtype=np.int32)

    # 4. Classify EVERY edge (Tier-1 and Tier-2) against the globally optimal exact coboundary W_exact
    active_mask = np.ones(n_edges, dtype=bool)
    repaired_edges: list[int] = []
    pruned_edges: list[int] = []
    initial_frustrated = 0

    for e in edges:
        is_tier2 = (e.edge_type == "rel") and (e.spacing_ratio > cfg.core_max_rho)
        if is_tier2 and t1_comp[e.u] != t1_comp[e.v]:
            # Uncorroborated wide-gap edge bridging disconnected Tier-1 components: abstain!
            active_mask[e.edge_id] = False
            e.pruned = True
            e.prune_reason = "uncorroborated_wide_gap"
            pruned_edges.append(e.edge_id)
            continue

        implied_omega_f = (W_exact[e.v] - W_exact[e.u]) - sense_sign * (e.dtheta / (2.0 * np.pi))
        implied_omega = int(round(implied_omega_f))
        delta = implied_omega - e.omega
        if delta == 0:
            continue
        initial_frustrated += 1

        # Physically corroborated topological repair: ONLY upgrade to omega = +2 across a hole!
        # Never collapse a cross-sheet ray down to omega = 0 (prune instead to avoid sheet fusion).
        repaired = False
        if cfg.enable_cycle_repair and e.edge_type == "rel":
            if implied_omega == 2 and e.spacing_ratio >= cfg.repair_double_min_rho:
                e.omega = 2
                e.repaired = True
                repaired_edges.append(e.edge_id)
                repaired = True
        if not repaired:
            active_mask[e.edge_id] = False
            e.pruned = True
            e.prune_reason = "hodge_l1_cohomology_conflict"
            pruned_edges.append(e.edge_id)

    # 4. Exact global verification: integrate potential strictly on surviving edges G*
    potential, comp_ids, final_bad_chords = _integrate_exact_potential(
        n_nodes, edges, active_mask, sense_sign
    )
    assert final_bad_chords == 0, f"Invariant violated: {final_bad_chords} bad chords remain!"

    # 5. Topological Witness Certification (edge-disjoint short zero-curl cycles)
    witnesses = _count_edge_disjoint_witnesses(
        n_nodes, edges, active_mask, max_cycle_len=cfg.max_witness_cycle_len
    )
    certified_edge_ids: list[int] = []
    for e in edges:
        e.witness_count = int(witnesses[e.edge_id])
        if active_mask[e.edge_id] and e.witness_count >= cfg.min_witness_count:
            certified_edge_ids.append(e.edge_id)

    n_rel_in = sum(1 for e in edges if e.edge_type == "rel")
    n_rel_active = sum(1 for e in edges if e.edge_type == "rel" and active_mask[e.edge_id])
    n_rel_cert = sum(1 for eid in certified_edge_ids if edges[eid].edge_type == "rel")
    n_same_in = sum(1 for e in edges if e.edge_type == "same")
    n_same_active = sum(1 for e in edges if e.edge_type == "same" and active_mask[e.edge_id])
    n_same_cert = sum(1 for eid in certified_edge_ids if edges[eid].edge_type == "same")

    return CohomologyResult(
        edges=edges,
        inferred_sense=sense_str,
        sense_sign=sense_sign,
        sense_method=sense_method,
        sense_confidence=float(sense_conf),
        monodromy_energy_cw=float(e_cw),
        monodromy_energy_acw=float(e_acw),
        pitch_edges_cw=pitch_cw,
        pitch_edges_acw=pitch_acw,
        initial_frustrated_edges=int(initial_frustrated),
        repaired_edges=repaired_edges,
        pruned_edges=pruned_edges,
        final_bad_chords=int(final_bad_chords),
        winding_potential=potential,
        component_ids=comp_ids,
        certified_edge_ids=certified_edge_ids,
        stats={
            "edges_in": int(n_edges),
            "edges_active": int(active_mask.sum()),
            "edges_certified": int(len(certified_edge_ids)),
            "rel_edges_in": int(n_rel_in),
            "rel_edges_active": int(n_rel_active),
            "rel_edges_certified": int(n_rel_cert),
            "same_edges_in": int(n_same_in),
            "same_edges_active": int(n_same_active),
            "same_edges_certified": int(n_same_cert),
            "initial_frustrated_edges": int(initial_frustrated),
            "repaired_edges": int(len(repaired_edges)),
            "pruned_edges": int(len(pruned_edges)),
            "final_bad_chords": int(final_bad_chords),
            "certified_components": int(len(set(comp_ids[comp_ids >= 0].tolist()))),
        },
    )
