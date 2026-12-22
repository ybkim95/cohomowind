# `cohomowind` — Homology-Certified Automated Winding-Constraint Extraction & Monodromy-Consistent Sheet-Graph Solver

**Target:** Vesuvius Challenge 2027 (`ScrollPrize/villa` → `spiral-fitting/`) · Monthly Progress Prize & Grand Prize Unwrapping Acceleration  
**Platform:** Pure Python / NumPy / SciPy (CPU-only, macOS `arm64` & Linux `amd64`, cloud-native HTTPS OME-Zarr streaming)

---

## 1. Motivation & Unsolved Bottleneck

In the Vesuvius Challenge's [Open Problems](https://scrollprize.org/2026_open_problems) and [In-depth: Winding Constraints](https://scrollprize.org/open_problems/winding_annotations), the core team identifies **automated, high-precision relative- and same-winding constraint generation** as the primary scaling lever for whole-scroll virtual unwrapping:

> *"Given our recent work on PHerc. Paris. 4, and the flexibility/sparsity afforded by the spiral fit, we believe that the fastest way to unroll scrolls at scale is to develop methods for creating winding constraints that are precise and fast enough to use widely... Most importantly, relative winding number annotations seem to have a great impact on the spiral fit."*

Furthermore, the [Spiral Fitting Tutorial](https://scrollprize.org/tutorial_spiral) notes an open gap:
> *"`spiral_outward_sense` (`CW` or `ACW`) says which way the spiral turns as it winds outward. No automated method determines it: it is read off the CT data by a person in VC3D."*

Existing tools in `ScrollPrize/villa` leave both gaps open:
- `extract_surface_tracks.py` + `grow_track_graph.py` produce **same-winding** tracks/patches only (zero cross-wrap `relative_windings` constraints).
- `scrollprize/winding_model_9um` requires a **pre-existing fitted spiral checkpoint** to seed rays and multi-GPU H100 inference / TB-scale phase caches.
- Naive radial ray-casting or raw 3D connected components on `m7` surface predictions fail heavily in compressed/damaged regions due to **sheet mergers**, **delamination splinters**, **missing-sheet holes**, and **folded curvature** (e.g., **59.6%** 1-hop and **31.1%** multi-hop precision on Scroll 1 / `PHercParis4`).

---

## 2. Mathematical & Algorithmic Contribution

`cohomowind` extracts **globally curl-free, topologically certified** relative-winding (`Δw = ±1, ±2, ...`) and same-winding (`Δw = 0`) constraints directly from 3D surface predictions (e.g. `m7` OME-Zarr) + optional raw CT + `umbilicus.json`, with **no pre-existing spiral fit and no GPU**.

### Stage 1 — Merger-Safe Oriented Sheetlet Atomization (`cohomowind/sheetlets.py`)
1. Computes exact 3D Euclidean Distance Transform $D(\mathbf{x})$ (local half-thickness) and 3D Hessian eigendecomposition on smoothed `m7` foreground voxels.
2. Performs sub-voxel directional non-maximum suppression along the principal sheet normal $\hat{\mathbf{n}}(\mathbf{x})$, rejecting Y-junctions and parallel-sheet mergers via three geometric invariants: Frangi-Sato plate planarity $P(\mathbf{x})$, 3×3×3 orientation-tensor coherence $\lambda_{\max}(\mathbb{E}[\hat{\mathbf{n}}\hat{\mathbf{n}}^\top])$, and local thickness ceiling $D(\mathbf{x}) \le \tau_{\text{thick}} D_{50}$.
3. Partitions clean sheets into compact geodesic **sheetlet atoms** $v \in V$ linked by explicit orientation-consistent intra-sheet edges $E_{\text{same}}$ ($\omega = 0$), transporting coherent outward normals across bends and folds.

### Stage 2 — Bi-Directional Normal-Ray Transport & CT Verification (`cohomowind/rays.py`)
1. Traces dense anchor rays along both $+\hat{\mathbf{n}}_v$ and $-\hat{\mathbf{n}}_v$ in a vectorized 3D normal-padded lookup grid (~0.4–0.7s per `32×512×512` ROI on Apple M2 Max CPU).
2. Computes a spatially adaptive inter-sheet spacing field $h(\mathbf{x})$ via $k$-NN local median over reciprocal clean pairs, normal alignment $\hat{\mathbf{n}}_u \cdot \hat{\mathbf{n}}_v$, ray-distance parallelism (IQR/$d$), merger-zone traversal penalty, and vectorized raw-CT inter-sheet trough contrast.

### Stage 3 — Two-Tier Global Hodge-L1 Cellular $\mathbb{Z}$-Cohomology (`cohomowind/cohomology.py`)
On the 3D sheetlet 1-complex $G = (V, E_{\text{same}} \cup E_{\text{rel}})$ embedded in $\Omega = \mathbb{R}^3 \setminus \Gamma_{\text{umbilicus}}$ with $H_1(\Omega; \mathbb{Z}) \cong \mathbb{Z}$, each directed edge $e = (u \to v)$ carries integer jump $\omega(e) \in \mathbb{Z}$ and angular step $\Delta\theta(e) = \operatorname{wrap}_{(-\pi, \pi]}(\theta_v - \theta_u)$. Every closed loop $\gamma$ obeys the exact topological conservation law:

$$r(\gamma; s) \;=\; \sum_{e \in \gamma} \omega(e) \;+\; s \cdot \operatorname{Wind}(\gamma, \Gamma_{\text{umbilicus}}) \;=\; 0, \qquad s \in \{+1\text{ (CW)},\; -1\text{ (ACW)}\}$$

Equivalently, the unwrapped 1-cochain $\tilde{\omega}(e; s) = \omega(e) + s \frac{\Delta\theta(e)}{2\pi}$ must be an exact coboundary $\tilde{\omega} = dW$ on the certified subgraph $G^*$.

1. **Automatic `spiral_outward_sense` (`CW`/`ACW`) Inference:** Evaluates the global L1 cohomology frustration energy $\mathcal{E}(s) = \min_W \sum_e c_e |W(v) - W(u) - \tilde{\omega}(e; s)|$ for $s = +1$ vs $s = -1$. Unlike local $dr/d\theta$ heuristics (which fail on crushed elliptical scrolls), closed-loop monodromy cancels eccentricity identically ($\oint dr = 0$); on simply-connected cracked sectors ($H_1 = 0$), $\mathcal{E}(+1) = \mathcal{E}(-1)$ is detected cleanly and falls back to lateral spiral pitch.
2. **Two-Tier Global Hodge-L1 Potential + Integer Sheet-Block Polish:** Solves the sparse weighted L1 regression on the unambiguous Tier-1 core ($\rho = d/h(\mathbf{x}) \le 1.42$) via sparse IRLS (`scipy.sparse.linalg.spsolve`, ~0.3–0.5s) followed by exact gauge-aligned integer coordinate & lateral-block ascent. Because 50+ clean parallel edges globally outvote any localized merger bridge or phantom splinter, this avoids the catastrophic spanning-tree failure mode.
3. **Physically-Corroborated Hole Bridging & Exact Zero-Curl Pruning:** Held-out Tier-2 wide-gap rays ($\rho > 1.42$) are adjudicated against the solved global potential $W^*$: genuine missing-sheet dropouts where $W^*(v) - W^*(u) = +2$ and $\rho \ge 1.38$ are repaired to $\omega = +2$, while all remaining conflicting edges are pruned — **mathematically guaranteeing `final_bad_chords == 0` across all cycles of any length in $G^*$**.
4. **Topological Witness Certification:** Tarjan $O(|V|+|E|)$ bridge detection + edge-disjoint short-cycle counting certifies every surviving edge by the number of independent zero-curl loops witnessing it.

### Stage 4 — Native VC3D & `spiral-fitting` Export (`cohomowind/export_pcl.py`)
Exports `relative_windings.json` and `same_windings.json` strictly conforming to `vc_pointcollections_json_version: "1"` (globally unique integer point IDs, `[x, y, z]` coordinates, `wind_a` floats / `null`, `metadata.winding_is_absolute: false`) directly ingestible by `vc_object_ingest` and `spiral-fitting/fit_spiral.py`.

---

## 3. Quantitative Benchmarks on 4 Real Herculaneum Scrolls (AWS S3 Open Data)

All benchmarks stream real `m7` surface predictions, raw CT volumes, `umbilicus.json` files, transforms, and human-verified `wNNN` `.tifxyz` ground-truth meshes directly from `s3://vesuvius-challenge-open-data` on an **Apple M2 Max CPU (no GPU)**. On `PHerc0139`, verified consecutive wrap blocks (`w023–w034`, `w047–w054`) exclude the duplicate/seam-shifted wraps documented in `ScrollPrize/villa#3076`.

### Table 1: Head-to-Head Precision vs Baselines & Cohomology Ablation

| Real Scroll & ROI (32×512×512) | Task | Baseline (Naive Radial / Raw 26-CC) | Ablation (S1+S2, No Cohomology) | **`cohomowind` (Hodge-L1, `w >= 1`)** | Gain vs Baseline | Compute (M2 Max CPU) |
|---|---|---:|---:|---:|---:|---:|
| **PHerc. Paris 4 (Scroll 1)**<br>9.6 µm L2, 78 keV, `w028–w037` (10 wraps) | Rel 1-hop | 59.55% (`n=5234`) | 80.73% | **86.01%** (`n=1951`) | **+26.46 pp** | **6.57 s** (`S3=0.40s`) |
| | Same-winding | 65.95% | 97.02% | **97.12%** (`n=2782`) | **+31.17 pp** (11.8× fewer errs) | |
| | **Multi-hop (all)** | **31.10%** (`n=26750`) | — | **73.10%** (`n=3553`) | **+42.00 pp (2.35×)** | |
| **PHerc. 0139 (Outer West)**<br>9.362 µm, 113 keV, `w047–w054` (8 wraps) | Rel 1-hop | 85.65% (`n=4022`) | 85.60% | **88.63%** (`n=1099`) | **+2.98 pp** | **6.49 s** (`S3=0.52s`) |
| | Same-winding | 75.34% | 99.75% | **99.75%** (`n=1607`) | **+24.41 pp** (98× fewer errs) | |
| | **Multi-hop (hop 6+)** | **43.50%** (`n=901`) | — | **85.90%** (`n=99`) | **+42.40 pp (1.97×)** | |
| **PHerc. 0139 (Inner + Mineral Void)**<br>9.362 µm, 113 keV, `w023–w034` (12 wraps) | Rel 1-hop | 93.82% (`n=7361`) | 95.26% | **95.13%** (`n=1581`) | **+1.31 pp** | **5.24 s** (`S3=0.30s`) |
| | Same-winding | 88.40% | 99.50% | **99.49%** (`n=2173`) | **+11.09 pp** (22.7× fewer errs) | |
| **PHerc. 1447 (Control Block)**<br>8.64 µm, 116 keV, `w058 / w060 / w062` | Multi-hop Δw=2 | 100.0% (`n=925`) | — | **100.0%** (`n=944`) | Tied (100%) | **6.23 s** (`S3=0.52s`) |
| | Multi-hop Δw=4 | 100.0% (`n=312`) | — | **100.0%** (`n=385`) | Tied (100%) | |
| | Direct Δw=2 hole bridge | 0.0% (`n=0`) | 0.0% | **100.0%** (`3/3`) | **Unique capability** | |

### Table 2: Multi-Hop Breakdown on Crushed Scroll 1 (`PHercParis4` `w028–w037`)

| Hop Span | Naive Radial Ray-Casting | **`cohomowind` Certified Potential $W(v)$** | Relative Improvement |
|---|---:|---:|---:|
| `hop = 1` | 59.6% (`n=5,234`) | **83.5%** (`n=790`) | **+23.9 pp** |
| `hop = 2` | 40.0% (`n=4,635`) | **78.4%** (`n=732`) | **+38.4 pp (1.96×)** |
| `hop = 3..5` | 25.6% (`n=10,030`) | **72.8%** (`n=1,531`) | **+47.2 pp (2.84×)** |
| `hop = 6+` | 11.4% (`n=6,851`) | **49.8%** (`n=500`) | **+38.4 pp (4.37×)** |
| **All Nonzero** | **31.1%** (`n=26,750`) | **73.1%** (`n=3,553`) | **+42.0 pp (2.35×)** |

### Table 3: Automatic Full-Ring `spiral_outward_sense` (`CW`/`ACW`) Detection & Unread Scroll Export

| Real Scroll | Ground-Truth Sense (Verified from 2π Mesh Return) | `cohomowind` Inferred Sense | Method | Hodge-L1 Energy ($E_{\text{CW}}$ vs $E_{\text{ACW}}$) | Runtime |
|---|---|---|---|---|---:|
| **PHerc. 0139** (`20250728140407`) | **ACW** (5/5 wraps `w24–w28`: median $-23.8$ vx/turn) | **ACW** ✅ | `monodromy_hodge_l1` | `40.97` vs **`27.54`** | 7.56 s |
| **PHerc. Paris 4** (`20260411134726` L2) | **CW** (10-turn `w028–w037`: $+9.19$ vx/rad) | **CW** ✅ | `spiral_pitch` ($H_1=0$ crack detected) | `228.49` vs `228.49` | 15.00 s |
| **PHerc. 0332** (Unread Grand Prize Scroll 4) | *(unlabeled unread scroll)* | **ACW** | `monodromy_hodge_l1` | `73.78` vs **`67.30`** | 7.19 s |

On unread Grand Prize scroll **PHerc. 0332** (`z=4500..4516`), `cohomowind` automatically exported **633 certified relative-winding chains (3,072 points, 12,200 pairwise constraints, max span 17 wraps)** and **194 same-winding chains (1,920 points)** across a **37.6-wrap continuous certified ring** in **7.19 seconds** (`benchmarks/exports/PHerc0332_unread/`).

---

## 4. Side-by-Side Visual Comparisons on Real CT Cross-Sections

![Multi-Scroll Real-Data Benchmark Summary](benchmarks/figures/fig6_benchmark_summary.png)

### PHerc. Paris 4 (Scroll 1, crushed/folded)
![PHerc. Paris 4 Comparison](benchmarks/figures/fig3_phercparis4_scroll1.png)

### PHerc. 0332 (Unread Scroll 4 full-ring monodromy & VC3D export)
![PHerc. 0332 Full-Ring Monodromy](benchmarks/figures/fig5_pherc0332_unread_fullring.png)

Additional real-scroll figures:
- **PHerc. 0139 (Inner stack + mineral void):** [`benchmarks/figures/fig1_pherc0139_inner.png`](benchmarks/figures/fig1_pherc0139_inner.png)
- **PHerc. 0139 (Outer west flank):** [`benchmarks/figures/fig2_pherc0139_outer.png`](benchmarks/figures/fig2_pherc0139_outer.png)
- **PHerc. 1447 (8.64 µm multi-hop control):** [`benchmarks/figures/fig4_pherc1447_multihop.png`](benchmarks/figures/fig4_pherc1447_multihop.png)

---

## 5. Quick Start, CLI & Reproducibility

```bash
# Install in isolated uv environment
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -e ".[dev]"

# Run unit + schema + CLI tests (9/9 passing in ~3.5s)
.venv/bin/pytest -v tests/

# Run full 4-scroll real-data benchmark (streams compact S3 chunks into data_cache/)
.venv/bin/python benchmarks/run_benchmarks.py

# Run cohomowind CLI on any local or HTTPS OME-Zarr scroll region
.venv/bin/cohomowind \
  --surface-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/representations/predictions/surfaces/20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/0 \
  --ct-zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2 \
  --umbilicus https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/representations/umbilicus/20251211183505-umbilicus-20260828110920.json \
  --umbilicus-scale 0.25 \
  --roi 4500,4516,1547,2547,1315,2315 \
  --out-dir out_pherc0332 \
  --cache-dir data_cache
```

## 6. Known Limitations & Planned Follow-Up
1. **Upstream `m7` omissions:** Where `m7` completely fails to predict a sheet over an entire multi-hundred-pixel span (as observed on `PHerc0139` `w025`/`w026` adjacent to the bright mineral inclusion at `z=4516`), no `m7`-only graph can invent a missing wrap; integrating CT-direct ridge evidence (or multi-model consensus from `atlas-mini-h` / `surface_recto_3dunet`) is a natural next step.
2. **Simply-connected cracked slabs:** When a radial fracture breaks every 360° loop around the umbilicus in a thin z-slab ($H_1 = 0$), global monodromy yields $E_{\text{CW}} = E_{\text{ACW}}$ and falls back to lateral spiral pitch; sampling 2–3 axial slabs at different $z$ heights recovers $H_1 \ne 0$ reliably.
3. **End-to-end `fit_spiral.py` ablation:** Next milestone (for full PR merge into `ScrollPrize/villa/spiral-fitting/`) is ingesting `cohomowind` exports via `vc_object_ingest` into a `PHerc0332` or `PHercParis4` spiral fit to measure direct satisfaction-metric and unrolled-area improvement.
