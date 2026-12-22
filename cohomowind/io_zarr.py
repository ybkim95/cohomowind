"""Cloud-native streaming OME-Zarr, tifxyz, umbilicus, and VC3D PointCollection I/O.

Supports direct chunked HTTP(S) reads from AWS S3 Open Data (with optional local
chunk caching) as well as local Zarr v2/v3 directories, without downloading full
terabyte scroll volumes.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numcodecs
import numpy as np
import scipy.interpolate
import tifffile

S3_BASE_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


@dataclass(frozen=True)
class ZarrArrayMeta:
    shape: tuple[int, int, int]
    chunks: tuple[int, int, int]
    dtype: np.dtype
    compressor: Any
    dimension_separator: str
    order: str
    fill_value: int | float


def _http_get_bytes(url: str, timeout: float = 30.0) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": "cohomowind/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 404):
            return None
        raise


class StreamingZarrVolume:
    """Minimal, deterministic, thread-safe Zarr v2 3D array reader (local or HTTP/S3)."""

    def __init__(
        self,
        url_or_path: str | Path,
        cache_dir: str | Path | None = None,
        max_workers: int = 8,
    ) -> None:
        self.source = str(url_or_path).rstrip("/")
        self.is_remote = self.source.startswith(("http://", "https://"))
        self.max_workers = max_workers
        if cache_dir is not None:
            key = hashlib.sha256(self.source.encode("utf-8")).hexdigest()[:16]
            self.cache_root: Path | None = Path(cache_dir) / f"zarr_{key}"
            self.cache_root.mkdir(parents=True, exist_ok=True)
        else:
            self.cache_root = None
        self.meta = self._load_meta()

    def _read_raw(self, rel_path: str) -> bytes | None:
        if not self.is_remote:
            p = Path(self.source) / rel_path
            return p.read_bytes() if p.is_file() else None
        cache_path = None
        if self.cache_root is not None:
            cache_path = self.cache_root / rel_path.replace("/", "__")
            if cache_path.is_file():
                raw = cache_path.read_bytes()
                return None if raw == b"__MISSING__" else raw
        data = _http_get_bytes(f"{self.source}/{rel_path}")
        if cache_path is not None:
            cache_path.write_bytes(b"__MISSING__" if data is None else data)
        return data

    def _load_meta(self) -> ZarrArrayMeta:
        raw = self._read_raw(".zarray")
        if raw is None:
            raise FileNotFoundError(f"No .zarray found at {self.source}")
        j = json.loads(raw.decode("utf-8"))
        comp_cfg = j.get("compressor")
        comp = numcodecs.get_codec(comp_cfg) if comp_cfg else None
        fill = j.get("fill_value", 0)
        if fill is None:
            fill = 0
        return ZarrArrayMeta(
            shape=tuple(int(x) for x in j["shape"]),
            chunks=tuple(int(x) for x in j["chunks"]),
            dtype=np.dtype(j["dtype"]),
            compressor=comp,
            dimension_separator=str(j.get("dimension_separator", ".")),
            order=str(j.get("order", "C")),
            fill_value=fill,
        )

    def _chunk_key(self, cz: int, cy: int, cx: int) -> str:
        sep = self.meta.dimension_separator
        return f"{cz}{sep}{cy}{sep}{cx}"

    def _read_chunk(self, cz: int, cy: int, cx: int) -> np.ndarray:
        raw = self._read_raw(self._chunk_key(cz, cy, cx))
        czs, cys, cxs = self.meta.chunks
        if raw is None:
            return np.full((czs, cys, cxs), self.meta.fill_value, dtype=self.meta.dtype)
        if self.meta.compressor is not None:
            raw = self.meta.compressor.decode(raw)
        arr = np.frombuffer(raw, dtype=self.meta.dtype)
        return arr.reshape((czs, cys, cxs), order=self.meta.order)

    def read_roi(
        self,
        z0: int,
        z1: int,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
    ) -> np.ndarray:
        """Read a [z0:z1, y0:y1, x0:x1] 3D subvolume with parallel chunk streaming."""
        sz, sy, sx = self.meta.shape
        z0_c, z1_c = max(0, int(z0)), min(sz, int(z1))
        y0_c, y1_c = max(0, int(y0)), min(sy, int(y1))
        x0_c, x1_c = max(0, int(x0)), min(sx, int(x1))
        out = np.full(
            (z1 - z0, y1 - y0, x1 - x0),
            self.meta.fill_value,
            dtype=self.meta.dtype,
        )
        if z0_c >= z1_c or y0_c >= y1_c or x0_c >= x1_c:
            return out

        czs, cys, cxs = self.meta.chunks
        coords = [
            (cz, cy, cx)
            for cz in range(z0_c // czs, (z1_c - 1) // czs + 1)
            for cy in range(y0_c // cys, (y1_c - 1) // cys + 1)
            for cx in range(x0_c // cxs, (x1_c - 1) // cxs + 1)
        ]

        def _fetch(coord: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray]:
            return coord, self._read_chunk(*coord)

        if self.is_remote and len(coords) > 1 and self.max_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                chunks = list(pool.map(_fetch, coords))
        else:
            chunks = [_fetch(c) for c in coords]

        for (cz, cy, cx), chunk in chunks:
            gz0, gz1 = cz * czs, (cz + 1) * czs
            gy0, gy1 = cy * cys, (cy + 1) * cys
            gx0, gx1 = cx * cxs, (cx + 1) * cxs

            iz0, iz1 = max(gz0, z0_c), min(gz1, z1_c)
            iy0, iy1 = max(gy0, y0_c), min(gy1, y1_c)
            ix0, ix1 = max(gx0, x0_c), min(gx1, x1_c)

            out[
                iz0 - z0 : iz1 - z0,
                iy0 - y0 : iy1 - y0,
                ix0 - x0 : ix1 - x0,
            ] = chunk[
                iz0 - gz0 : iz1 - gz0,
                iy0 - gy0 : iy1 - gy0,
                ix0 - gx0 : ix1 - gx0,
            ]
        return out


@dataclass
class TifxyzMesh:
    """Loaded tifxyz quad-surface mesh in volume XYZ coordinates."""

    name: str
    x: np.ndarray  # (H, W) float32
    y: np.ndarray  # (H, W) float32
    z: np.ndarray  # (H, W) float32
    valid: np.ndarray  # (H, W) bool
    scale: tuple[float, float]
    meta: dict[str, Any]

    def points_zyx(self, stride: int = 1) -> np.ndarray:
        """Return (N, 3) float64 array of valid vertex coordinates in ZYX order."""
        v = self.valid[::stride, ::stride]
        z = self.z[::stride, ::stride][v]
        y = self.y[::stride, ::stride][v]
        x = self.x[::stride, ::stride][v]
        return np.stack([z, y, x], axis=-1).astype(np.float64)


def load_tifxyz(
    url_or_path: str | Path,
    name: str | None = None,
    cache_dir: str | Path | None = None,
    coord_scale: float = 1.0,
) -> TifxyzMesh:
    """Load a tifxyz mesh directory from local disk or remote HTTP/S3 URL."""
    src = str(url_or_path).rstrip("/")
    is_remote = src.startswith(("http://", "https://"))
    mesh_name = name or Path(src).name

    if is_remote:
        if cache_dir is None:
            raise ValueError("cache_dir is required for remote tifxyz loading")
        key = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
        local_dir = Path(cache_dir) / f"tifxyz_{key}"
        local_dir.mkdir(parents=True, exist_ok=True)
        needed = [f for f in ("x.tif", "y.tif", "z.tif", "meta.json", "mask.tif") if not (local_dir / f).is_file()]
        if needed:
            def _dl(fname: str) -> None:
                data = _http_get_bytes(f"{src}/{fname}")
                if data is not None:
                    (local_dir / fname).write_bytes(data)
                elif fname in ("x.tif", "y.tif", "z.tif"):
                    raise FileNotFoundError(f"Missing {fname} at {src}")

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(needed)) as pool:
                list(pool.map(_dl, needed))
        base = local_dir
    else:
        base = Path(src)

    x = tifffile.imread(str(base / "x.tif")).astype(np.float32) * float(coord_scale)
    y = tifffile.imread(str(base / "y.tif")).astype(np.float32) * float(coord_scale)
    z = tifffile.imread(str(base / "z.tif")).astype(np.float32) * float(coord_scale)

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & ~((x == -1.0) & (y == -1.0) & (z == -1.0))
        & ~((x == 0.0) & (y == 0.0) & (z == 0.0))
    )
    mask_path = base / "mask.tif"
    if mask_path.is_file():
        mask = tifffile.imread(str(mask_path))
        if mask.shape == valid.shape:
            valid &= mask > 0

    meta_path = base / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    sc = meta.get("scale", [0.05, 0.05])
    scale = (float(sc[0]), float(sc[1]))
    return TifxyzMesh(name=mesh_name, x=x, y=y, z=z, valid=valid, scale=scale, meta=meta)


def load_umbilicus_fn(
    url_or_path: str | Path,
    coord_scale: float = 1.0,
    cache_dir: str | Path | None = None,
    clamp_ends: bool = True,
    affine_xyz: np.ndarray | None = None,
) -> Callable[[np.ndarray | float], np.ndarray]:
    """Load a VC3D umbilicus JSON and return a callable z -> (y, x) in volume coords.

    Follows VC3D endpoint-clamping semantics by default (avoiding linear blow-up
    outside the control-point z range; see ScrollPrize/villa#2239).
    Optional `affine_xyz` is a (3, 4) or (4, 4) transform applied to raw [x, y, z, 1]
    control points BEFORE `coord_scale`.
    """
    src = str(url_or_path)
    if src.startswith(("http://", "https://")):
        if cache_dir is not None:
            key = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
            p = Path(cache_dir) / f"umbilicus_{key}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.is_file():
                raw = _http_get_bytes(src)
                if raw is None:
                    raise FileNotFoundError(src)
                p.write_bytes(raw)
            data = json.loads(p.read_text())
        else:
            raw = _http_get_bytes(src)
            if raw is None:
                raise FileNotFoundError(src)
            data = json.loads(raw.decode("utf-8"))
    else:
        data = json.loads(Path(src).read_text())

    raw_xyz = np.asarray(
        [[float(pt["x"]), float(pt["y"]), float(pt["z"])] for pt in data["control_points"]],
        dtype=np.float64,
    )
    if affine_xyz is not None:
        A = np.asarray(affine_xyz, dtype=np.float64)
        hom = np.concatenate([raw_xyz, np.ones((len(raw_xyz), 1), dtype=np.float64)], axis=1)
        if A.shape == (3, 4):
            raw_xyz = hom @ A.T
        elif A.shape == (4, 4):
            raw_xyz = (hom @ A.T)[:, :3]
        else:
            raise ValueError(f"affine_xyz must be (3,4) or (4,4), got {A.shape}")

    raw_xyz = raw_xyz * float(coord_scale)
    order = np.argsort(raw_xyz[:, 2])
    raw_xyz = raw_xyz[order]
    zs = raw_xyz[:, 2]
    yxs = raw_xyz[:, [1, 0]]
    if len(zs) == 1:
        y0, x0 = yxs[0]

        def _const(z: np.ndarray | float) -> np.ndarray:
            arr = np.asarray(z, dtype=np.float64)
            return np.broadcast_to(np.array([y0, x0], dtype=np.float64), arr.shape + (2,)).copy()

        return _const

    # Deduplicate any identical z control points deterministically
    uz, idx = np.unique(zs, return_index=True)
    yxs = yxs[idx]
    interp = scipy.interpolate.interp1d(
        uz,
        yxs,
        axis=0,
        kind="linear",
        bounds_error=False,
        fill_value=(yxs[0], yxs[-1]) if clamp_ends else "extrapolate",
    )

    def _eval(z: np.ndarray | float) -> np.ndarray:
        return np.asarray(interp(z), dtype=np.float64)

    return _eval


def write_vc3d_point_collections(
    path: str | Path,
    collections: Sequence[dict[str, Any]],
    *,
    winding_is_absolute: bool = False,
) -> dict[str, Any]:
    """Write a VC3D/vc_object_store-compliant `vc_pointcollections_json_version: "1"` file.

    Each item in `collections` must contain:
      - `name`: str
      - `points_zyx`: (N, 3) array-like in volume ZYX coordinates (converted to VC3D [x, y, z])
      - `windings`: optional length-N sequence of floats or None (for `wind_a`)
      - `color`: optional [r, g, b] in [0, 1]
      - `metadata`: optional extra dict (merged with `winding_is_absolute`)

    Guarantees globally unique positive integer point IDs across all collections,
    as enforced by `vc_object_store` (`test_source_repairs.py`).
    """
    doc_collections: dict[str, Any] = {}
    next_point_id = 1

    for col_idx, col in enumerate(collections, start=1):
        pts_zyx = np.asarray(col["points_zyx"], dtype=np.float64)
        windings = col.get("windings")
        if windings is not None and len(windings) != len(pts_zyx):
            raise ValueError("windings length must match points_zyx length")

        points_dict: dict[str, Any] = {}
        for i, zyx in enumerate(pts_zyx):
            pid = str(next_point_id)
            next_point_id += 1
            entry: dict[str, Any] = {
                "p": [round(float(zyx[2]), 3), round(float(zyx[1]), 3), round(float(zyx[0]), 3)],
            }
            if windings is not None and windings[i] is not None and math.isfinite(float(windings[i])):
                entry["wind_a"] = round(float(windings[i]), 4)
            else:
                entry["wind_a"] = None
            points_dict[pid] = entry

        meta = dict(col.get("metadata", {}))
        meta["winding_is_absolute"] = bool(winding_is_absolute)
        color = col.get("color", [0.2, 0.85, 0.45])
        doc_collections[str(col_idx)] = {
            "name": str(col["name"]),
            "color": [float(c) for c in color],
            "metadata": meta,
            "points": points_dict,
        }

    document = {
        "vc_pointcollections_json_version": "1",
        "collections": doc_collections,
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(document, indent=2))
    return document
