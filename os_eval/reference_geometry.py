"""OS-Eval raw RPC and processed-raster coordinate conversions.

Raw GT values are passed to GDAL unchanged: xy(offset="ul"), floating rowcol.
This preserves the author's direct-GDAL numeric convention; it does NOT settle
whether the original annotation tool called those values zero- or one-based.
Processed raster coordinates, separately, use NumPy zero-based pixel centers.
No author C++ execution or independent GT-accuracy validation is implied.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import sys
import warnings

# Only this interpreter's module search path changes, never the installation.
_LOCAL_DEPS = str(Path(__file__).resolve().parent / "_deps")
if _LOCAL_DEPS not in sys.path:
    sys.path.insert(0, _LOCAL_DEPS)

import numpy as np
import rasterio
from affine import Affine
from rasterio.errors import TransformWarning
from rasterio.rpc import RPC
from rasterio.transform import RPCTransformer

__all__ = ["read_gt", "read_rpb", "ReferenceGeometry", "ReferenceGeometryError",
           "world_to_pixel", "pixel_to_world"]


class ReferenceGeometryError(RuntimeError):
    """An RPC/DEM transformation failed or its inverse did not converge."""


def _finite_pair(first: float, second: float, label: str) -> tuple[float, float]:
    first, second = float(first), float(second)
    if not (math.isfinite(first) and math.isfinite(second)):
        raise ValueError(f"{label} must be finite, got ({first}, {second})")
    return first, second


def read_gt(path: str | os.PathLike) -> dict[int, tuple[float, float] | None]:
    """Read ID x y records; either zero coordinate means missing.

    Blank lines are ignored. IDs must be integers and unique, including missing
    records. No reindexing, sorting, or raw-coordinate origin shift is applied.
    """
    path = Path(path)
    result: dict[int, tuple[float, float] | None] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"{path}:{number}: expected exactly ID x y")
        try:
            point_id = int(fields[0])
            x, y = _finite_pair(fields[1], fields[2], "GT coordinates")
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{path}:{number}: invalid GT record: {line!r}") from exc
        if point_id in result:
            raise ValueError(f"{path}:{number}: duplicate GT ID {point_id}")
        result[point_id] = None if x == 0 or y == 0 else (x, y)
    return result


_RPB_NAMES = {
    "lineoffset": "line_off", "sampoffset": "samp_off",
    "latoffset": "lat_off", "longoffset": "long_off",
    "heightoffset": "height_off", "linescale": "line_scale",
    "sampscale": "samp_scale", "latscale": "lat_scale",
    "longscale": "long_scale", "heightscale": "height_scale",
    "linenumcoef": "line_num_coeff", "linedencoef": "line_den_coeff",
    "sampnumcoef": "samp_num_coeff", "sampdencoef": "samp_den_coeff",
    "errbias": "err_bias", "errrand": "err_rand",
}
# Also accept GDAL-style LINE_OFF / LINE_NUM_COEFF spellings.
_RPB_NAMES.update({name.replace("_", ""): name for name in _RPB_NAMES.values()})
_REQUIRED_RPB = frozenset(_RPB_NAMES.values()) - {"err_bias", "err_rand"}
_COEFFICIENT_FIELDS = frozenset(name for name in _REQUIRED_RPB if name.endswith("_coeff"))
_RPB_ASSIGNMENT = re.compile(
    r"^[ \t]*([A-Za-z][A-Za-z0-9_]*)[ \t]*=[ \t]*(\([^;]*?\)|[^;\r\n]*)[ \t]*;?",
    re.MULTILINE,
)


def read_rpb(path: str | os.PathLike) -> RPC:
    """Parse author-style RPB scalars and four ordered 20-term coefficient lists.

    Multiline lists, decimal/scientific/Fortran-D numbers, optional error terms,
    and UTF-8 BOM are supported. RPC offsets are not shifted or reinterpreted.
    Missing/duplicate fields, malformed lists, and nonfinite numbers are errors.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    text = re.sub(r"/\*.*?\*/|//[^\r\n]*|\#[^\r\n]*", "", text, flags=re.DOTALL)
    values = {}
    for match in _RPB_ASSIGNMENT.finditer(text):
        name = _RPB_NAMES.get(match[1].replace("_", "").lower())
        if name is None:
            continue
        if name in values:
            raise ValueError(f"{path}: duplicate RPB field {name}")
        tokens = match[2].strip().strip("()").replace(",", " ").split()
        required_count = 20 if name in _COEFFICIENT_FIELDS else 1
        try:
            numbers = [float(token.replace("D", "E").replace("d", "e")) for token in tokens]
        except ValueError as exc:
            raise ValueError(f"{path}: invalid numeric RPB field {name}") from exc
        if len(numbers) != required_count or not all(map(math.isfinite, numbers)):
            raise ValueError(f"{path}: {name} requires {required_count} finite number(s)")
        values[name] = numbers if required_count == 20 else numbers[0]
    missing = _REQUIRED_RPB - values.keys()
    if missing:
        raise ValueError(f"{path}: missing RPB fields: {', '.join(sorted(missing))}")
    for name in ("line_scale", "samp_scale", "lat_scale", "long_scale", "height_scale"):
        if values[name] <= 0:
            raise ValueError(f"{path}: {name} must be positive")
    return RPC(**values)


def _identity(value):
    return value


class ReferenceGeometry:
    """Context-managed RPC/DEM transformation preserving floating raw pixels.

    Elevation is always supplied through RPC_DEM; there is no fixed tower-height
    assumption. GDAL's own pixel convention is retained. The default inverse
    stopping threshold is 1e-6 pixels, with at most 100 iterations. raw_to_world
    also verifies a floating-point reprojection residual to detect finite but
    unsuccessful inverse solutions. Paths may include GDAL /vsimem paths.
    """

    def __init__(self, rpb_path: str | os.PathLike, elevation_path: str | os.PathLike,
                 *, pixel_error: float = 1e-6, max_iterations: int = 100):
        self.rpb_path = Path(rpb_path)
        self.elevation_path = os.fspath(elevation_path)
        self.rpc = read_rpb(self.rpb_path)
        self.pixel_error = float(pixel_error)
        if not math.isfinite(self.pixel_error) or self.pixel_error <= 0:
            raise ValueError("pixel_error must be finite and positive")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not self.elevation_path:
            raise ValueError("elevation_path must not be empty")
        self.max_iterations = max_iterations
        self._transformer = None
        self._env = None

    def __enter__(self) -> ReferenceGeometry:
        if self._transformer is not None:
            raise RuntimeError("ReferenceGeometry context is already open")
        self._env = rasterio.Env()
        self._env.__enter__()
        try:
            self._transformer = RPCTransformer(
                self.rpc,
                RPC_DEM=self.elevation_path,
                RPC_PIXEL_ERROR_THRESHOLD=self.pixel_error,
                RPC_MAX_ITERATIONS=self.max_iterations,
            )
        except Exception as exc:
            self._env.__exit__(None, None, None)
            self._env = None
            raise ReferenceGeometryError(
                f"Cannot initialize RPC_DEM geometry for {self.rpb_path}: {exc}"
            ) from exc
        return self

    def close(self) -> None:
        transformer, env = self._transformer, self._env
        self._transformer = self._env = None
        try:
            if transformer is not None:
                transformer.close()
        finally:
            if env is not None:
                env.__exit__(None, None, None)

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.close()
        return False

    def _require_open(self):
        if self._transformer is None:
            raise RuntimeError("Use ReferenceGeometry inside a 'with' context")
        return self._transformer

    def world_to_raw(self, lon: float, lat: float) -> tuple[float, float]:
        """Return unrounded raw (x=column, y=row), without manual origin shifts."""
        transformer = self._require_open()
        lon, lat = _finite_pair(lon, lat, "world coordinates")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", TransformWarning)
                row, col = transformer.rowcol(lon, lat, op=_identity)
            x, y = _finite_pair(col, row, "RPC raw output")
        except Exception as exc:
            raise ReferenceGeometryError(
                f"WorldToRaw RPC_DEM projection failed at ({lon}, {lat}): {exc}"
            ) from exc
        return x, y

    def raw_to_world(self, x: float, y: float) -> tuple[float, float]:
        """Invert raw GT (x,y) using RPC_DEM; reject nonconvergence/NaN/inf."""
        transformer = self._require_open()
        x, y = _finite_pair(x, y, "raw coordinates")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", TransformWarning)
                lon, lat = transformer.xy(y, x, offset="ul")
            lon, lat = _finite_pair(lon, lat, "RPC world output")
            back_x, back_y = self.world_to_raw(lon, lat)
        except Exception as exc:
            raise ReferenceGeometryError(
                f"RawGTtoWorld inverse failed/nonconvergent at ({x}, {y}): {exc}"
            ) from exc
        residual = max(abs(back_x - x), abs(back_y - y))
        # Small allowance only for arithmetic in the verification projection.
        if residual > self.pixel_error + 1e-8:
            raise ReferenceGeometryError(
                f"RawGTtoWorld inverse did not converge at ({x}, {y}): "
                f"reprojection residual {residual:.9g} pixels exceeds "
                f"{self.pixel_error:.9g} (max iterations {self.max_iterations})"
            )
        return lon, lat


def world_to_pixel(transform: Affine, lon: float, lat: float) -> np.ndarray:
    """World -> NumPy zero-based floating pixel-center (x,y), shape (2,)."""
    lon, lat = _finite_pair(lon, lat, "world coordinates")
    corner_x, corner_y = (~transform) * (lon, lat)
    return np.asarray(_finite_pair(corner_x - 0.5, corner_y - 0.5, "pixel output"),
                      dtype=np.float64)


def pixel_to_world(transform: Affine, x: float, y: float) -> np.ndarray:
    """NumPy zero-based floating pixel-center (x,y) -> world, shape (2,)."""
    x, y = _finite_pair(x, y, "pixel coordinates")
    lon, lat = transform * (x + 0.5, y + 0.5)
    return np.asarray(_finite_pair(lon, lat, "world output"), dtype=np.float64)
