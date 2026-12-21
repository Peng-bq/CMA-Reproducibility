"""Scoped BSQ patch preparation for the three frozen Gate-D3 development scenes.

There is no inference or model loading here. Binding a scene opens headers
and two development coordinate members, and checks raster lengths by stat.
Only sample(), read_label(), and training_statistics() read raster bytes.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np


_MASK_MANIFEST = "final_evidence/realistic_degradation/realistic_degradation_protocol_manifest.json"
_MASK_SHA256 = "df03f3ec044ca2991788f57ab17f46afdaf86ea552ae3dca4345b550fb87350e"
_CONTROLLED = {
    "random_drop_30": ("random_drop", 0.30), "contiguous_drop_20": ("contiguous_drop", 0.20),
    "random_drop_10": ("random_drop", 0.10), "random_drop_50": ("random_drop", 0.50),
    "contiguous_drop_10": ("contiguous_drop", 0.10), "contiguous_drop_30": ("contiguous_drop", 0.30),
}
_TRAIN_CONDITIONS = ("clean", "random_drop_30", "contiguous_drop_20")
_BINARY_DTYPES = {1: np.dtype("u1"), 2: np.dtype("<i2"), 4: np.dtype("<f4")}


@dataclass(frozen=True)
class _SceneLock:
    scene_id: str
    sensor_id: str
    path_prefix: str
    binary_suffix: str
    shape: tuple[int, int, int]
    type_code: int
    seeds: tuple[int, ...]
    cube_header_sha: str
    label_header_sha: str
    wave_sha: str
    train_sha: str
    val_sha: str


_SCENES = {
    "hanchuan": _SceneLock(
        "HanChuan", "Headwall Nano-Hyperspec", "whu_hi/HanChuan/WHU-Hi-HanChuan", "",
        (1217, 303, 274), 4, (20260911, 20260912, 20260913),
        "7dc22d9941622a5a88296ec3cbbdc411989d11319e19185d601da096bc64d1dd",
        "e34b683cd7395fb90307024239a24afb2a073f7548613cf9897c0046e6864475",
        "1c4cdfebd76680149eb5961fb838cdc7fd40cd6d80315c1e5179b80f5b63a541",
        "6f046aecd3e8a2e4d5196fdccd4b84ab722a9e92abb062d451933daa9403425d",
        "2ccd8cd1f7002d452bc65d4ac06a06d23ff823f131bb702d89ef13b768452d09"),
    "honghu": _SceneLock(
        "HongHu", "Headwall Nano-Hyperspec", "whu_hi/HongHu/WHU-Hi-HongHu", ".bsq",
        (940, 475, 270), 4, (20260911,),
        "f09c34be751fd5582c1dd9e999af9056e16bb3019a606d3d69a73fa80a9f8eca",
        "b11270541610e191cae9465c7a9095c364fe5bc2efd9d191b1f33c1b18fcb370",
        "ec46460ea65454b3e76e6baa5bbc7bb8cff3b1d0eb20b21cc6543a8ade0fded6",
        "3046cf01208882685bb89a88232c0034629050aecb11887ca78fe32ca49bf3cc",
        "8098e67a58fc126cdbe56d2aab7889cc51c17e8c0c7d9bc26b2dafd6f60b9965"),
    "salinas": _SceneLock(
        "Salinas", "AVIRIS-Classic", "salinas/prepared/Salinas_corrected", ".bsq",
        (512, 217, 204), 2, (20260911,),
        "06bfbd45d5978185085bab1df6c5ab0da9295aa4d464fc2652139d724499e508",
        "efd1611cd7c8116251b467ebe1cb4dd1d39d34b7d5ddeff01f8c406824e393f2",
        "4c3bdaa69525839fb1607d7679146ee69f5a11a6aa02f4d9f199c386119b2af9",
        "c60438fc621b1f79c3d2afc2f23718532ee1ca6cd327efd6eaab459cf8fff93a",
        "02b8a09b26fe8d78e4e081d195b5fb203b37d70f061c4e63ef178f79d5779ef4"),
}


def _checked_path(root: Path, relative: str) -> Path:
    path = root / relative
    if path.resolve(strict=True) != path or not path.is_file() or not path.is_relative_to(root):
        raise ValueError(f"Unexpected registered file path: {path}")
    return path


def _verified_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Metadata fingerprint mismatch: {path}")
    return data


def _development_coordinates(path: Path, train_sha: str, val_sha: str) -> dict[str, np.ndarray]:
    coordinates = {}
    with ZipFile(path) as archive:
        for role, expected in (("train", train_sha), ("val", val_sha)):
            with archive.open(role + ".npy") as member:
                array = np.load(member, allow_pickle=False)
            if array.dtype != np.dtype("<i4") or array.ndim != 2 or array.shape[1] != 2:
                raise ValueError(f"Unexpected {role} coordinate array")
            if sha256(array.tobytes(order="C")).hexdigest() != expected:
                raise ValueError(f"Unexpected {role} coordinate fingerprint")
            coordinates[role] = array.astype(np.int64)
    return coordinates


def _reflect(indices: np.ndarray, length: int) -> np.ndarray:
    if length == 1:
        return np.zeros_like(indices)
    period = 2 * (length - 1)
    positions = np.mod(indices, period)
    return np.minimum(positions, period - positions)


@dataclass(frozen=True)
class _Bsq:
    path: Path
    shape: tuple[int, int, int]
    dtype: np.dtype

    def __post_init__(self) -> None:
        if len(self.shape) != 3 or any(n < 1 for n in self.shape) or self.dtype not in _BINARY_DTYPES.values():
            raise ValueError("Only audited little-endian BSQ raster types are supported")
        if self.path.stat().st_size != self.byte_count:
            raise ValueError(f"Raster byte length mismatch: {self.path}")

    @property
    def byte_count(self) -> int:
        height, width, bands = self.shape
        return height * width * bands * self.dtype.itemsize

    def _open(self):
        stream = self.path.open("rb", buffering=0)
        if os.fstat(stream.fileno()).st_size != self.byte_count:
            stream.close()
            raise ValueError(f"Raster byte length changed: {self.path}")
        return stream

    def _row_span(self, stream, band: int, row: int, first: int, last: int) -> np.ndarray:
        height, width, bands = self.shape
        if not (0 <= band < bands and 0 <= row < height and 0 <= first <= last < width):
            raise ValueError("Requested BSQ interval is outside the raster")
        itemsize = self.dtype.itemsize
        offset = ((band * height + row) * width + first) * itemsize
        size = (last - first + 1) * itemsize
        stream.seek(offset)
        data = stream.read(size)
        if len(data) != size:
            raise OSError(f"Short bounded read at offset {offset}: {self.path}")
        return np.frombuffer(data, dtype=self.dtype)

    def _center_spectra(self, centers: np.ndarray) -> np.ndarray:
        spectra = np.empty((len(centers), self.shape[2]), dtype=np.float64, order="C")
        points = centers.tolist()
        with self._open() as stream:
            for band in range(self.shape[2]):
                for index, (row, col) in enumerate(points):
                    spectra[index, band] = self._row_span(stream, band, row, col, col)[0]
        return spectra

    def _patch_hwc(self, row: int, col: int, radius: int) -> np.ndarray:
        rows = _reflect(np.arange(row - radius, row + radius + 1), self.shape[0])
        cols = _reflect(np.arange(col - radius, col + radius + 1), self.shape[1])
        unique_rows, position = np.unique(rows, return_inverse=True)
        first, last = int(cols.min()), int(cols.max())
        # Consecutive reflected indices change by one, so no unapproved
        # columns lie inside the interval. Reuse duplicate reflected rows.
        if np.unique(cols).size != last - first + 1:
            raise ValueError("Non-contiguous reflected support")
        window = np.empty((len(unique_rows), last - first + 1, self.shape[2]), dtype=np.float32)
        with self._open() as stream:
            for band in range(self.shape[2]):
                for index, data_row in enumerate(unique_rows.tolist()):
                    window[index, :, band] = self._row_span(stream, band, data_row, first, last)
        return window[position[:, None], (cols - first)[None, :], :]

    def _label_at(self, row: int, col: int) -> int:
        with self._open() as stream:
            value = int(self._row_span(stream, 0, row, col, col)[0]) - 1
        if value < 0:
            raise ValueError("Background coordinates cannot be sampled")
        return value


def _check_header(header: dict, shape: tuple[int, int, int], type_code: int) -> None:
    layout = (tuple(int(header[key]) for key in ("lines", "samples", "bands")),
              header["interleave"].lower(), int(header["data type"]), int(header["byte order"]),
              int(header["header offset"]))
    if layout != (shape, "bsq", type_code, 0, 0) or any(
        header.get(key) for key in ("major frame offsets", "minor frame offsets")
    ):
        raise ValueError("ENVI header does not match the audited zero-offset BSQ layout")


def _controlled_mask(wave: np.ndarray, sample_id: str, seed: int, kind: str, severity: float) -> np.ndarray:
    key = f"{seed}|{sample_id}|{kind}|{severity}".encode()
    rng = np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], "little"))
    if kind == "random_drop":
        keep = max(8, int(round(wave.size * (1.0 - severity))))
        valid = np.zeros(wave.size, dtype=bool)
        valid[rng.choice(wave.size, size=keep, replace=False)] = True
    else:
        span = float(wave[-1] - wave[0]) * severity
        start = rng.uniform(float(wave[0]), float(wave[-1]) - span)
        valid = (wave < start) | (wave > start + span)
    if int(valid.sum()) < 8:
        raise ValueError("Controlled condition leaves fewer than eight bands")
    return valid


class DevelopmentPatchReader:
    """Use for_scene() to bind exactly one registered development scene."""

    @classmethod
    def for_scene(cls, project_root: str | Path, scene: str) -> DevelopmentPatchReader:
        if scene not in _SCENES:
            raise ValueError("Select hanchuan, honghu, or salinas")
        from spectral import envi

        root = resolve_asset_path(project_root).resolve(strict=True)
        lock = _SCENES[scene]
        cube_prefix = "data/raw/" + lock.path_prefix
        label_prefix = cube_prefix.replace("Salinas_corrected", "Salinas") + "_gt"
        cube_header = _checked_path(root, cube_prefix + ".hdr")
        label_header = _checked_path(root, label_prefix + ".hdr")
        _verified_bytes(cube_header, lock.cube_header_sha)
        _verified_bytes(label_header, lock.label_header_sha)
        cube_meta = envi.read_envi_header(str(cube_header))
        label_meta = envi.read_envi_header(str(label_header))
        label_shape = (*lock.shape[:2], 1)
        _check_header(cube_meta, lock.shape, lock.type_code)
        _check_header(label_meta, label_shape, 1)
        wave = np.asarray([float(w) for w in cube_meta["wavelength"]], dtype=np.dtype("<f4"))
        if sha256(wave.tobytes()).hexdigest() != lock.wave_sha:
            raise ValueError("Wavelength order/values changed")
        split = _checked_path(root, f"runs/spatial_replication/preflight/{scene}/rep_fold_1/split.npz")
        coords = _development_coordinates(split, lock.train_sha, lock.val_sha)
        manifest = json.loads(_verified_bytes(_checked_path(root, _MASK_MANIFEST), _MASK_SHA256))
        spec = next(row for row in manifest["scenes"] if row["scene_key"] == scene)
        heldout = {v["degradation_condition"]: v["masked_band_indices_0_based"] for v in spec["conditions"]}
        cube = _Bsq(_checked_path(root, cube_prefix + lock.binary_suffix), lock.shape, _BINARY_DTYPES[lock.type_code])
        labels = _Bsq(_checked_path(root, label_prefix + lock.binary_suffix), label_shape, _BINARY_DTYPES[1])
        return cls(cube, labels, coords, wave, lock.scene_id, lock.sensor_id, str(cube_header),
                   lock.seeds, heldout, patch_size=11)

    def __init__(self, cube: _Bsq, labels: _Bsq, coordinates: dict[str, np.ndarray],
                 wavelength: np.ndarray, scene_id: str, sensor_id: str, metadata_source: str,
                 seeds: tuple[int, ...], heldout: dict[str, list[int]], *, patch_size: int) -> None:
        if set(coordinates) != {"train", "val"} or patch_size < 1 or patch_size % 2 != 1:
            raise ValueError("Exact Train and Val allowlists and an odd patch size are required")
        if labels.shape != (*cube.shape[:2], 1) or labels.dtype != _BINARY_DTYPES[1]:
            raise ValueError("Label layout must be uint8 on the cube's spatial grid")
        self._cube, self._labels = cube, labels
        self._coordinates = {}
        for role in ("train", "val"):
            points = np.array(coordinates[role], copy=True)
            if (points.ndim != 2 or points.shape[1] != 2 or not len(points) or points.dtype.kind not in "iu"
                    or np.any(points < 0) or np.any(points >= cube.shape[:2])
                    or len(np.unique(points, axis=0)) != len(points)):
                raise ValueError(f"Invalid coordinate allowlist: {role}")
            points.flags.writeable = False
            self._coordinates[role] = points
        self._wave = np.array(wavelength, dtype=np.float32, copy=True)
        if (self._wave.shape != (cube.shape[2],) or not np.isfinite(self._wave).all()
                or not np.all(np.diff(self._wave) > 0)):
            raise ValueError("Invalid fixed wavelength grid")
        self._wave.flags.writeable = False
        self.scene_id, self.sensor_id, self.metadata_source = scene_id, sensor_id, metadata_source
        self._seeds = tuple(seeds)
        self._heldout = {name: tuple(indices) for name, indices in heldout.items()}
        for indices in self._heldout.values():
            if (not indices or any(type(i) is not int or i < 0 or i >= cube.shape[2] for i in indices)
                    or cube.shape[2] - len(set(indices)) < 8):
                raise ValueError("Held-out mask is incompatible with the wavelength grid")
        self._radius = patch_size // 2
        self._statistics = None

    def count(self, split: str) -> int:
        if split not in ("train", "val"):
            raise ValueError("Only Train and Val are available")
        return len(self._coordinates[split])

    def _center(self, split: str, index: int) -> tuple[int, int]:
        count = self.count(split)
        if type(index) is not int or not 0 <= index < count:
            raise IndexError("Index is outside the development allowlist")
        row, col = self._coordinates[split][index]
        return int(row), int(col)

    def training_statistics(self) -> tuple[np.ndarray, np.ndarray]:
        if self._statistics is None:
            # Same float64 matrix layout, reduction, floor, and fp32 cast as
            # compute_band_statistics on the original BSQ HWC view.
            spectra = self._cube._center_spectra(self._coordinates["train"])
            mean = spectra.mean(axis=0).astype(np.float32)
            std = np.maximum(spectra.std(axis=0), 1e-6).astype(np.float32)
            if not np.isfinite(mean).all() or not np.isfinite(std).all():
                raise ValueError("Training-center normalization is nonfinite")
            self._statistics = mean, std
        mean, std = self._statistics
        return mean.copy(), std.copy()

    def read_label(self, split: str, index: int) -> int:
        """Read one registered center. Val callers can use archived labels instead."""
        return self._labels._label_at(*self._center(split, index))

    def view_metadata(self, split: str, index: int, seed: int, condition: str = "clean") -> dict:
        """Build the canonical mask and sample metadata without reading any raster."""
        row, col = self._center(split, index)
        if seed not in self._seeds or (split == "train" and condition not in _TRAIN_CONDITIONS):
            raise ValueError("Seed or training condition is outside the frozen design")
        sample_id = f"{self.scene_id}:{row}:{col}"
        valid = np.ones(self._wave.size, dtype=bool)
        if condition in _CONTROLLED:
            kind, severity = _CONTROLLED[condition]
            valid = _controlled_mask(self._wave, sample_id, seed, kind, severity)
            sample_id += f":{kind}:{severity}:fixed_grid"
        elif condition in self._heldout:
            valid[list(self._heldout[condition])] = False
            sample_id += f":sealed:{condition}"
        elif condition != "clean":
            raise ValueError("Unknown evaluation condition")
        return {"band_valid_mask": valid, "wavelength_nm": self._wave.copy(),
                "sample_id": sample_id, "split_id": f"conditional-adapter:{seed}:{split}",
                "scene_id": self.scene_id, "sensor_id": self.sensor_id,
                "metadata_source": self.metadata_source, "bandwidth_nm": None}

    def sample(self, split: str, index: int, seed: int, condition: str = "clean") -> dict:
        item = self.view_metadata(split, index, seed, condition)
        row, col = self._center(split, index)
        mean, std = self.training_statistics()
        raw = self._cube._patch_hwc(row, col, self._radius)
        patch = np.ascontiguousarray(((raw - mean[None, None, :]) / std[None, None, :]).transpose(2, 0, 1))
        patch[~item["band_valid_mask"]] = 0.0
        if not np.isfinite(patch).all():
            raise ValueError("Normalized observed patch is nonfinite")
        item["x"] = patch
        return item
