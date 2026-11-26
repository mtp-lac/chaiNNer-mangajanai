"""Exact ctypes bindings for libaji's still-image C ABI (``include/aji_image.h`` v1)."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import sys
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    c_char,
    c_char_p,
    c_int,
    c_size_t,
    c_ssize_t,
    c_uint32,
    c_uint64,
    c_void_p,
)
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import Any

AJI_IMAGE_API_VERSION = 1

# Windows LoadLibraryEx flags: LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
_WIN_LOAD_FLAGS = 0x00001100


class AjiBackend(IntEnum):
    TENSORRT = 1
    DIRECTML = 2
    TENSORRT_RTX = 3
    VULKAN = 4


class AjiStatus(IntEnum):
    OK = 0
    ERR = -1
    ERR_ARGS = -2
    NOT_READY = -3
    CANCELLED = -4
    ERR_NO_MEM = -5


class AjiModelState(IntEnum):
    READY = 0
    BUILDING = 1
    FAILED = -1


class AjiLoadFlags(IntFlag):
    NONE = 0
    ASYNC_BUILD = 1
    EVEN_TILES = 2


# C callbacks
AJI_LOG_FN = CFUNCTYPE(None, c_void_p, c_int, c_char_p)
AJI_PROGRESS_FN = CFUNCTYPE(c_int, c_void_p, c_int, c_int)


class AjiImgDevice(Structure):
    _fields_ = [
        ("id", c_uint64),
        ("name", c_char * 128),
        ("vram_bytes", c_uint64),
        ("sm_major", c_int),
        ("sm_minor", c_int),
    ]


class AjiImgCreateParams(Structure):
    _fields_ = [
        ("api_version", c_uint32),
        ("backend", c_int),
        ("device_id", c_uint64),
        ("cache_dir", c_char_p),
        ("trtexec", c_char_p),
        ("trtexec_env", c_char_p),
        ("log", AJI_LOG_FN),
        ("log_opaque", c_void_p),
    ]


class AjiImgModelParams(Structure):
    _fields_ = [
        ("onnx_path", c_char_p),
        ("tile_w", c_int),
        ("tile_h", c_int),
        ("overlap", c_int),
        ("flags", c_int),
    ]


class AjiImgModelInfo(Structure):
    _fields_ = [
        ("scale", c_int),
        ("in_channels", c_int),
        ("out_channels", c_int),
        ("tile_w", c_int),
        ("tile_h", c_int),
        ("overlap", c_int),
    ]


class AjiImgBuffer(Structure):
    _fields_ = [
        ("width", c_int),
        ("height", c_int),
        ("channels", c_int),
        ("stride", c_ssize_t),
        ("data", c_void_p),
    ]


class AjiImgMemory(Structure):
    _fields_ = [
        ("device_free", c_uint64),
        ("device_total", c_uint64),
        ("ctx_activations", c_uint64),
        ("ctx_scratch", c_uint64),
        ("model_weights", c_uint64),
        ("model_activations", c_uint64),
        ("model_buffers", c_uint64),
        ("activations_shared", c_int),
    ]


class AjiLibraryNotFoundError(FileNotFoundError):
    """Raised when ``aji.dll`` / ``libaji.so`` cannot be located."""


def _lib_filenames() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("aji.dll",)
    if sys.platform == "darwin":
        return ("libaji.dylib",)
    return ("libaji.so",)


def _resolve_candidate(candidate: Path) -> Path | None:
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        for sub in (candidate, candidate / "inference", candidate / "bin"):
            for name in _lib_filenames():
                p = sub / name
                if p.is_file():
                    return p
    return None


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    result: list[Path] = []
    for p in paths:
        try:
            resolved = p.resolve()
        except OSError:
            resolved = p
        key = os.path.normcase(str(resolved))
        if key not in seen:
            seen.add(key)
            result.append(resolved)
    return result


def _read_aji_runtime_json(lib_path: Path | None) -> dict[str, Any] | None:
    if lib_path is None:
        return None
    manifest_path = lib_path.parent / "aji-runtime.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _store_root_from_manifest(manifest: dict[str, Any] | None) -> Path | None:
    if not manifest:
        return None
    raw_paths: list[str] = []
    for key in ("trt", "trtrtx"):
        val = manifest.get(key)
        if isinstance(val, str) and val:
            raw_paths.append(val)
    for key in ("trt_builder", "models"):
        val = manifest.get(key)
        if isinstance(val, list):
            raw_paths.extend(v for v in val if isinstance(v, str) and v)
    for raw in raw_paths:
        p = Path(raw)
        for parent in p.parents:
            if parent.name.lower() == "packs" and parent.parent.is_dir():
                return parent.parent
    return None


def _version_sort_key(name: str) -> tuple[tuple[int, int | str], ...]:
    """Natural numeric version sort key so ``11.10.0`` sorts above ``11.9.0`` and ``9.3.0``."""
    tokens: list[tuple[int, int | str]] = []
    for tok in re.findall(r"\d+|[^\d]+", name):
        if tok.isdigit():
            tokens.append((1, int(tok)))
        else:
            tokens.append((0, tok.lower()))
    return tuple(tokens)


def _has_valid_manifest_runtime(manifest: dict[str, Any] | None) -> bool:
    if not manifest:
        return False
    for key in ("trt", "trtrtx"):
        val = manifest.get(key)
        if isinstance(val, str) and val and Path(val).is_dir():
            return True
    return False


def discover_aji_store_dirs(lib_path: Path | None = None) -> list[Path]:
    """Return existing MangaJaNai / aji runtime store directories in precedence order.

    Precedence:
    1. ``AJI_STORE_DIR`` / ``AJI_HOME`` environment overrides
    2. Active store referenced by ``aji-runtime.json`` beside ``lib_path``
    3. Shared user store (``%LOCALAPPDATA%\\the-database\\aji`` on Windows)
    4. Adjacent ``runtime`` directory beside ``lib_path`` (or ``../runtime`` from ``inference/``)
    5. Default app-local store (``%LOCALAPPDATA%\\Programs\\MangaJaNaiConverterGui\\runtime``)
    """
    candidates: list[Path] = []

    for env_var in ("AJI_STORE_DIR", "AJI_HOME"):
        env_val = os.environ.get(env_var)
        if env_val:
            candidates.append(Path(env_val))

    manifest_store = _store_root_from_manifest(_read_aji_runtime_json(lib_path))
    if manifest_store is not None:
        candidates.append(manifest_store)

    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(Path(local_app) / "the-database" / "aji")
    else:
        xdg_data = os.environ.get("XDG_DATA_HOME")
        if xdg_data:
            candidates.append(Path(xdg_data) / "the-database" / "aji")
        candidates.append(Path.home() / ".local" / "share" / "the-database" / "aji")

    if lib_path is not None:
        parent = lib_path.parent
        candidates.append(parent / "runtime")
        if parent.name.lower() == "inference":
            candidates.append(parent.parent / "runtime")

    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            local_path = Path(local_app)
            candidates.extend(
                [
                    local_path / "Programs" / "MangaJaNaiConverterGui" / "runtime",
                    local_path / "MangaJaNaiConverterGui" / "runtime",
                ]
            )
            programs_dir = local_path / "Programs"
            if programs_dir.is_dir():
                for child in sorted(programs_dir.glob("MangaJaNai*")):
                    candidates.append(child / "runtime")

    return _dedupe_paths([c for c in candidates if c.is_dir()])


def _iter_pack_versions(packs_dir: Path, pattern: str) -> list[Path]:
    if not packs_dir.is_dir():
        return []
    found: list[Path] = []
    for pack_root in sorted(packs_dir.glob(pattern)):
        if not pack_root.is_dir():
            continue
        versions = [v for v in pack_root.iterdir() if v.is_dir()]
        versions.sort(key=lambda p: _version_sort_key(p.name), reverse=True)
        found.extend(versions)
    return found


def _select_compatible_sm_packs(packs_dir: Path, trt_ver_name: str) -> list[Path]:
    """Pick at most one compatible ``trt-sm*`` version per SM family matching ``trt_ver_name``."""
    if not packs_dir.is_dir():
        return []
    base_ver = trt_ver_name.split("-", 1)[0]
    ver_parts = base_ver.split(".")
    major_minor = ".".join(ver_parts[:2]) + "." if len(ver_parts) >= 2 else base_ver

    selected: list[Path] = []
    for sm_root in sorted(packs_dir.glob("trt-sm*")):
        if not sm_root.is_dir():
            continue
        versions = [v for v in sm_root.iterdir() if v.is_dir()]
        versions.sort(key=lambda p: _version_sort_key(p.name), reverse=True)
        exact = [v for v in versions if v.name.split("-", 1)[0] == base_ver]
        if exact:
            selected.append(exact[0])
            continue
        compat = [v for v in versions if v.name.startswith(major_minor)]
        if compat:
            selected.append(compat[0])
    return selected


def discover_runtime_pack_dirs(lib_path: Path | None = None) -> list[Path]:
    """Return one deterministic, compatible set of TensorRT / TensorRT-RTX runtime pack dirs."""
    manifest = _read_aji_runtime_json(lib_path)
    if _has_valid_manifest_runtime(manifest) and manifest is not None:
        manifest_dirs: list[Path] = []
        for key in ("trt", "trtrtx"):
            val = manifest.get(key)
            if isinstance(val, str) and val and Path(val).is_dir():
                manifest_dirs.append(Path(val))
        builders = manifest.get("trt_builder")
        if isinstance(builders, list):
            for val in builders:
                if isinstance(val, str) and val and Path(val).is_dir():
                    manifest_dirs.append(Path(val))
        return _dedupe_paths(manifest_dirs)

    dirs: list[Path] = []
    cuda_suffix: str | None = None
    stores = discover_aji_store_dirs(lib_path)

    for store in stores:
        packs_dir = store / "packs"
        trt_versions = _iter_pack_versions(packs_dir, "trt-runtime")
        if trt_versions:
            best_trt = trt_versions[0]
            dirs.append(best_trt)
            if "-cuda" in best_trt.name:
                cuda_suffix = "-cuda" + best_trt.name.split("-cuda", 1)[1]
            dirs.extend(_select_compatible_sm_packs(packs_dir, best_trt.name))
            break

    for store in stores:
        packs_dir = store / "packs"
        rtx_versions = _iter_pack_versions(packs_dir, "trtrtx-runtime")
        if rtx_versions:
            if cuda_suffix:
                matching = [v for v in rtx_versions if v.name.endswith(cuda_suffix)]
                dirs.append(matching[0] if matching else rtx_versions[0])
            else:
                dirs.append(rtx_versions[0])
            break

    return _dedupe_paths(dirs)


def discover_trtexec_path(lib_path: Path | None = None) -> Path | None:
    """Locate ``trtexec`` / ``trtexec.exe`` from env, ``aji-runtime.json``, or aji stores."""
    exe_name = "trtexec.exe" if sys.platform == "win32" else "trtexec"
    candidates: list[Path] = []

    env_val = os.environ.get("AJI_TRTEXEC")
    if env_val:
        p = Path(env_val)
        candidates.append(p / exe_name if p.is_dir() else p)

    manifest = _read_aji_runtime_json(lib_path)
    if manifest:
        trt_dir = manifest.get("trt")
        if isinstance(trt_dir, str) and trt_dir:
            candidates.append(Path(trt_dir) / exe_name)

    if lib_path is not None:
        candidates.append(lib_path.parent / exe_name)

    for store in discover_aji_store_dirs(lib_path):
        for ver_dir in _iter_pack_versions(store / "packs", "trt-runtime"):
            candidates.append(ver_dir / exe_name)

    which_trtexec = shutil.which(exe_name)
    if which_trtexec:
        candidates.append(Path(which_trtexec))

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def discover_engine_cache_dir(lib_path: Path | None = None) -> Path | None:
    """Return an existing MangaJaNai TensorRT engine cache directory if present.

    Checks ``<store>/engines/mangajanai-gui`` and ``<store>/engines`` inside
    ``%LOCALAPPDATA%\\the-database\\aji`` and
    ``%LOCALAPPDATA%\\Programs\\MangaJaNaiConverterGui\\runtime``.
    """
    for store in discover_aji_store_dirs(lib_path):
        for rel in (Path("engines") / "mangajanai-gui", Path("engines")):
            cand = store / rel
            if cand.is_dir():
                return cand.resolve()
    return None


def discover_model_dirs(lib_path: Path | None = None) -> list[Path]:
    """Return existing MangaJaNai ONNX model pack directories."""
    dirs: list[Path] = []
    manifest = _read_aji_runtime_json(lib_path)
    if manifest:
        models = manifest.get("models")
        if isinstance(models, list):
            for val in models:
                if isinstance(val, str) and Path(val).is_dir():
                    dirs.append(Path(val))

    for store in discover_aji_store_dirs(lib_path):
        dirs.extend(_iter_pack_versions(store / "packs", "models-*"))

    return _dedupe_paths(dirs)


def discover_libaji_path(configured_dir: str | Path | None = None) -> Path:
    """Locate ``aji.dll`` or ``libaji.so`` using explicit config, env, package bin, and standard dirs."""
    candidates: list[Path] = []

    if configured_dir:
        candidates.append(Path(configured_dir))

    for env_var in ("AJI_LIB_PATH", "AJI_LIB_DIR"):
        env_val = os.environ.get(env_var)
        if env_val:
            candidates.append(Path(env_val))

    pkg_dir = Path(__file__).resolve().parent
    candidates.append(pkg_dir / "bin")

    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        app_data = os.environ.get("APPDATA")
        prog_files = os.environ.get("ProgramFiles")
        if local_app:
            local_path = Path(local_app)
            candidates.extend(
                [
                    local_path / "Programs" / "MangaJaNaiConverterGui" / "inference",
                    local_path / "Programs" / "MangaJaNaiConverterGui" / "runtime",
                    local_path / "Programs" / "MangaJaNaiConverterGui",
                    local_path / "the-database" / "aji",
                    local_path / "MangaJaNaiConverterGui" / "inference",
                    local_path / "MangaJaNaiConverterGui" / "runtime",
                    local_path / "MangaJaNaiConverterGui",
                    local_path / "MangaJaNai",
                ]
            )
            programs_dir = local_path / "Programs"
            if programs_dir.is_dir():
                for child in sorted(programs_dir.glob("MangaJaNai*")):
                    candidates.append(child)
                    candidates.append(child / "runtime")
        if app_data:
            candidates.extend(
                [
                    Path(app_data) / "MangaJaNaiConverterGui",
                    Path(app_data) / "MangaJaNai",
                ]
            )
        if prog_files:
            pf_path = Path(prog_files)
            candidates.append(pf_path / "MangaJaNai")
            if pf_path.is_dir():
                for child in sorted(pf_path.glob("MangaJaNai*")):
                    candidates.append(child)
        for name in _lib_filenames():
            found = shutil.which(name)
            if found:
                candidates.append(Path(found))
    else:
        candidates.extend(
            [
                Path("/usr/local/lib"),
                Path("/usr/lib"),
                Path.home() / ".local" / "lib",
            ]
        )

    for cand in candidates:
        resolved = _resolve_candidate(cand)
        if resolved is not None:
            return resolved.resolve()

    searched = ", ".join(str(c) for c in candidates[:8])
    raise AjiLibraryNotFoundError(
        "Could not find MangaJaNai inference library (aji.dll / libaji.so). "
        "Install MangaJaNaiConverterGui (default: %LOCALAPPDATA%\\Programs\\MangaJaNaiConverterGui), "
        "place the binaries in chaiNNer_mangajanai/bin/, or set AJI_LIB_DIR / AJI_LIB_PATH. "
        f"Searched: {searched}"
    )


def _bind_required(
    lib: Any,
    name: str,
    argtypes: list[Any],
    restype: Any,
) -> Any:
    fn = getattr(lib, name, None)
    if fn is None:
        raise RuntimeError(f"libaji library is missing required symbol '{name}'")
    fn.argtypes = argtypes
    fn.restype = restype
    return fn


def _bind_optional(
    lib: Any,
    name: str,
    argtypes: list[Any],
    restype: Any,
) -> Any | None:
    fn = getattr(lib, name, None)
    if fn is None:
        return None
    fn.argtypes = argtypes
    fn.restype = restype
    return fn


class AjiLibrary:
    """Bound handle to ``aji.dll`` / ``libaji.so`` exposing ``include/aji_image.h`` v1."""

    def __init__(
        self,
        raw_lib: Any,
        path: Path | None = None,
        dll_dir_handle: Any = None,
    ) -> None:
        self.raw = raw_lib
        self.path = path
        self._dll_dir_handle = dll_dir_handle

        self.aji_img_enum_devices = _bind_required(
            raw_lib,
            "aji_img_enum_devices",
            [c_int, POINTER(AjiImgDevice), c_int],
            c_int,
        )
        self.aji_img_create = _bind_required(
            raw_lib,
            "aji_img_create",
            [POINTER(AjiImgCreateParams), c_char_p, c_size_t],
            c_void_p,
        )
        self.aji_img_load = _bind_required(
            raw_lib,
            "aji_img_load",
            [c_void_p, POINTER(AjiImgModelParams)],
            c_void_p,
        )
        self.aji_img_model_state = _bind_required(
            raw_lib,
            "aji_img_model_state",
            [c_void_p],
            c_int,
        )
        self.aji_img_model_info_get = _bind_required(
            raw_lib,
            "aji_img_model_info_get",
            [c_void_p, POINTER(AjiImgModelInfo)],
            c_int,
        )
        self.aji_img_upscale = _bind_required(
            raw_lib,
            "aji_img_upscale",
            [
                c_void_p,
                POINTER(AjiImgBuffer),
                POINTER(AjiImgBuffer),
                AJI_PROGRESS_FN,
                c_void_p,
            ],
            c_int,
        )
        self.aji_img_release = _bind_required(
            raw_lib,
            "aji_img_release",
            [POINTER(c_void_p)],
            None,
        )
        self.aji_img_last_error = _bind_required(
            raw_lib,
            "aji_img_last_error",
            [c_void_p],
            c_char_p,
        )
        self.aji_img_destroy = _bind_required(
            raw_lib,
            "aji_img_destroy",
            [POINTER(c_void_p)],
            None,
        )

        # Optional symbols added in later libaji 0.24 / 0.28 / 0.29 releases
        self.aji_img_release_device = _bind_optional(
            raw_lib,
            "aji_img_release_device",
            [c_int, c_uint64],
            c_int,
        )
        self.aji_img_memory_get = _bind_optional(
            raw_lib,
            "aji_img_memory_get",
            [c_void_p, c_void_p, POINTER(AjiImgMemory)],
            c_int,
        )
        self.aji_img_native_probe = _bind_optional(
            raw_lib,
            "aji_img_native_probe",
            [c_void_p, POINTER(AjiImgModelParams), POINTER(AjiImgMemory)],
            c_int,
        )

    @property
    def has_release_device(self) -> bool:
        return self.aji_img_release_device is not None

    @property
    def has_memory_get(self) -> bool:
        return self.aji_img_memory_get is not None

    @property
    def has_native_probe(self) -> bool:
        return self.aji_img_native_probe is not None

    def close_dll_dirs(self) -> None:
        """Close any ``os.add_dll_directory`` handles owned by this library wrapper."""
        handles = self._dll_dir_handle
        self._dll_dir_handle = None
        if not handles:
            return
        items = handles if isinstance(handles, list) else [handles]
        for h in reversed(items):
            close_fn = getattr(h, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except OSError:
                    pass

    @classmethod
    def from_raw(cls, raw_lib: Any, path: Path | None = None) -> AjiLibrary:
        """Construct an ``AjiLibrary`` from an injected library object (for testing)."""
        return cls(raw_lib, path=path)

    @classmethod
    def load(cls, path: str | Path) -> AjiLibrary:
        """Load ``aji.dll`` / ``libaji.so`` safely with sibling runtime resolution."""
        lib_path = Path(path).resolve()
        if not lib_path.is_file():
            raise AjiLibraryNotFoundError(f"libaji binary not found at: {lib_path}")

        dll_dir_handles: list[Any] = []
        try:
            if sys.platform == "win32":
                if hasattr(os, "add_dll_directory"):
                    dll_dir_handles.append(os.add_dll_directory(str(lib_path.parent)))
                    # If no valid aji-runtime.json runtime pack sits beside aji.dll,
                    # register the single compatible runtime pack set from the aji store.
                    if not _has_valid_manifest_runtime(_read_aji_runtime_json(lib_path)):
                        for pack_dir in discover_runtime_pack_dirs(lib_path):
                            try:
                                dll_dir_handles.append(os.add_dll_directory(str(pack_dir)))
                            except OSError:
                                pass
                raw_lib = ctypes.CDLL(str(lib_path), winmode=_WIN_LOAD_FLAGS)
            else:
                raw_lib = ctypes.CDLL(str(lib_path))

            return cls(raw_lib, path=lib_path, dll_dir_handle=dll_dir_handles or None)
        except BaseException:
            for handle in reversed(dll_dir_handles):
                close_fn = getattr(handle, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except OSError:
                        pass
            raise
