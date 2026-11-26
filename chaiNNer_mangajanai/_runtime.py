"""Runtime orchestration, native kernel control, and image conversion for MangaJaNai (libaji)."""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import io
import logging
import os
import re
import sys
import threading
import time
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from ctypes import byref, c_char_p, c_void_p, create_string_buffer
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ._aji_bindings import (
    AJI_IMAGE_API_VERSION,
    AJI_LOG_FN,
    AJI_PROGRESS_FN,
    AjiBackend,
    AjiImgBuffer,
    AjiImgCreateParams,
    AjiImgDevice,
    AjiImgMemory,
    AjiImgModelInfo,
    AjiImgModelParams,
    AjiLibrary,
    AjiLoadFlags,
    AjiModelState,
    AjiStatus,
    discover_engine_cache_dir,
    discover_libaji_path,
    discover_trtexec_path,
)
from ._onnx_inspect import (
    OnnxInspectError,
    OnnxModelMetadata,
    OnnxWeights,
    Precision,
    inspect_onnx_file,
    inspect_onnx_stream,
    precision_hint,
)

try:
    from logger import logger as _chainner_logger
except ImportError:  # pragma: no cover - standalone test fallback
    _chainner_logger = logging.getLogger("chaiNNer_mangajanai")

try:
    from api import Progress
except ImportError:  # pragma: no cover - standalone fallback
    Progress = Any  # type: ignore[misc, assignment]


_ENV_LOCK = threading.RLock()
_UCRTBASE_PUTENV: Any = None
_UCRTBASE_CHECKED = False

# Consumer architectures supported by TensorRT-RTX (excludes datacenter SM 8.0, 8.7, 9.0, 10.0, 11.0)
_TRTRTX_AUTO_CC: frozenset[tuple[int, int]] = frozenset(
    {
        (7, 5),
        (8, 6),
        (8, 9),
        (12, 0),
        (12, 1),
        (13, 0),
    }
)
_TRT_MIN_CC = (7, 5)
_NATIVE_CUDA_MIN_CC = (8, 0)
_NATIVE_ARCH_CANDIDATES = frozenset({"HAT", "DAT", "FDAT", "ESRGAN", "SPAN", "Compact"})

_NATIVE_USED_RE = re.compile(r"native kernels:\s*(.+?)\s*\((.+)\)\s*$")
_NATIVE_NOT_USED_RE = re.compile(r"native kernels not used for [^:]+:\s*(.+)$")


def _default_max_cached_models() -> int:
    raw = os.environ.get("AJI_MAX_CACHED_MODELS", "4")
    try:
        return max(1, int(raw))
    except ValueError:
        return 4


@dataclass
class _FallbackSizeReq:
    minimum: int = 1
    multiple_of: int = 1


@dataclass
class _FallbackOnnxInfo:
    opset: int
    dtype: str
    scale_width: int | None = None
    scale_height: int | None = None
    fixed_input_width: int | None = None
    fixed_input_height: int | None = None
    input_channels: int | None = None
    output_channels: int | None = None
    size_req: _FallbackSizeReq = field(default_factory=_FallbackSizeReq)


def _make_host_onnx_info(
    *,
    opset: int,
    dtype: str,
    scale: int | None,
    in_channels: int | None,
    out_channels: int | None,
    fixed_width: int | None,
    fixed_height: int | None,
) -> Any:
    try:
        from nodes.impl.onnx.model import OnnxInfo  # type: ignore[import-not-found]

        return OnnxInfo(
            opset=opset,
            dtype=dtype,
            scale_width=scale,
            scale_height=scale,
            fixed_input_width=fixed_width,
            fixed_input_height=fixed_height,
            input_channels=in_channels,
            output_channels=out_channels,
        )
    except ImportError:
        return _FallbackOnnxInfo(
            opset=opset,
            dtype=dtype,
            scale_width=scale,
            scale_height=scale,
            fixed_input_width=fixed_width,
            fixed_input_height=fixed_height,
            input_channels=in_channels,
            output_channels=out_channels,
        )


class BackendChoice(str, Enum):
    AUTO = "auto"
    TENSORRT_RTX = "tensorrt_rtx"
    TENSORRT = "tensorrt"
    DIRECTML = "directml"
    VULKAN = "vulkan"

    def to_aji_backend(self) -> AjiBackend:
        mapping = {
            BackendChoice.TENSORRT_RTX: AjiBackend.TENSORRT_RTX,
            BackendChoice.TENSORRT: AjiBackend.TENSORRT,
            BackendChoice.DIRECTML: AjiBackend.DIRECTML,
            BackendChoice.VULKAN: AjiBackend.VULKAN,
        }
        if self not in mapping:
            raise ValueError(f"BackendChoice.{self.name} has no single AjiBackend")
        return mapping[self]


class KernelMode(str, Enum):
    AUTO = "auto"
    NATIVE_ONLY = "native_only"
    TRT_ENGINE_ONLY = "trt_engine_only"


class AjiError(RuntimeError):
    """Base error for MangaJaNai libaji failures."""


class AjiOutOfMemoryError(AjiError):
    """Raised when GPU or host memory is exhausted."""


class AjiCancelledError(AjiError):
    """Raised when an operation is cancelled."""


class AjiNativeKernelError(AjiError):
    """Raised when native custom kernels are required but unavailable for the model/GPU."""


@dataclass(frozen=True)
class DeviceInfo:
    id: int
    name: str
    vram_bytes: int
    sm_major: int
    sm_minor: int

    @property
    def compute_capability(self) -> tuple[int, int] | None:
        if self.sm_major <= 0:
            return None
        return (self.sm_major, self.sm_minor)


@dataclass(frozen=True)
class MemoryInfo:
    device_free: int
    device_total: int
    ctx_activations: int
    ctx_scratch: int
    model_weights: int
    model_activations: int
    model_buffers: int
    activations_shared: bool

    @classmethod
    def from_struct(cls, s: AjiImgMemory) -> MemoryInfo:
        return cls(
            device_free=int(s.device_free),
            device_total=int(s.device_total),
            ctx_activations=int(s.ctx_activations),
            ctx_scratch=int(s.ctx_scratch),
            model_weights=int(s.model_weights),
            model_activations=int(s.model_activations),
            model_buffers=int(s.model_buffers),
            activations_shared=bool(s.activations_shared),
        )


@dataclass(frozen=True)
class NativeProbeResult:
    supported: bool
    reason: str
    backend: BackendChoice
    device: DeviceInfo
    precision: Precision
    hint: str | None
    memory: MemoryInfo | None


@dataclass(frozen=True)
class ModelMetadata:
    onnx_path: str
    backend: BackendChoice
    aji_backend: AjiBackend
    device: DeviceInfo
    scale: int
    in_channels: int
    out_channels: int
    tile_w: int
    tile_h: int
    overlap: int
    even_tiles: bool
    kernel_mode: KernelMode
    using_native_kernels: bool
    native_description: str
    fallback_reason: str | None
    precision: Precision
    hint: str | None
    memory: MemoryInfo | None
    opset: int = 0
    fixed_width: int | None = None
    fixed_height: int | None = None


class MangaJaNaiModel:
    """Lightweight immutable ONNX model descriptor emitted by ``Load Model``."""

    sub_type: str = "MangaJaNai"

    def __init__(
        self,
        *,
        onnx_path: str,
        onnx_bytes: bytes,
        content_digest: str,
        inspected: OnnxModelMetadata,
    ) -> None:
        self.onnx_path = onnx_path
        self._onnx_bytes = onnx_bytes
        self.content_digest = content_digest
        self.inspected = inspected
        self.arch = inspected.arch
        self.scale = inspected.scale
        self.in_channels = inspected.in_channels if inspected.in_channels is not None else 3
        self.out_channels = (
            inspected.out_channels
            if inspected.out_channels is not None
            else self.in_channels
        )
        self.precision: Precision = inspected.precision
        self.opset = inspected.opset
        self.is_dynamic_spatial = inspected.is_dynamic_spatial
        self.fixed_width = inspected.fixed_width
        self.fixed_height = inspected.fixed_height
        self.total_params = inspected.total_params
        self.file_size_bytes = len(onnx_bytes)
        self.native_arch_candidate = (
            self.in_channels == 3
            and self.is_dynamic_spatial
            and self.arch in _NATIVE_ARCH_CANDIDATES
        )

    @property
    def bytes(self) -> bytes:
        """Return immutable ONNX bytes captured when the model was loaded."""
        return self._onnx_bytes

    @property
    def info(self) -> Any:
        """Return ``OnnxInfo``-compatible metadata for stock ``OnnxModel`` consumers."""
        return _make_host_onnx_info(
            opset=self.opset,
            dtype=self.precision,
            scale=self.scale,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            fixed_width=self.fixed_width,
            fixed_height=self.fixed_height,
        )


def load_model_descriptor(onnx_path: str | Path) -> MangaJaNaiModel:
    """Inspect an ONNX file on disk and construct a ``MangaJaNaiModel`` descriptor."""
    path = Path(onnx_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model file not found: {path}")

    try:
        onnx_bytes = path.read_bytes()
        content_digest = hashlib.sha256(onnx_bytes).hexdigest()
        inspected = inspect_onnx_stream(io.BytesIO(onnx_bytes), filename_hint=path.name)
    except OnnxInspectError as exc:
        raise AjiError(f"Invalid ONNX model '{path.name}': {exc}") from exc

    return MangaJaNaiModel(
        onnx_path=str(path),
        onnx_bytes=onnx_bytes,
        content_digest=content_digest,
        inspected=inspected,
    )


def _get_windows_putenv() -> Any | None:
    global _UCRTBASE_PUTENV, _UCRTBASE_CHECKED
    if _UCRTBASE_CHECKED:
        return _UCRTBASE_PUTENV
    _UCRTBASE_CHECKED = True
    if sys.platform != "win32":
        return None
    for dll_name in ("ucrtbase", "msvcrt"):
        try:
            crt = ctypes.CDLL(dll_name)
            fn = getattr(crt, "_putenv_s", None)
            if fn is not None:
                fn.argtypes = [c_char_p, c_char_p]
                fn.restype = ctypes.c_int
                _UCRTBASE_PUTENV = fn
                return fn
        except OSError:
            continue
    return None


def _set_process_env(name: str, value: str | None) -> None:
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value

    putenv = _get_windows_putenv()
    if putenv is not None:
        try:
            putenv(name.encode("ascii"), b"" if value is None else value.encode("ascii"))
        except Exception:
            pass


@contextmanager
def _aji_native_env(enabled: bool) -> Iterator[None]:
    """Synchronize ``AJI_NATIVE`` across Python ``os.environ`` and Windows CRT."""
    with _ENV_LOCK:
        previous = os.environ.get("AJI_NATIVE")
        _set_process_env("AJI_NATIVE", "1" if enabled else "0")
        try:
            yield
        finally:
            _set_process_env("AJI_NATIVE", previous)


def _align_tile_dim(value: int, *, multiple: int = 16) -> int:
    clamped = max(64, min(4096, int(value)))
    aligned = (clamped // multiple) * multiple
    return max(64, aligned)


def enumerate_devices(lib: AjiLibrary, backend: AjiBackend) -> list[DeviceInfo] | None:
    """Enumerate usable devices for ``backend``, or ``None`` if backend is unavailable."""
    count = lib.aji_img_enum_devices(int(backend), None, 0)
    if count < 0:
        return None
    if count == 0:
        return []
    buf = (AjiImgDevice * count)()
    got = lib.aji_img_enum_devices(int(backend), buf, count)
    if got < 0:
        return None
    devices: list[DeviceInfo] = []
    for i in range(min(got, count)):
        d = buf[i]
        name = d.name.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        devices.append(
            DeviceInfo(
                id=int(d.id),
                name=name,
                vram_bytes=int(d.vram_bytes),
                sm_major=int(d.sm_major),
                sm_minor=int(d.sm_minor),
            )
        )
    return devices


def _too_old_message(too_old: list[DeviceInfo]) -> str:
    names = ", ".join(
        f"{d.name} (SM {d.sm_major}.{d.sm_minor})" for d in too_old
    )
    return (
        "TensorRT requires an NVIDIA RTX 20 / GTX 16 series or newer GPU "
        f"(compute capability 7.5+); found {names}."
    )


def resolve_backend_and_device(
    lib: AjiLibrary,
    choice: BackendChoice,
    gpu_index: int = 0,
) -> tuple[BackendChoice, AjiBackend, DeviceInfo]:
    """Select the concrete libaji backend and device, preserving ``gpu_index`` identity."""
    if choice == BackendChoice.AUTO:
        if sys.platform == "win32":
            candidates = [
                BackendChoice.TENSORRT_RTX,
                BackendChoice.TENSORRT,
                BackendChoice.DIRECTML,
                BackendChoice.VULKAN,
            ]
        else:
            candidates = [
                BackendChoice.TENSORRT,
                BackendChoice.VULKAN,
            ]

        too_old: list[DeviceInfo] = []
        errors: list[str] = []

        for cand in candidates:
            aji_be = cand.to_aji_backend()
            devs = enumerate_devices(lib, aji_be)
            if devs is None:
                errors.append(f"{cand.value}: backend unavailable")
                continue
            if not devs:
                errors.append(f"{cand.value}: no devices")
                continue
            if gpu_index < 0 or gpu_index >= len(devs):
                errors.append(
                    f"{cand.value}: GPU index {gpu_index} out of range ({len(devs)} device(s))"
                )
                continue

            selected = devs[gpu_index]
            if aji_be in (AjiBackend.TENSORRT, AjiBackend.TENSORRT_RTX):
                cc = selected.compute_capability
                if cc is not None and cc < _TRT_MIN_CC:
                    too_old.append(selected)
                    errors.append(
                        f"{cand.value}: {selected.name} (SM {cc[0]}.{cc[1]}) below SM 7.5"
                    )
                    continue
                if cand == BackendChoice.TENSORRT_RTX and cc not in _TRTRTX_AUTO_CC:
                    errors.append(
                        f"{cand.value}: {selected.name} (SM {cc}) not enabled for TensorRT-RTX auto"
                    )
                    continue

            return cand, aji_be, selected

        if too_old and all(
            "below SM 7.5" in e or "unavailable" in e or "no devices" in e
            for e in errors
        ):
            raise AjiError(_too_old_message(too_old))
        raise AjiError(
            "No usable MangaJaNai inference backend found ("
            + "; ".join(errors)
            + ")."
        )

    aji_be = choice.to_aji_backend()
    devs = enumerate_devices(lib, aji_be)
    if devs is None:
        raise AjiError(
            f"MangaJaNai backend '{choice.value}' could not be loaded. "
            "Check that its runtime DLLs sit next to aji.dll."
        )
    if not devs:
        raise AjiError(f"No GPUs reported for MangaJaNai backend '{choice.value}'.")

    if gpu_index < 0 or gpu_index >= len(devs):
        raise AjiError(
            f"Requested GPU index {gpu_index} is out of range for backend "
            f"'{choice.value}' (found {len(devs)} device(s))."
        )

    selected = devs[gpu_index]
    if aji_be in (AjiBackend.TENSORRT, AjiBackend.TENSORRT_RTX):
        cc = selected.compute_capability
        if cc is not None and cc < _TRT_MIN_CC:
            raise AjiError(_too_old_message([selected]))

    return choice, aji_be, selected


class AjiContextHandle:
    """Owns an ``aji_img_ctx*``, keeps log callback alive, and synchronizes teardown."""

    def __init__(
        self,
        lib: AjiLibrary,
        backend_choice: BackendChoice,
        aji_backend: AjiBackend,
        device: DeviceInfo,
        cache_dir: str | None = None,
        trtexec: str | None = None,
    ) -> None:
        self.lib = lib
        self.backend_choice = backend_choice
        self.aji_backend = aji_backend
        self.device = device
        self.cache_dir = cache_dir
        self.trtexec = trtexec
        self.cache_key: tuple[str, int, int, str | None, str | None] = (
            str(lib.path or "<injected>"),
            int(aji_backend),
            device.id,
            cache_dir,
            trtexec,
        )

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._active_ops = 0
        self._closing = False
        self._teardown_started = False
        self._teardown_done = False
        self._capture_buf: list[str] | None = None
        self._models: weakref.WeakSet[MangaJaNaiSession] = weakref.WeakSet()
        self._ptr: c_void_p | None = None

        self._log_cb = AJI_LOG_FN(self._on_log)

        params = AjiImgCreateParams(
            api_version=AJI_IMAGE_API_VERSION,
            backend=int(aji_backend),
            device_id=device.id,
            cache_dir=cache_dir.encode("utf-8") if cache_dir else None,
            trtexec=trtexec.encode("utf-8") if trtexec else None,
            trtexec_env=None,
            log=self._log_cb,
            log_opaque=None,
        )
        err_buf = create_string_buffer(1024)
        ctx_ptr = lib.aji_img_create(byref(params), err_buf, len(err_buf))
        if not ctx_ptr:
            msg = err_buf.value.decode("utf-8", errors="replace").strip()
            raise AjiError(msg or f"aji_img_create failed for {backend_choice.value}")
        self._ptr = c_void_p(ctx_ptr)

    def _on_log(self, _opaque: Any, level: int, raw_msg: bytes | None) -> None:
        try:
            msg = raw_msg.decode("utf-8", errors="replace") if raw_msg else ""
            if self._capture_buf is not None:
                self._capture_buf.append(msg)
            if level <= 1:
                _chainner_logger.warning("[libaji] %s", msg)
            elif level == 2:
                _chainner_logger.info("[libaji] %s", msg)
            else:
                _chainner_logger.debug("[libaji] %s", msg)
        except Exception:
            pass

    @property
    def is_closed(self) -> bool:
        with self._cond:
            return self._closing or self._ptr is None

    @contextmanager
    def borrow_ctx(self) -> Iterator[c_void_p]:
        """Borrow the raw ``aji_img_ctx*`` while preventing concurrent destruction."""
        with self._cond:
            if self._closing or self._ptr is None:
                raise AjiError("libaji context has been destroyed")
            self._active_ops += 1
            ptr = self._ptr
        try:
            yield ptr
        finally:
            with self._cond:
                self._active_ops -= 1
                if self._active_ops == 0:
                    self._cond.notify_all()

    def last_error(self) -> str:
        with self._cond:
            if self._ptr is None:
                return "context destroyed"
            raw = self.lib.aji_img_last_error(self._ptr)
        if not raw:
            return "unknown libaji error"
        return raw.decode("utf-8", errors="replace")

    def register_model(self, model: MangaJaNaiSession) -> None:
        with self._cond:
            self._models.add(model)

    @contextmanager
    def capture_logs(self) -> Iterator[list[str]]:
        with self._cond:
            buf: list[str] = []
            prev = self._capture_buf
            self._capture_buf = buf
            try:
                yield buf
            finally:
                self._capture_buf = prev

    def get_memory(self, model_ptr: c_void_p | None = None) -> MemoryInfo | None:
        if not self.lib.has_memory_get or self.lib.aji_img_memory_get is None:
            return None
        try:
            with self.borrow_ctx() as ctx_ptr:
                mem = AjiImgMemory()
                rc = self.lib.aji_img_memory_get(
                    ctx_ptr,
                    model_ptr if model_ptr is not None else c_void_p(0),
                    byref(mem),
                )
        except AjiError:
            return None
        if rc != AjiStatus.OK:
            return None
        return MemoryInfo.from_struct(mem)

    def destroy(self) -> None:
        with self._cond:
            if self._teardown_done:
                return
            if self._teardown_started:
                while not self._teardown_done:
                    self._cond.wait()
                return
            self._teardown_started = True
            self._closing = True
            while self._active_ops > 0:
                self._cond.wait()
            models = list(self._models)
            self._models.clear()

        try:
            for model in models:
                model.close()

            with self._cond:
                if self._ptr is not None:
                    ptr = c_void_p(self._ptr.value)
                    self._ptr = None
                    self.lib.aji_img_destroy(byref(ptr))
        finally:
            with self._cond:
                self._teardown_done = True
                self._cond.notify_all()

    def __del__(self) -> None:
        try:
            self.destroy()
        except Exception:
            pass


class MangaJaNaiSession:
    """Loaded MangaJaNai (libaji) GPU execution session bound to an ``aji_img_model*``."""

    sub_type: str = "MangaJaNai"

    def __init__(
        self,
        ctx: AjiContextHandle,
        model_ptr: c_void_p,
        metadata: ModelMetadata,
        onnx_bytes: bytes = b"",
    ) -> None:
        self._ctx = ctx
        self._ptr: c_void_p | None = model_ptr
        self.metadata = metadata
        self._onnx_bytes = onnx_bytes
        self._cond = threading.Condition()
        self._active_ops = 0
        self._closing = False
        ctx.register_model(self)

    @property
    def bytes(self) -> bytes:
        """Return immutable ONNX bytes captured when this session was loaded."""
        return self._onnx_bytes

    @property
    def info(self) -> Any:
        """Return OnnxInfo-compatible metadata for stock OnnxModel consumers."""
        m = self.metadata
        return _make_host_onnx_info(
            opset=m.opset,
            dtype=m.precision,
            scale=m.scale,
            in_channels=m.in_channels,
            out_channels=m.out_channels,
            fixed_width=m.fixed_width,
            fixed_height=m.fixed_height,
        )

    @property
    def is_closed(self) -> bool:
        with self._cond:
            return self._closing or self._ptr is None or self._ctx.is_closed

    @contextmanager
    def _borrow_ptr(self) -> Iterator[c_void_p]:
        with self._cond:
            if self._closing or self._ptr is None:
                raise AjiError("MangaJaNai model handle has been released")
            self._active_ops += 1
            ptr = self._ptr
        try:
            yield ptr
        finally:
            with self._cond:
                self._active_ops -= 1
                if self._active_ops == 0:
                    self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closing = True
            while self._active_ops > 0:
                self._cond.wait()
            if self._ptr is not None:
                ptr = c_void_p(self._ptr.value)
                self._ptr = None
                self._ctx.lib.aji_img_release(byref(ptr))

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def upscale_array(
        self,
        img: np.ndarray,
        progress: Progress | None = None,
    ) -> np.ndarray:
        """Upscale a read-only chaiNNer ``float32`` image (HWC BGR or HW Gray) immutably."""
        if img.ndim == 2:
            h, w = img.shape
            channels = 1
            src = img
        elif img.ndim == 3 and img.shape[2] in (1, 3):
            h, w, channels = img.shape
            src = img[:, :, 0] if channels == 1 else img[:, :, ::-1]
        else:
            raise ValueError(
                f"Expected 2D grayscale or 3D 1/3-channel image, got shape {img.shape}"
            )

        if h <= 0 or w <= 0:
            raise ValueError(f"Image dimensions must be positive, got {w}x{h}")

        src_u8 = np.ascontiguousarray(
            np.rint(np.clip(src, 0.0, 1.0) * 255.0).astype(np.uint8)
        )

        scale = self.metadata.scale
        out_h = h * scale
        out_w = w * scale
        out_shape = (out_h, out_w) if channels == 1 else (out_h, out_w, 3)
        out_u8 = np.empty(out_shape, dtype=np.uint8)

        in_buf = AjiImgBuffer(
            width=w,
            height=h,
            channels=channels,
            stride=w * channels,
            data=src_u8.ctypes.data,
        )
        out_buf = AjiImgBuffer(
            width=out_w,
            height=out_h,
            channels=channels,
            stride=out_w * channels,
            data=out_u8.ctypes.data,
        )

        cb_exc: list[BaseException | None] = [None]

        def _on_progress(_opaque: Any, tiles_done: int, tiles_total: int) -> int:
            if progress is None:
                return 0
            try:
                if progress.aborted:
                    return 1
                if progress.paused:
                    progress.suspend()
                if tiles_total > 0:
                    progress.set_progress(
                        max(0.0, min(1.0, float(tiles_done) / float(tiles_total)))
                    )
                return 0
            except BaseException as exc:
                cb_exc[0] = exc
                return 1

        progress_cb = AJI_PROGRESS_FN(_on_progress)

        with self._borrow_ptr() as model_ptr:
            rc = self._ctx.lib.aji_img_upscale(
                model_ptr,
                byref(in_buf),
                byref(out_buf),
                progress_cb,
                None,
            )
            err_msg = self._ctx.last_error() if rc != AjiStatus.OK else ""

        if cb_exc[0] is not None:
            raise cb_exc[0]

        if rc == AjiStatus.CANCELLED:
            if progress is not None:
                progress.check_aborted()
            raise AjiCancelledError("MangaJaNai upscale cancelled")

        if rc == AjiStatus.ERR_NO_MEM:
            raise AjiOutOfMemoryError(
                "Out of GPU/host memory during MangaJaNai inference "
                f"({err_msg}). Try selecting a smaller tile size."
            )

        if rc != AjiStatus.OK:
            raise AjiError(f"MangaJaNai upscale failed (status={rc}): {err_msg}")

        out_rgb_or_gray = out_u8[:, :, ::-1] if channels == 3 else out_u8
        return np.ascontiguousarray(out_rgb_or_gray.astype(np.float32) / 255.0)


def _parse_native_logs(logs: list[str]) -> tuple[bool | None, str, str | None]:
    """Extract ``(used_native, description, fallback_reason)`` from libaji logs."""
    used: bool | None = None
    desc = ""
    reason: str | None = None
    for line in logs:
        m_used = _NATIVE_USED_RE.search(line)
        if m_used:
            used = True
            desc = m_used.group(2).strip()
        m_not = _NATIVE_NOT_USED_RE.search(line)
        if m_not:
            used = False
            reason = m_not.group(1).strip()
    return used, desc, reason


class RuntimeManager:
    """Thread-safe manager caching ``libaji`` libraries, contexts, and GPU sessions."""

    def __init__(
        self,
        library_loader: Any | None = None,
        *,
        max_cached_models: int | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._library_loader = library_loader
        self._max_cached_models = (
            max(1, max_cached_models)
            if max_cached_models is not None
            else _default_max_cached_models()
        )
        self._libraries: dict[Path, AjiLibrary] = {}
        self._discovered_defaults: dict[
            tuple[str, int], tuple[str | None, str | None]
        ] = {}
        self._contexts: dict[
            tuple[str, int, int, str | None, str | None], AjiContextHandle
        ] = {}
        self._models: OrderedDict[tuple[Any, ...], MangaJaNaiSession] = OrderedDict()
        self._weak_models: weakref.WeakValueDictionary[
            tuple[Any, ...], MangaJaNaiSession
        ] = weakref.WeakValueDictionary()
        self._key_locks: dict[tuple[Any, ...], tuple[threading.Lock, int]] = {}

    def get_library(self, configured_dir: str | Path | None = None) -> AjiLibrary:
        if self._library_loader is not None:
            return self._library_loader(configured_dir)
        path = discover_libaji_path(configured_dir)
        with self._lock:
            lib = self._libraries.get(path)
            if lib is None:
                lib = AjiLibrary.load(path)
                self._libraries[path] = lib
            return lib

    def get_or_create_context(
        self,
        *,
        backend_choice: BackendChoice,
        gpu_index: int = 0,
        libaji_dir: str | Path | None = None,
        cache_dir: str | None = None,
        trtexec: str | None = None,
    ) -> AjiContextHandle:
        lib = self.get_library(libaji_dir)
        resolved_choice, aji_backend, device = resolve_backend_and_device(
            lib, backend_choice, gpu_index
        )
        lib_key = str(lib.path or "<injected>")
        eff_cache_dir = cache_dir
        eff_trtexec = trtexec
        if self._library_loader is None and (eff_cache_dir is None or eff_trtexec is None):
            disc_key = (lib_key, int(aji_backend))
            with self._lock:
                cached_defaults = self._discovered_defaults.get(disc_key)
            if cached_defaults is None:
                disc_cache = discover_engine_cache_dir(lib.path)
                disc_trtexec = (
                    discover_trtexec_path(lib.path)
                    if aji_backend == AjiBackend.TENSORRT
                    else None
                )
                cached_defaults = (
                    str(disc_cache) if disc_cache is not None else None,
                    str(disc_trtexec) if disc_trtexec is not None else None,
                )
                with self._lock:
                    cached_defaults = self._discovered_defaults.setdefault(
                        disc_key, cached_defaults
                    )
            if eff_cache_dir is None:
                eff_cache_dir = cached_defaults[0]
            if eff_trtexec is None:
                eff_trtexec = cached_defaults[1]

        key = (lib_key, int(aji_backend), device.id, eff_cache_dir, eff_trtexec)

        with self._lock:
            ctx = self._contexts.get(key)
            if ctx is None or ctx.is_closed:
                ctx = AjiContextHandle(
                    lib=lib,
                    backend_choice=resolved_choice,
                    aji_backend=aji_backend,
                    device=device,
                    cache_dir=eff_cache_dir,
                    trtexec=eff_trtexec,
                )
                self._contexts[key] = ctx
            return ctx

    def _lookup_cached_model_locked(
        self, cache_key: tuple[Any, ...]
    ) -> MangaJaNaiSession | None:
        m = self._models.get(cache_key)
        if m is not None:
            if not m.is_closed:
                self._models.move_to_end(cache_key)
                return m
            self._models.pop(cache_key, None)

        weak_m = self._weak_models.get(cache_key)
        if weak_m is not None and not weak_m.is_closed:
            self._store_model_locked(cache_key, weak_m)
            return weak_m
        return None

    def _store_model_locked(
        self, cache_key: tuple[Any, ...], model: MangaJaNaiSession
    ) -> None:
        self._models[cache_key] = model
        self._models.move_to_end(cache_key)
        self._weak_models[cache_key] = model
        while len(self._models) > self._max_cached_models:
            self._models.popitem(last=False)

    @contextmanager
    def _single_flight(
        self, cache_key: tuple[Any, ...], progress: Progress | None = None
    ) -> Iterator[None]:
        with self._lock:
            lock, waiters = self._key_locks.get(cache_key, (threading.Lock(), 0))
            self._key_locks[cache_key] = (lock, waiters + 1)
        acquired = False
        try:
            if progress is None:
                lock.acquire()
                acquired = True
            else:
                while True:
                    progress.check_aborted()
                    if lock.acquire(timeout=0.05):
                        acquired = True
                        break
                    progress.suspend()
            yield
        finally:
            if acquired:
                lock.release()
            with self._lock:
                cur_lock, cur_waiters = self._key_locks[cache_key]
                if cur_waiters <= 1:
                    self._key_locks.pop(cache_key, None)
                else:
                    self._key_locks[cache_key] = (cur_lock, cur_waiters - 1)

    def trim_chain_cache(self) -> None:
        """Drop strong cache references at chain end while keeping live outputs reusable."""
        with self._lock:
            self._models.clear()

    def clear_models(self) -> None:
        with self._lock:
            models = list(self._models.values())
            for wm in list(self._weak_models.values()):
                if wm not in models:
                    models.append(wm)
            self._models.clear()
            self._weak_models.clear()
        for m in models:
            m.close()

    def shutdown_all(self) -> None:
        self.clear_models()
        with self._lock:
            contexts = list(self._contexts.values())
            self._contexts.clear()
            self._discovered_defaults.clear()
        for ctx in contexts:
            ctx.destroy()

    def probe_native_kernel(
        self,
        onnx_path: str | Path,
        *,
        backend_choice: BackendChoice = BackendChoice.AUTO,
        gpu_index: int = 0,
        tile_w: int = 512,
        tile_h: int = 512,
        overlap: int = 128,
        libaji_dir: str | Path | None = None,
        cache_dir: str | None = None,
        trtexec: str | None = None,
    ) -> NativeProbeResult:
        path = Path(onnx_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {path}")

        onnx_meta = inspect_onnx_file(path)
        ctx = self.get_or_create_context(
            backend_choice=backend_choice,
            gpu_index=gpu_index,
            libaji_dir=libaji_dir,
            cache_dir=cache_dir,
            trtexec=trtexec,
        )
        hint = precision_hint(
            ctx.backend_choice.value,
            ctx.device.compute_capability,
            ctx.device.name,
            onnx_meta.precision,
        )

        if ctx.aji_backend == AjiBackend.DIRECTML:
            return NativeProbeResult(
                supported=False,
                reason="DirectML does not have MangaJaNai native custom kernels; use TensorRT or TensorRT-RTX on SM 8.0+.",
                backend=ctx.backend_choice,
                device=ctx.device,
                precision=onnx_meta.precision,
                hint=hint,
                memory=None,
            )

        if ctx.aji_backend in (AjiBackend.TENSORRT, AjiBackend.TENSORRT_RTX):
            cc = ctx.device.compute_capability
            if cc is not None and cc < _NATIVE_CUDA_MIN_CC:
                return NativeProbeResult(
                    supported=False,
                    reason=(
                        f"{ctx.device.name} (SM {cc[0]}.{cc[1]}) is below SM 8.0; "
                        "native custom CUDA kernels require Ampere (RTX 30 series) or newer."
                    ),
                    backend=ctx.backend_choice,
                    device=ctx.device,
                    precision=onnx_meta.precision,
                    hint=hint,
                    memory=None,
                )

        if not ctx.lib.has_native_probe or ctx.lib.aji_img_native_probe is None:
            return NativeProbeResult(
                supported=False,
                reason=(
                    "Loaded libaji binary does not export aji_img_native_probe "
                    "(requires libaji 0.29.0+)."
                ),
                backend=ctx.backend_choice,
                device=ctx.device,
                precision=onnx_meta.precision,
                hint=hint,
                memory=None,
            )

        eff_w = _align_tile_dim(tile_w)
        eff_h = _align_tile_dim(tile_h)
        mp = AjiImgModelParams(
            onnx_path=str(path).encode("utf-8"),
            tile_w=eff_w,
            tile_h=eff_h,
            overlap=max(0, int(overlap)),
            flags=int(AjiLoadFlags.NONE),
        )
        mem = AjiImgMemory()
        with ctx.borrow_ctx() as ctx_ptr:
            with _aji_native_env(True):
                rc = ctx.lib.aji_img_native_probe(ctx_ptr, byref(mp), byref(mem))

        if rc == AjiStatus.OK:
            return NativeProbeResult(
                supported=True,
                reason=f"Model lowers to MangaJaNai native custom kernels at {eff_w}x{eff_h}.",
                backend=ctx.backend_choice,
                device=ctx.device,
                precision=onnx_meta.precision,
                hint=hint,
                memory=MemoryInfo.from_struct(mem),
            )

        return NativeProbeResult(
            supported=False,
            reason=ctx.last_error(),
            backend=ctx.backend_choice,
            device=ctx.device,
            precision=onnx_meta.precision,
            hint=hint,
            memory=None,
        )

    def load_model(
        self,
        model_or_path: MangaJaNaiModel | str | Path,
        *,
        backend_choice: BackendChoice = BackendChoice.AUTO,
        gpu_index: int = 0,
        kernel_mode: KernelMode = KernelMode.AUTO,
        tile_w: int = 512,
        tile_h: int = 512,
        overlap: int = 128,
        even_tiles: bool = False,
        libaji_dir: str | Path | None = None,
        cache_dir: str | None = None,
        trtexec: str | None = None,
        progress: Progress | None = None,
    ) -> MangaJaNaiSession:
        if isinstance(model_or_path, MangaJaNaiModel):
            path = Path(model_or_path.onnx_path)
            if not path.is_file():
                raise FileNotFoundError(f"ONNX model file not found: {path}")
            onnx_bytes = model_or_path.bytes
            content_digest = model_or_path.content_digest
            onnx_meta = model_or_path.inspected
        else:
            path = Path(model_or_path).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"ONNX model file not found: {path}")
            try:
                onnx_bytes = path.read_bytes()
                content_digest = hashlib.sha256(onnx_bytes).hexdigest()
                onnx_meta = inspect_onnx_stream(
                    io.BytesIO(onnx_bytes), filename_hint=path.name
                )
            except OnnxInspectError as exc:
                raise AjiError(f"Invalid ONNX model '{path.name}': {exc}") from exc

        ctx = self.get_or_create_context(
            backend_choice=backend_choice,
            gpu_index=gpu_index,
            libaji_dir=libaji_dir,
            cache_dir=cache_dir,
            trtexec=trtexec,
        )

        hint = precision_hint(
            ctx.backend_choice.value,
            ctx.device.compute_capability,
            ctx.device.name,
            onnx_meta.precision,
        )
        if hint:
            _chainner_logger.warning("%s", hint)

        def _resolve_axis(fixed_dim: int | None, requested_dim: int) -> int:
            if fixed_dim is not None:
                return fixed_dim
            if kernel_mode in (KernelMode.AUTO, KernelMode.NATIVE_ONLY) or even_tiles:
                aligned = _align_tile_dim(requested_dim)
                if aligned != requested_dim:
                    _chainner_logger.info(
                        "Aligned tile dimension from %d to %d (multiple of 16 required for native/even-tile kernels).",
                        requested_dim,
                        aligned,
                    )
                return aligned
            return max(64, int(requested_dim))

        req_w = _resolve_axis(onnx_meta.fixed_width, tile_w)
        req_h = _resolve_axis(onnx_meta.fixed_height, tile_h)

        req_overlap = max(0, int(overlap))

        if kernel_mode == KernelMode.NATIVE_ONLY:
            if ctx.aji_backend == AjiBackend.DIRECTML:
                raise AjiNativeKernelError(
                    "Kernel Mode is 'Native Kernels Only', which is not supported on DirectML. "
                    "Select TensorRT, TensorRT-RTX, or Auto backend."
                )
            if ctx.aji_backend in (AjiBackend.TENSORRT, AjiBackend.TENSORRT_RTX):
                cc = ctx.device.compute_capability
                if cc is not None and cc < _NATIVE_CUDA_MIN_CC:
                    raise AjiNativeKernelError(
                        f"Kernel Mode is 'Native Kernels Only', but {ctx.device.name} "
                        f"(SM {cc[0]}.{cc[1]}) is older than SM 8.0."
                    )
                if not onnx_meta.is_dynamic_spatial:
                    raise AjiNativeKernelError(
                        f"Kernel Mode is 'Native Kernels Only', but '{path.name}' has a fixed "
                        f"spatial shape ({req_w}x{req_h}); native kernels require dynamic spatial shapes."
                    )
                if ctx.lib.has_native_probe and ctx.lib.aji_img_native_probe is not None:
                    probe = self.probe_native_kernel(
                        path,
                        backend_choice=ctx.backend_choice,
                        gpu_index=gpu_index,
                        tile_w=req_w,
                        tile_h=req_h,
                        overlap=req_overlap,
                        libaji_dir=libaji_dir,
                        cache_dir=cache_dir,
                        trtexec=trtexec,
                    )
                    if not probe.supported:
                        raise AjiNativeKernelError(
                            f"Native custom kernels cannot run '{path.name}': {probe.reason}"
                        )

        cache_key = (
            ctx.cache_key,
            str(path),
            content_digest,
            req_w,
            req_h,
            req_overlap,
            even_tiles,
            kernel_mode.value,
        )

        with self._lock:
            cached = self._lookup_cached_model_locked(cache_key)
            if cached is not None:
                if progress is not None:
                    progress.check_aborted()
                return cached

        with self._single_flight(cache_key, progress=progress):
            with self._lock:
                cached = self._lookup_cached_model_locked(cache_key)
                if cached is not None:
                    if progress is not None:
                        progress.check_aborted()
                    return cached

            if hashlib.sha256(path.read_bytes()).hexdigest() != content_digest:
                raise AjiError(
                    f"ONNX model '{path.name}' changed on disk since it was loaded; reload the model."
                )

            flags = AjiLoadFlags.NONE
            if even_tiles:
                flags |= AjiLoadFlags.EVEN_TILES
            use_async = (
                progress is not None
                and ctx.aji_backend in (AjiBackend.TENSORRT, AjiBackend.TENSORRT_RTX)
                and kernel_mode != KernelMode.NATIVE_ONLY
            )
            if use_async:
                flags |= AjiLoadFlags.ASYNC_BUILD

            mp = AjiImgModelParams(
                onnx_path=str(path).encode("utf-8"),
                tile_w=req_w,
                tile_h=req_h,
                overlap=req_overlap,
                flags=int(flags),
            )

            native_enabled = kernel_mode != KernelMode.TRT_ENGINE_ONLY

            with ctx.borrow_ctx() as ctx_ptr:
                with ctx.capture_logs() as logs:
                    with _aji_native_env(native_enabled):
                        raw_m = ctx.lib.aji_img_load(ctx_ptr, byref(mp))

                if not raw_m:
                    raise AjiError(f"Failed to load '{path.name}': {ctx.last_error()}")

                m_ptr = c_void_p(raw_m)

                try:
                    if hashlib.sha256(path.read_bytes()).hexdigest() != content_digest:
                        raise AjiError(
                            f"ONNX model '{path.name}' changed on disk while loading; please retry."
                        )

                    if use_async:
                        while True:
                            state = ctx.lib.aji_img_model_state(m_ptr)
                            if state == AjiModelState.READY:
                                break
                            if state == AjiModelState.FAILED:
                                raise AjiError(
                                    f"Engine build failed for '{path.name}': {ctx.last_error()}"
                                )
                            if progress is not None:
                                progress.suspend()
                            time.sleep(0.1)

                    if progress is not None:
                        progress.check_aborted()

                    info = AjiImgModelInfo()
                    if ctx.lib.aji_img_model_info_get(m_ptr, byref(info)) != AjiStatus.OK:
                        raise AjiError(
                            f"Failed to read model info for '{path.name}': {ctx.last_error()}"
                        )

                    mem = ctx.get_memory(m_ptr)
                    log_used, native_desc, fallback_reason = _parse_native_logs(logs)

                    if ctx.aji_backend == AjiBackend.VULKAN:
                        using_native = True
                        if not native_desc:
                            native_desc = "Vulkan native kernels"
                    elif log_used is not None:
                        using_native = log_used
                    elif (
                        ctx.aji_backend in (AjiBackend.TENSORRT, AjiBackend.TENSORRT_RTX)
                        and mem is not None
                        and not mem.activations_shared
                    ):
                        using_native = True
                    else:
                        using_native = False

                    if kernel_mode == KernelMode.NATIVE_ONLY and not using_native:
                        detail = fallback_reason or ctx.last_error()
                        raise AjiNativeKernelError(
                            f"Native custom kernels were not activated for '{path.name}': {detail}"
                        )

                    metadata = ModelMetadata(
                        onnx_path=str(path),
                        backend=ctx.backend_choice,
                        aji_backend=ctx.aji_backend,
                        device=ctx.device,
                        scale=int(info.scale),
                        in_channels=int(info.in_channels),
                        out_channels=int(info.out_channels),
                        tile_w=int(info.tile_w),
                        tile_h=int(info.tile_h),
                        overlap=int(info.overlap),
                        even_tiles=even_tiles,
                        kernel_mode=kernel_mode,
                        using_native_kernels=using_native,
                        native_description=native_desc,
                        fallback_reason=fallback_reason,
                        precision=onnx_meta.precision,
                        hint=hint,
                        memory=mem,
                        opset=onnx_meta.opset,
                        fixed_width=onnx_meta.fixed_width,
                        fixed_height=onnx_meta.fixed_height,
                    )

                    session = MangaJaNaiSession(
                        ctx=ctx,
                        model_ptr=m_ptr,
                        metadata=metadata,
                        onnx_bytes=onnx_bytes,
                    )
                except BaseException:
                    rel_ptr = c_void_p(m_ptr.value)
                    ctx.lib.aji_img_release(byref(rel_ptr))
                    raise

            with self._lock:
                self._store_model_locked(cache_key, session)
            return session


runtime_manager = RuntimeManager()
atexit.register(runtime_manager.shutdown_all)
