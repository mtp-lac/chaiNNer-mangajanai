"""In-memory fake libaji implementation exercising real ctypes structs and callbacks."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from ctypes import c_char_p, c_void_p
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chaiNNer_mangajanai._aji_bindings import (
    AJI_IMAGE_API_VERSION,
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
)


def _handle(val: Any) -> int:
    if isinstance(val, c_void_p):
        return int(val.value or 0)
    return int(val or 0)


def _deref(arg: Any, cls: type[Any]) -> Any:
    if arg is None:
        return None
    if hasattr(arg, "_obj"):
        return arg._obj
    return ctypes.cast(arg, ctypes.POINTER(cls)).contents


@dataclass
class FakeDevice:
    id: int
    name: str
    vram_bytes: int
    sm_major: int
    sm_minor: int


@dataclass
class FakeContext:
    ctx_id: int
    backend: AjiBackend
    device: FakeDevice
    cache_dir: str
    log_fn: Any
    log_opaque: Any
    last_error: str = ""
    models: set[int] = field(default_factory=set)


@dataclass
class FakeModel:
    model_id: int
    ctx_id: int
    onnx_path: str
    scale: int
    in_channels: int
    out_channels: int
    tile_w: int
    tile_h: int
    overlap: int
    even_tiles: bool
    native: bool
    state: int
    poll_count: int = 0
    weights_bytes: int = 128 * 1024 * 1024
    act_bytes: int = 256 * 1024 * 1024
    buf_bytes: int = 16 * 1024 * 1024


class _CFuncStub:
    """Callable wrapper supporting ctypes-style ``.argtypes`` and ``.restype`` attributes."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.argtypes: list[Any] = []
        self.restype: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*args, **kwargs)


class FakeAjiRaw:
    """Fake C library compatible with ``AjiLibrary.from_raw``."""

    def __init__(
        self,
        *,
        devices_by_backend: dict[int, list[FakeDevice]] | None = None,
        native_supported_models: set[str] | None = None,
        scale: int = 4,
        in_channels: int = 3,
        out_channels: int = 3,
        include_optional_symbols: bool = True,
        simulate_async_polls: int = 0,
        simulate_async_fail: bool = False,
        simulate_native_build: bool = False,
        simulate_oom_on_upscale: bool = False,
        tile_count_for_progress: int = 4,
        load_delay_s: float = 0.0,
        fail_first_load: bool = False,
        on_upscale_enter: threading.Event | None = None,
        upscale_gate: threading.Event | None = None,
        on_poll_enter: threading.Event | None = None,
        poll_gate: threading.Event | None = None,
    ) -> None:
        self.devices_by_backend = devices_by_backend or {
            int(AjiBackend.TENSORRT_RTX): [
                FakeDevice(0x80000001, "NVIDIA GeForce RTX 4090", 24 << 30, 8, 9)
            ],
            int(AjiBackend.TENSORRT): [
                FakeDevice(0x80000001, "NVIDIA GeForce RTX 4090", 24 << 30, 8, 9)
            ],
            int(AjiBackend.DIRECTML): [
                FakeDevice(0x80000001, "NVIDIA GeForce RTX 4090", 24 << 30, 0, 0)
            ],
            int(AjiBackend.VULKAN): [
                FakeDevice(0x80000001, "NVIDIA GeForce RTX 4090", 24 << 30, 8, 9)
            ],
        }
        self.native_supported_models = native_supported_models
        self.scale = scale
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.simulate_async_polls = simulate_async_polls
        self.simulate_async_fail = simulate_async_fail
        self.simulate_native_build = simulate_native_build
        self.simulate_oom_on_upscale = simulate_oom_on_upscale
        self.tile_count_for_progress = tile_count_for_progress
        self.load_delay_s = load_delay_s
        self.fail_first_load = fail_first_load
        self.on_upscale_enter = on_upscale_enter
        self.upscale_gate = upscale_gate
        self.on_poll_enter = on_poll_enter
        self.poll_gate = poll_gate

        self._next_id = 1
        self.contexts: dict[int, FakeContext] = {}
        self.models: dict[int, FakeModel] = {}
        self.destroyed_before_models_released = False
        self.load_calls: list[dict[str, Any]] = []
        self.upscale_calls: int = 0

        for name in (
            "aji_img_enum_devices",
            "aji_img_create",
            "aji_img_load",
            "aji_img_model_state",
            "aji_img_model_info_get",
            "aji_img_upscale",
            "aji_img_release",
            "aji_img_last_error",
            "aji_img_destroy",
        ):
            setattr(self, name, _CFuncStub(getattr(self, f"_{name}")))

        if include_optional_symbols:
            self.aji_img_release_device = _CFuncStub(self._release_device)
            self.aji_img_memory_get = _CFuncStub(self._memory_get)
            self.aji_img_native_probe = _CFuncStub(self._native_probe)

    def _emit_log(self, ctx: FakeContext, level: int, msg: str) -> None:
        if ctx.log_fn:
            ctx.log_fn(ctx.log_opaque, level, msg.encode("utf-8"))

    def _can_run_native(self, ctx: FakeContext, onnx_path: str, tile_w: int, tile_h: int) -> tuple[bool, str]:
        if ctx.backend == AjiBackend.DIRECTML:
            return False, ""
        if ctx.backend in (AjiBackend.TENSORRT, AjiBackend.TENSORRT_RTX):
            if (ctx.device.sm_major, ctx.device.sm_minor) < (8, 0):
                return False, f"SM {ctx.device.sm_major}.{ctx.device.sm_minor} < 8.0"
        if tile_w % 16 != 0 or tile_h % 16 != 0:
            return False, "tile size not multiple of 16"
        stem = os.path.splitext(os.path.basename(onnx_path))[0]
        if self.native_supported_models is not None and stem not in self.native_supported_models:
            return False, f"{stem} is not a supported native architecture"
        return True, "HAT-L 4x native CUDA"

    def _aji_img_enum_devices(self, backend: int, out_ptr: Any, max_count: int) -> int:
        devs = self.devices_by_backend.get(backend)
        if devs is None:
            return -1
        if out_ptr is not None and max_count > 0:
            for idx, dev in enumerate(devs[:max_count]):
                out_ptr[idx] = AjiImgDevice(
                    id=dev.id,
                    name=dev.name.encode("utf-8")[:127],
                    vram_bytes=dev.vram_bytes,
                    sm_major=dev.sm_major,
                    sm_minor=dev.sm_minor,
                )
        return len(devs)

    def _aji_img_create(self, params_ptr: Any, err_buf: Any, err_size: int) -> int | None:
        params = _deref(params_ptr, AjiImgCreateParams)
        if params.api_version != AJI_IMAGE_API_VERSION:
            if err_buf is not None and err_size > 0:
                err_buf.value = b"API version mismatch"
            return None
        devs = self.devices_by_backend.get(params.backend)
        if not devs:
            if err_buf is not None and err_size > 0:
                err_buf.value = b"Backend unavailable"
            return None
        chosen = devs[0]
        if params.device_id != 0:
            matches = [d for d in devs if d.id == params.device_id]
            if not matches:
                if err_buf is not None and err_size > 0:
                    err_buf.value = b"Device not found"
                return None
            chosen = matches[0]
        cid = self._next_id
        self._next_id += 1
        self.contexts[cid] = FakeContext(
            ctx_id=cid,
            backend=AjiBackend(params.backend),
            device=chosen,
            cache_dir=params.cache_dir.decode("utf-8") if params.cache_dir else "",
            log_fn=params.log,
            log_opaque=params.log_opaque,
        )
        return cid

    def _aji_img_load(self, ctx_ptr: Any, params_ptr: Any) -> int | None:
        cid = _handle(ctx_ptr)
        ctx = self.contexts[cid]
        p = _deref(params_ptr, AjiImgModelParams)
        if self.load_delay_s > 0:
            time.sleep(self.load_delay_s)
        if self.fail_first_load:
            self.fail_first_load = False
            self.load_calls.append({"onnx_path": p.onnx_path.decode("utf-8"), "failed": True})
            ctx.last_error = "transient load failure"
            return None
        onnx_path = p.onnx_path.decode("utf-8")
        tile_w = p.tile_w if p.tile_w > 0 else 512
        tile_h = p.tile_h if p.tile_h > 0 else 512
        overlap = p.overlap if p.overlap > 0 else 128
        even = bool(p.flags & int(AjiLoadFlags.EVEN_TILES))
        async_build = bool(p.flags & int(AjiLoadFlags.ASYNC_BUILD))

        env_native = os.environ.get("AJI_NATIVE", "1").lower() not in ("0", "off", "no", "false")
        stem = os.path.splitext(os.path.basename(onnx_path))[0]

        can_native, reason = self._can_run_native(ctx, onnx_path, tile_w, tile_h)
        use_native = env_native and can_native

        self.load_calls.append(
            {
                "onnx_path": onnx_path,
                "tile_w": tile_w,
                "tile_h": tile_h,
                "overlap": overlap,
                "even": even,
                "async_build": async_build,
                "env_native": env_native,
                "use_native": use_native,
            }
        )

        if ctx.backend == AjiBackend.VULKAN and not can_native:
            ctx.last_error = f"{stem}: Vulkan native lowering failed: {reason}"
            return None

        if use_native:
            if async_build and self.simulate_native_build:
                state = int(AjiModelState.BUILDING)
            else:
                self._emit_log(ctx, 2, f"native kernels: {stem} ({reason})")
                state = int(AjiModelState.READY)
        else:
            if env_native and ctx.backend in (AjiBackend.TENSORRT, AjiBackend.TENSORRT_RTX):
                self._emit_log(ctx, 2, f"native kernels not used for {stem}: {reason}; using TensorRT")
            state = (
                int(AjiModelState.BUILDING)
                if async_build and (self.simulate_async_polls > 0 or self.simulate_async_fail)
                else int(AjiModelState.READY)
            )

        mid = self._next_id
        self._next_id += 1
        model = FakeModel(
            model_id=mid,
            ctx_id=cid,
            onnx_path=onnx_path,
            scale=self.scale,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            tile_w=tile_w,
            tile_h=tile_h,
            overlap=overlap,
            even_tiles=even,
            native=use_native,
            state=state,
        )
        self.models[mid] = model
        ctx.models.add(mid)
        return mid

    def _aji_img_model_state(self, model_ptr: Any) -> int:
        m = self.models[_handle(model_ptr)]
        if m.state == int(AjiModelState.BUILDING):
            if self.on_poll_enter is not None:
                self.on_poll_enter.set()
            if self.poll_gate is not None:
                self.poll_gate.wait(timeout=5.0)
            m.poll_count += 1
            if m.poll_count >= max(1, self.simulate_async_polls):
                if self.simulate_async_fail:
                    m.state = int(AjiModelState.FAILED)
                    self.contexts[m.ctx_id].last_error = (
                        "simulated native kernel compilation failure"
                        if m.native else "simulated trtexec build failure"
                    )
                else:
                    m.state = int(AjiModelState.READY)
                    if m.native:
                        stem = os.path.splitext(os.path.basename(m.onnx_path))[0]
                        self._emit_log(
                            self.contexts[m.ctx_id], 2,
                            f"native kernels: {stem} (compiled native CUDA)",
                        )
        return m.state

    def _aji_img_model_info_get(self, model_ptr: Any, info_ptr: Any) -> int:
        m = self.models[_handle(model_ptr)]
        if m.state != int(AjiModelState.READY):
            return int(AjiStatus.NOT_READY)
        info = _deref(info_ptr, AjiImgModelInfo)
        info.scale = m.scale
        info.in_channels = m.in_channels
        info.out_channels = m.out_channels
        info.tile_w = m.tile_w
        info.tile_h = m.tile_h
        info.overlap = m.overlap
        return int(AjiStatus.OK)

    def _aji_img_upscale(
        self,
        model_ptr: Any,
        in_ptr: Any,
        out_ptr: Any,
        progress_fn: Any,
        opaque: Any,
    ) -> int:
        self.upscale_calls += 1
        if self.on_upscale_enter is not None:
            self.on_upscale_enter.set()
        if self.upscale_gate is not None:
            self.upscale_gate.wait(timeout=5.0)
        m = self.models[_handle(model_ptr)]
        ctx = self.contexts[m.ctx_id]

        if self.simulate_oom_on_upscale:
            ctx.last_error = "out of GPU memory for tile buffers"
            return int(AjiStatus.ERR_NO_MEM)

        in_buf = _deref(in_ptr, AjiImgBuffer)
        out_buf = _deref(out_ptr, AjiImgBuffer)

        if (
            out_buf.width != in_buf.width * m.scale
            or out_buf.height != in_buf.height * m.scale
            or out_buf.channels != in_buf.channels
        ):
            ctx.last_error = "output buffer dimension mismatch"
            return int(AjiStatus.ERR_ARGS)

        total = self.tile_count_for_progress
        for done in range(1, total + 1):
            if progress_fn:
                cancel = progress_fn(opaque, done, total)
                if cancel:
                    return int(AjiStatus.CANCELLED)

        in_size = in_buf.height * in_buf.stride
        out_size = out_buf.height * out_buf.stride
        in_arr = np.ctypeslib.as_array((ctypes.c_uint8 * in_size).from_address(in_buf.data))
        out_arr = np.ctypeslib.as_array((ctypes.c_uint8 * out_size).from_address(out_buf.data))

        src = in_arr.reshape(in_buf.height, in_buf.width, in_buf.channels)
        # Nearest-neighbor scale + distinct channel-preserving transformation (R/G/B preserved)
        upscaled = np.repeat(np.repeat(src, m.scale, axis=0), m.scale, axis=1)
        out_arr[:] = upscaled.reshape(-1)
        return int(AjiStatus.OK)

    def _aji_img_release(self, model_ptr_ptr: Any) -> None:
        ptr = _deref(model_ptr_ptr, c_void_p)
        if ptr.value:
            mid = int(ptr.value)
            m = self.models.pop(mid, None)
            if m is not None and m.ctx_id in self.contexts:
                self.contexts[m.ctx_id].models.discard(mid)
            ptr.value = None

    def _aji_img_last_error(self, ctx_ptr: Any) -> bytes:
        ctx = self.contexts.get(_handle(ctx_ptr))
        return (ctx.last_error if ctx else "no context").encode("utf-8")

    def _aji_img_destroy(self, ctx_ptr_ptr: Any) -> None:
        ptr = _deref(ctx_ptr_ptr, c_void_p)
        if ptr.value:
            cid = int(ptr.value)
            ctx = self.contexts.pop(cid, None)
            if ctx is not None and ctx.models:
                self.destroyed_before_models_released = True
            ptr.value = None

    def _release_device(self, backend: int, device_id: int) -> int:
        return 0

    def _memory_get(self, ctx_ptr: Any, model_ptr: Any, out_ptr: Any) -> int:
        ctx = self.contexts[_handle(ctx_ptr)]
        mem = _deref(out_ptr, AjiImgMemory)
        mem.device_free = ctx.device.vram_bytes - (512 << 20)
        mem.device_total = ctx.device.vram_bytes
        mem.ctx_activations = 0
        mem.ctx_scratch = 32 << 20
        mid = _handle(model_ptr)
        if mid:
            m = self.models[mid]
            mem.model_weights = m.weights_bytes
            mem.model_activations = m.act_bytes
            mem.model_buffers = m.buf_bytes
            if m.native:
                mem.activations_shared = 0
            elif ctx.backend == AjiBackend.DIRECTML:
                mem.activations_shared = 0
            else:
                mem.activations_shared = 1
                mem.ctx_activations = m.act_bytes
        return int(AjiStatus.OK)

    def _native_probe(self, ctx_ptr: Any, params_ptr: Any, out_ptr: Any) -> int:
        ctx = self.contexts[_handle(ctx_ptr)]
        p = _deref(params_ptr, AjiImgModelParams)
        onnx_path = p.onnx_path.decode("utf-8")
        tile_w = p.tile_w if p.tile_w > 0 else 512
        tile_h = p.tile_h if p.tile_h > 0 else 512
        ok, reason = self._can_run_native(ctx, onnx_path, tile_w, tile_h)
        if not ok:
            ctx.last_error = f"native kernels not used: {reason}"
            return int(AjiStatus.ERR)
        mem = _deref(out_ptr, AjiImgMemory)
        mem.device_free = ctx.device.vram_bytes - (256 << 20)
        mem.device_total = ctx.device.vram_bytes
        mem.model_weights = 128 << 20
        mem.model_activations = 256 << 20
        mem.model_buffers = 16 << 20
        mem.activations_shared = 0
        return int(AjiStatus.OK)


def make_fake_library(**kwargs: Any) -> tuple[AjiLibrary, FakeAjiRaw]:
    raw = FakeAjiRaw(**kwargs)
    return AjiLibrary.from_raw(raw), raw
