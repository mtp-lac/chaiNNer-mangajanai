"""Regression tests for libaji diagnostics in runtime and node errors."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from api import Aborted, NodeContext, Progress
from chaiNNer_mangajanai._aji_bindings import AjiImgCreateParams, AjiStatus
from chaiNNer_mangajanai._runtime import (
    AjiCancelledError,
    AjiError,
    AjiNativeKernelError,
    AjiOutOfMemoryError,
    BackendChoice,
    KernelMode,
    MangaJaNaiSession,
    RuntimeManager,
    runtime_manager,
)
from tests.fake_aji import FakeAjiRaw, FakeContext, _deref, _handle, make_fake_library
from tests.onnx_builder import write_onnx_file


def _only_context(raw: FakeAjiRaw) -> FakeContext:
    (ctx,) = raw.contexts.values()
    return ctx


def _make_loaded_session(
    tmp_path: Path, model_name: str, **fake_kwargs: Any
) -> tuple[RuntimeManager, MangaJaNaiSession, FakeAjiRaw]:
    """Create a fake library and load one native-eligible model session."""
    model_path = write_onnx_file(tmp_path / f"{model_name}.onnx")
    lib, raw = make_fake_library(native_supported_models={model_name}, **fake_kwargs)
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    session = mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT)
    return mgr, session, raw


def _patch_upscale(
    raw: FakeAjiRaw,
    behavior: Callable[[FakeContext, Callable[[], int]], int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Route the fake ``aji_img_upscale`` through ``behavior(ctx, call_original)``."""
    original = raw.aji_img_upscale._fn

    def wrapper(model_ptr: Any, in_ptr: Any, out_ptr: Any, progress_fn: Any, opaque: Any) -> int:
        return behavior(
            _only_context(raw),
            lambda: original(model_ptr, in_ptr, out_ptr, progress_fn, opaque),
        )

    monkeypatch.setattr(raw.aji_img_upscale, "_fn", wrapper)


@pytest.mark.parametrize("err_text", ["backend context creation failed", None])
def test_create_failure_reports_err_buf_and_callback_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, err_text: str | None
) -> None:
    lib, raw = make_fake_library()

    def failing_create(params_ptr: Any, err_buf: Any, err_size: int) -> None:
        params = _deref(params_ptr, AjiImgCreateParams)
        if params.log is not None:
            params.log(params.log_opaque, 1, b"CUDA driver rejected context creation")
        if err_text is not None and err_buf is not None and err_size > 0:
            err_buf.value = err_text.encode("utf-8")
        return None

    monkeypatch.setattr(raw.aji_img_create, "_fn", failing_create)
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    try:
        with pytest.raises(AjiError) as exc:
            mgr.get_or_create_context(backend_choice=BackendChoice.TENSORRT)
    finally:
        mgr.shutdown_all()
    msg = str(exc.value)
    assert "libaji diagnostics:" in msg
    assert "CUDA driver rejected context creation" in msg
    if err_text is None:
        # Empty err_buf falls back to the generic primary message, keeping callback diagnostics.
        assert "aji_img_create failed for tensorrt" in msg
    else:
        assert err_text in msg


def test_async_build_failure_captures_worker_thread_callback(tmp_path: Path) -> None:
    model_path = write_onnx_file(tmp_path / "AsyncDiag.onnx")
    on_poll = threading.Event()
    gate = threading.Event()
    lib, raw = make_fake_library(
        native_supported_models=set(),
        simulate_async_polls=1,
        simulate_async_fail=True,
        on_poll_enter=on_poll,
        poll_gate=gate,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)

    def emit_from_library_worker() -> None:
        # libaji may log from its own worker thread while the host blocks in the poll loop.
        assert on_poll.wait(timeout=5.0)
        raw._emit_log(_only_context(raw), 0, "worker-thread: ptxas fatal during engine build")
        gate.set()

    worker = threading.Thread(target=emit_from_library_worker)
    worker.start()
    try:
        with pytest.raises(AjiError) as exc:
            mgr.load_model(
                model_path,
                backend_choice=BackendChoice.TENSORRT,
                kernel_mode=KernelMode.TRT_ENGINE_ONLY,
                progress=Progress(),
            )
    finally:
        gate.set()
        worker.join(timeout=5.0)
        mgr.shutdown_all()
    assert not worker.is_alive()
    msg = str(exc.value)
    assert "Model build failed for 'AsyncDiag.onnx'" in msg
    assert "simulated trtexec build failure" in msg
    assert "libaji diagnostics:" in msg
    assert "worker-thread: ptxas fatal during engine build" in msg


def test_inference_failure_generic_status_includes_callback_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr, session, raw = _make_loaded_session(tmp_path, "InferFailDiag")

    def fail_with_log(ctx: FakeContext, call_original: Callable[[], int]) -> int:
        raw._emit_log(ctx, 0, "tile upload failed: cudaMemcpyAsync returned 700")
        ctx.last_error = "invalid device pointer"
        return int(AjiStatus.ERR)

    _patch_upscale(raw, fail_with_log, monkeypatch)
    try:
        with pytest.raises(AjiError) as exc:
            session.upscale_array(np.zeros((8, 8, 3), dtype=np.float32))
    finally:
        mgr.shutdown_all()
    msg = str(exc.value)
    assert "MangaJaNai upscale failed (status=" in msg
    assert "invalid device pointer" in msg
    assert "libaji diagnostics:" in msg
    assert "tile upload failed: cudaMemcpyAsync returned 700" in msg
    # Generic status must not be rewritten into an OOM or cancellation error.
    assert type(exc.value) is AjiError


def test_oom_error_preserves_type_tile_hint_and_callback_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr, session, raw = _make_loaded_session(tmp_path, "OomDiag", simulate_oom_on_upscale=True)

    def oom_with_log(ctx: FakeContext, call_original: Callable[[], int]) -> int:
        raw._emit_log(ctx, 1, "allocation of 2.1 GiB activation buffer failed")
        return call_original()

    _patch_upscale(raw, oom_with_log, monkeypatch)
    try:
        with pytest.raises(AjiOutOfMemoryError) as exc:
            session.upscale_array(np.zeros((8, 8, 3), dtype=np.float32))
    finally:
        mgr.shutdown_all()
    msg = str(exc.value)
    assert "Out of GPU/host memory during MangaJaNai inference" in msg
    assert "Try selecting a smaller tile size." in msg
    assert "out of GPU memory for tile buffers" in msg
    assert "libaji diagnostics:" in msg
    assert "allocation of 2.1 GiB activation buffer failed" in msg


def test_failed_probe_reason_keeps_last_error_and_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = write_onnx_file(tmp_path / "ProbeFailDiag.onnx")
    lib, raw = make_fake_library(native_supported_models=set())
    original_probe = raw.aji_img_native_probe._fn

    def probe_with_log(ctx_ptr: Any, params_ptr: Any, out_ptr: Any) -> int:
        raw._emit_log(raw.contexts[_handle(ctx_ptr)], 0, "probe: PTX JIT cache corrupted")
        return original_probe(ctx_ptr, params_ptr, out_ptr)

    monkeypatch.setattr(raw.aji_img_native_probe, "_fn", probe_with_log)
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    try:
        res = mgr.probe_native_kernel(model_path, backend_choice=BackendChoice.TENSORRT)
    finally:
        mgr.shutdown_all()
    assert res.supported is False
    assert (
        "native kernels not used: ProbeFailDiag is not a supported native architecture"
        in res.reason
    )
    assert "libaji diagnostics:" in res.reason
    assert "probe: PTX JIT cache corrupted" in res.reason


def test_diagnostics_scoped_previous_success_does_not_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr, session, raw = _make_loaded_session(tmp_path, "ScopedDiag")
    calls = {"n": 0}

    def scripted(ctx: FakeContext, call_original: Callable[[], int]) -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            raw._emit_log(ctx, 0, "transient warning from successful upscale")
            return call_original()
        raw._emit_log(ctx, 0, "fatal: kernel launch failed on second upscale")
        ctx.last_error = "kernel launch failure"
        return int(AjiStatus.ERR)

    _patch_upscale(raw, scripted, monkeypatch)
    img = np.zeros((8, 8, 3), dtype=np.float32)
    assert session.upscale_array(img).shape == (32, 32, 3)
    try:
        with pytest.raises(AjiError) as exc:
            session.upscale_array(img)
    finally:
        mgr.shutdown_all()
    msg = str(exc.value)
    assert "fatal: kernel launch failed on second upscale" in msg
    # Warnings captured during the earlier successful operation must not leak in.
    assert "transient warning from successful upscale" not in msg


def test_diagnostics_dedupe_and_exclude_info_debug_levels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr, session, raw = _make_loaded_session(tmp_path, "LevelDiag")

    def noisy_fail(ctx: FakeContext, call_original: Callable[[], int]) -> int:
        for _ in range(3):
            raw._emit_log(ctx, 0, "repeated warning: deprecated kernel path")
        raw._emit_log(ctx, 0, "unique warning alpha")
        raw._emit_log(ctx, 1, "unique error beta")
        raw._emit_log(ctx, 2, "info: engine cache rebuilt")
        raw._emit_log(ctx, 3, "debug: cuda graph captured")
        ctx.last_error = "dedup failure"
        return int(AjiStatus.ERR)

    _patch_upscale(raw, noisy_fail, monkeypatch)
    try:
        with pytest.raises(AjiError) as exc:
            session.upscale_array(np.zeros((8, 8, 3), dtype=np.float32))
    finally:
        mgr.shutdown_all()
    msg = str(exc.value)
    assert msg.count("repeated warning: deprecated kernel path") == 1
    assert "unique warning alpha" in msg
    assert "unique error beta" in msg
    assert "info: engine cache rebuilt" not in msg
    assert "debug: cuda graph captured" not in msg


def test_diagnostics_retain_last_sixteen_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr, session, raw = _make_loaded_session(tmp_path, "RetentionDiag")

    def flood_fail(ctx: FakeContext, call_original: Callable[[], int]) -> int:
        for i in range(1, 20):
            raw._emit_log(ctx, 0, f"retained warning {i:02d}")
        raw._emit_log(ctx, 1, "retained error 20")
        ctx.last_error = "flood failure"
        return int(AjiStatus.ERR)

    _patch_upscale(raw, flood_fail, monkeypatch)
    try:
        with pytest.raises(AjiError) as exc:
            session.upscale_array(np.zeros((8, 8, 3), dtype=np.float32))
    finally:
        mgr.shutdown_all()
    msg = str(exc.value)
    for i in range(1, 5):
        assert f"retained warning {i:02d}" not in msg
    for i in range(5, 20):
        assert f"retained warning {i:02d}" in msg
    assert "retained error 20" in msg
    assert msg.index("retained warning 05") < msg.index("retained error 20")


def test_success_with_callback_warnings_does_not_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr, session, raw = _make_loaded_session(tmp_path, "WarnOkDiag")

    def warn_then_succeed(ctx: FakeContext, call_original: Callable[[], int]) -> int:
        raw._emit_log(ctx, 0, "non-fatal: fp16 fallback for two layers")
        return call_original()

    _patch_upscale(raw, warn_then_succeed, monkeypatch)
    out = session.upscale_array(np.zeros((8, 8, 3), dtype=np.float32))
    assert out.shape == (32, 32, 3)
    mgr.shutdown_all()


def test_native_only_rejection_keeps_callback_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = write_onnx_file(tmp_path / "UnsupportedDiag.onnx")
    lib, raw = make_fake_library(native_supported_models=set())
    original_load = raw.aji_img_load._fn

    def load_with_log(ctx_ptr: Any, params_ptr: Any) -> Any:
        result = original_load(ctx_ptr, params_ptr)
        raw._emit_log(raw.contexts[_handle(ctx_ptr)], 0, "kernel cache for UnsupportedDiag is corrupted")
        return result

    monkeypatch.setattr(raw.aji_img_load, "_fn", load_with_log)
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    try:
        with pytest.raises(AjiNativeKernelError) as exc:
            mgr.load_model(
                model_path,
                backend_choice=BackendChoice.TENSORRT,
                kernel_mode=KernelMode.NATIVE_ONLY,
            )
    finally:
        mgr.shutdown_all()
    msg = str(exc.value)
    assert "were not activated" in msg
    # libaji's own fallback reason (parsed from its info log) stays the primary cause.
    assert "not a supported native architecture" in msg
    assert "libaji diagnostics:" in msg
    assert "kernel cache for UnsupportedDiag is corrupted" in msg


def test_cancellation_semantics_not_rewritten_by_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr, session, raw = _make_loaded_session(tmp_path, "CancelDiag")
    calls = {"n": 0}

    aborted_error = Aborted("cancelled by progress")

    class AbortOnFirstReport(Progress):
        def set_progress(self, progress: float) -> None:
            raise aborted_error

    def scripted(ctx: FakeContext, call_original: Callable[[], int]) -> int:
        calls["n"] += 1
        raw._emit_log(ctx, 0, "diagnostic emitted during cancelled run")
        if calls["n"] == 1:
            return call_original()  # host progress callback aborts mid-tile
        ctx.last_error = "stale failure from an earlier operation"
        return int(AjiStatus.CANCELLED)

    _patch_upscale(raw, scripted, monkeypatch)
    img = np.zeros((8, 8, 3), dtype=np.float32)

    # Host-side Progress exceptions keep their type and message untouched.
    with pytest.raises(Aborted) as aborted_exc:
        session.upscale_array(img, progress=AbortOnFirstReport())
    assert aborted_exc.value is aborted_error
    assert str(aborted_exc.value) == "cancelled by progress"

    # Cancellation must not pick up a stale last_error or callback diagnostics.
    try:
        with pytest.raises(AjiCancelledError) as cancel_exc:
            session.upscale_array(img)
    finally:
        mgr.shutdown_all()
    assert type(cancel_exc.value) is AjiCancelledError
    assert str(cancel_exc.value) == "MangaJaNai upscale cancelled"


def test_upscale_image_node_rethrows_enriched_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chaiNNer_mangajanai  # noqa: F401
    from chaiNNer_mangajanai.mangajanai.io.load_model import load_model_node
    from chaiNNer_mangajanai.mangajanai.processing.upscale_image import upscale_image_node

    model_path = write_onnx_file(tmp_path / "4x_NodeDiag.onnx")
    lib, raw = make_fake_library(
        native_supported_models={"4x_NodeDiag"}, simulate_oom_on_upscale=True
    )

    def oom_with_log(ctx: FakeContext, call_original: Callable[[], int]) -> int:
        raw._emit_log(ctx, 0, "CUDA error 2: out of memory in kernel launch")
        return call_original()

    _patch_upscale(raw, oom_with_log, monkeypatch)
    runtime_manager._library_loader = lambda _d: lib
    try:
        model, _, _ = load_model_node(model_path)
        ctx = NodeContext(settings_dict={"backend": "tensorrt", "gpu_index": 0})
        img = np.zeros((8, 8, 3), dtype=np.float32)
        img.setflags(write=False)
        with pytest.raises(AjiOutOfMemoryError) as exc:
            upscale_image_node(
                ctx, img, model, "default", "auto", 512, 512, 512, 128, False, False
            )
    finally:
        runtime_manager._library_loader = None
        runtime_manager.shutdown_all()
    msg = str(exc.value)
    assert "Try selecting a smaller tile size." in msg
    assert "out of GPU memory for tile buffers" in msg
    assert "libaji diagnostics:" in msg
    assert "CUDA error 2: out of memory in kernel launch" in msg
