from __future__ import annotations

import gc
import os
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from chaiNNer_mangajanai._aji_bindings import AjiBackend, AjiStatus
from chaiNNer_mangajanai._runtime import (
    AjiError,
    AjiNativeKernelError,
    AjiOutOfMemoryError,
    BackendChoice,
    KernelMode,
    RuntimeManager,
    load_model_descriptor,
    resolve_backend_and_device,
)
from tests.fake_aji import FakeDevice, make_fake_library
from tests.onnx_builder import write_onnx_file


def test_gpu_index_preserved_across_backend_filtering() -> None:
    # GPU 0 = pre-Turing GTX 1080, GPU 1 = datacenter A100 (SM 8.0)
    lib, _ = make_fake_library(
        devices_by_backend={
            int(AjiBackend.TENSORRT_RTX): [
                FakeDevice(10, "NVIDIA GTX 1080", 8 << 30, 6, 1),
                FakeDevice(20, "NVIDIA A100", 80 << 30, 8, 0),
            ],
            int(AjiBackend.TENSORRT): [
                FakeDevice(10, "NVIDIA GTX 1080", 8 << 30, 6, 1),
                FakeDevice(20, "NVIDIA A100", 80 << 30, 8, 0),
            ],
            int(AjiBackend.DIRECTML): [
                FakeDevice(10, "NVIDIA GTX 1080", 8 << 30, 6, 1),
                FakeDevice(20, "NVIDIA A100", 80 << 30, 0, 0),
            ],
        }
    )
    # Requesting gpu_index=1 in AUTO skips TRT-RTX on A100 and selects TRT on A100 (NOT GPU 0!)
    choice, backend, dev = resolve_backend_and_device(lib, BackendChoice.AUTO, gpu_index=1)
    assert choice == BackendChoice.TENSORRT
    assert backend == AjiBackend.TENSORRT
    assert dev.name == "NVIDIA A100"

    # Requesting gpu_index=1 explicitly on TensorRT picks index 1 without off-by-one filtering error
    choice2, _, dev2 = resolve_backend_and_device(lib, BackendChoice.TENSORRT, gpu_index=1)
    assert choice2 == BackendChoice.TENSORRT
    assert dev2.name == "NVIDIA A100"

    # Requesting gpu_index=0 (GTX 1080) explicitly on TensorRT fails cleanly instead of picking A100
    with pytest.raises(AjiError, match="GTX 1080"):
        resolve_backend_and_device(lib, BackendChoice.TENSORRT, gpu_index=0)


def test_native_hat_l_kernel_selection_and_env_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AJI_NATIVE", "custom_prev")
    model_path = write_onnx_file(
        tmp_path / "IllustrationJaNai_V3_detail.onnx",
        weights=[("hat.weight", [180, 180, 3, 3], 16, b"\x00" * 64)],
        in_channels=3,
        height=None,
        width=None,
    )

    lib, raw = make_fake_library(native_supported_models={"IllustrationJaNai_V3_detail"})
    mgr = RuntimeManager(library_loader=lambda _d: lib)

    m_native = mgr.load_model(
        model_path,
        backend_choice=BackendChoice.TENSORRT_RTX,
        kernel_mode=KernelMode.AUTO,
        tile_w=512,
        tile_h=512,
        overlap=128,
    )
    assert m_native.metadata.using_native_kernels is True
    assert "HAT-L" in m_native.metadata.native_description
    assert m_native.metadata.tile_w == 512
    assert m_native.metadata.tile_h == 512
    assert os.environ.get("AJI_NATIVE") == "custom_prev"

    m_auto_fallback = mgr.load_model(
        model_path,
        backend_choice=BackendChoice.TENSORRT_RTX,
        kernel_mode=KernelMode.AUTO,
        tile_w=510,
        tile_h=512,
        overlap=128,
    )
    assert m_auto_fallback.metadata.using_native_kernels is False
    assert raw.load_calls[-1]["tile_w"] == 510
    assert raw.load_calls[-1]["env_native"] is True

    m_trt = mgr.load_model(
        model_path,
        backend_choice=BackendChoice.TENSORRT_RTX,
        kernel_mode=KernelMode.TRT_ENGINE_ONLY,
        tile_w=512,
        tile_h=512,
    )
    assert m_trt.metadata.using_native_kernels is False
    assert raw.load_calls[-1]["env_native"] is False
    assert os.environ.get("AJI_NATIVE") == "custom_prev"

    mgr.shutdown_all()
    assert raw.destroyed_before_models_released is False


@pytest.mark.parametrize("include_optional_symbols", [False, True])
def test_native_only_rejects_libaji_fallback_and_releases_model(
    tmp_path: Path, include_optional_symbols: bool,
) -> None:
    unsupported = write_onnx_file(tmp_path / "UnknownArch.onnx", in_channels=3, height=None, width=None)
    lib, raw = make_fake_library(
        native_supported_models=set(), include_optional_symbols=include_optional_symbols,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)

    for backend in (BackendChoice.TENSORRT, BackendChoice.DIRECTML):
        with pytest.raises(AjiNativeKernelError, match="were not activated"):
            mgr.load_model(
                unsupported, backend_choice=backend, kernel_mode=KernelMode.NATIVE_ONLY,
            )
        assert len(raw.models) == 0

    assert len(raw.load_calls) == 2
    mgr.shutdown_all()
    assert raw.destroyed_before_models_released is False


@pytest.mark.parametrize("kernel_mode", [KernelMode.AUTO, KernelMode.NATIVE_ONLY])
@pytest.mark.parametrize("include_optional_symbols", [False, True])
def test_native_compilation_is_delegated_to_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    kernel_mode: KernelMode, include_optional_symbols: bool,
) -> None:
    from api.node_context import Progress

    model_path = write_onnx_file(tmp_path / "NewArchitecture.onnx", height=128, width=256)
    lib, raw = make_fake_library(
        devices_by_backend={
            int(AjiBackend.TENSORRT): [FakeDevice(1, "Library-supported GPU", 8 << 30, 7, 5)],
        },
        include_optional_symbols=include_optional_symbols,
        simulate_native_build=True,
        simulate_async_polls=2,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)

    def unexpected_probe(*_args: object, **_kwargs: object) -> None:
        pytest.fail("A diagnostic probe must not gate model loading")

    monkeypatch.setattr(mgr, "probe_native_kernel", unexpected_probe)
    if include_optional_symbols:
        monkeypatch.setattr(lib, "aji_img_native_probe", unexpected_probe)
    # libaji may support models/devices that older host heuristics would reject.
    monkeypatch.setattr(raw, "_can_run_native", lambda *_args: (True, "native CUDA"))
    monkeypatch.setenv("AJI_NATIVE", "previous")

    session = mgr.load_model(
        model_path, backend_choice=BackendChoice.TENSORRT,
        kernel_mode=kernel_mode, progress=Progress(),
    )
    assert len(raw.load_calls) == 1
    assert raw.load_calls[0]["env_native"] is True
    assert raw.load_calls[0]["async_build"] is True
    assert raw.load_calls[0]["tile_w"] == 256
    assert raw.load_calls[0]["tile_h"] == 128
    assert next(iter(raw.models.values())).poll_count == 2
    assert session.metadata.using_native_kernels is True
    assert session.metadata.native_description == "compiled native CUDA"
    assert os.environ["AJI_NATIVE"] == "previous"
    output = session.upscale_array(np.zeros((8, 8, 3), dtype=np.float32))
    assert output.shape == (32, 32, 3)

    assert mgr.load_model(
        model_path, backend_choice=BackendChoice.TENSORRT,
        kernel_mode=kernel_mode, progress=Progress(),
    ) is session
    assert len(raw.load_calls) == 1
    mgr.shutdown_all()
    assert not raw.models
    assert raw.destroyed_before_models_released is False


@pytest.mark.parametrize("native", [False, True])
def test_libaji_build_failure_releases_model_and_allows_retry(
    tmp_path: Path, native: bool,
) -> None:
    from api.node_context import Progress

    model_path = write_onnx_file(tmp_path / "BuildFailure.onnx")
    lib, raw = make_fake_library(
        native_supported_models={"BuildFailure"} if native else set(),
        simulate_native_build=True, simulate_async_fail=True,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    kernel_mode = KernelMode.NATIVE_ONLY if native else KernelMode.AUTO
    detail = "native kernel compilation" if native else "trtexec build"
    with pytest.raises(AjiError, match=f"Model build failed.*simulated {detail} failure"):
        mgr.load_model(
            model_path, backend_choice=BackendChoice.TENSORRT,
            kernel_mode=kernel_mode, progress=Progress(),
        )
    assert not raw.models

    raw.simulate_async_fail = False
    session = mgr.load_model(
        model_path, backend_choice=BackendChoice.TENSORRT,
        kernel_mode=kernel_mode, progress=Progress(),
    )
    assert session.metadata.using_native_kernels is native
    assert len(raw.load_calls) == 2
    mgr.shutdown_all()


@pytest.mark.parametrize("phase", ["load", "build", "model_info"])
def test_model_failure_includes_callback_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    from api.node_context import Progress

    model_path = write_onnx_file(tmp_path / "DiagnosticFailure.onnx")
    lib, raw = make_fake_library(
        native_supported_models=set(),
        fail_first_load=phase == "load",
        simulate_async_fail=phase == "build",
    )
    symbol = {
        "load": "aji_img_load",
        "build": "aji_img_model_state",
        "model_info": "aji_img_model_info_get",
    }[phase]
    original = getattr(lib, symbol)
    diagnostic = f"{phase}: compiler could not open required kernel source"

    def fail_with_diagnostic(*args: object) -> object:
        result = original(*args)
        ctx = next(iter(raw.contexts.values()))
        raw._emit_log(ctx, 0, diagnostic)
        if phase == "model_info":
            ctx.last_error = "model metadata unavailable"
            return int(AjiStatus.ERR)
        return result

    monkeypatch.setattr(lib, symbol, fail_with_diagnostic)
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    try:
        with pytest.raises(AjiError) as exc:
            mgr.load_model(
                model_path, backend_choice=BackendChoice.TENSORRT,
                progress=Progress(),
            )
        primary_error = {
            "load": "transient load failure",
            "build": "simulated trtexec build failure",
            "model_info": "model metadata unavailable",
        }[phase]
        assert "DiagnosticFailure.onnx" in str(exc.value)
        assert primary_error in str(exc.value)
        assert diagnostic in str(exc.value)
        assert not raw.models
    finally:
        mgr.shutdown_all()


@pytest.mark.parametrize("backend", [BackendChoice.TENSORRT, BackendChoice.DIRECTML])
def test_native_probe_uses_library_eligibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: BackendChoice,
) -> None:
    model_path = write_onnx_file(tmp_path / "Probe.onnx")
    lib, raw = make_fake_library(
        devices_by_backend={
            int(AjiBackend.TENSORRT): [FakeDevice(1, "GPU", 8 << 30, 7, 5)],
            int(AjiBackend.DIRECTML): [FakeDevice(1, "GPU", 8 << 30, 0, 0)],
        },
    )
    monkeypatch.setattr(raw, "_can_run_native", lambda *_args: (True, "native CUDA"))
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    assert mgr.probe_native_kernel(model_path, backend_choice=backend).supported is True
    assert not raw.load_calls
    mgr.shutdown_all()


def test_cache_key_isolates_library_path_and_trtexec(tmp_path: Path) -> None:
    model_path = write_onnx_file(tmp_path / "IllustrationJaNai_V3_detail.onnx")
    lib_a, raw_a = make_fake_library(native_supported_models={"IllustrationJaNai_V3_detail"})
    lib_a.path = tmp_path / "a" / "aji.dll"
    lib_b, raw_b = make_fake_library(native_supported_models={"IllustrationJaNai_V3_detail"})
    lib_b.path = tmp_path / "b" / "aji.dll"

    mgr = RuntimeManager(library_loader=lambda d: lib_b if d == "dir_b" else lib_a)

    m_a1 = mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT, libaji_dir="dir_a", trtexec="trt1")
    m_a2 = mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT, libaji_dir="dir_a", trtexec="trt2")
    m_b = mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT, libaji_dir="dir_b", trtexec="trt1")

    assert m_a1 is not m_a2
    assert m_a1 is not m_b
    assert len(raw_a.load_calls) == 2
    assert len(raw_b.load_calls) == 1
    mgr.shutdown_all()


def test_concurrent_single_flight_and_retry_after_failure(tmp_path: Path) -> None:
    model_path = write_onnx_file(tmp_path / "IllustrationJaNai_V3_detail.onnx")
    lib, raw = make_fake_library(
        native_supported_models={"IllustrationJaNai_V3_detail"},
        load_delay_s=0.05,
        fail_first_load=True,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)

    # First load fails; retry must succeed cleanly
    with pytest.raises(AjiError, match="transient load failure"):
        mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT),
                range(4),
            )
        )
    assert all(r is results[0] for r in results)
    # 1 failed + 1 successful load
    assert len(raw.load_calls) == 2
    mgr.shutdown_all()


def test_close_waits_for_inflight_upscale(tmp_path: Path) -> None:
    model_path = write_onnx_file(tmp_path / "IllustrationJaNai_V3_detail.onnx")
    entered = threading.Event()
    gate = threading.Event()
    lib, _ = make_fake_library(
        native_supported_models={"IllustrationJaNai_V3_detail"},
        on_upscale_enter=entered,
        upscale_gate=gate,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    model = mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT)

    img = np.zeros((8, 8, 3), dtype=np.float32)
    out_holder: list[np.ndarray] = []

    t_up = threading.Thread(target=lambda: out_holder.append(model.upscale_array(img)))
    t_up.start()
    assert entered.wait(timeout=2.0)

    close_done = threading.Event()

    def _do_close() -> None:
        model.close()
        close_done.set()

    t_close = threading.Thread(target=_do_close)
    t_close.start()
    # close() must block while upscale is in flight
    assert not close_done.wait(timeout=0.05)

    gate.set()
    t_up.join(timeout=2.0)
    t_close.join(timeout=2.0)
    assert close_done.is_set()
    assert len(out_holder) == 1
    assert out_holder[0].shape == (32, 32, 3)

    with pytest.raises(AjiError, match="released"):
        model.upscale_array(img)


def test_shutdown_waits_for_inflight_async_load(tmp_path: Path) -> None:
    model_path = write_onnx_file(tmp_path / "CustomTrt.onnx")
    entered = threading.Event()
    gate = threading.Event()
    lib, raw = make_fake_library(
        native_supported_models=set(),
        simulate_async_polls=1,
        on_poll_enter=entered,
        poll_gate=gate,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)

    from api.node_context import Progress

    loaded: list[object] = []
    t_load = threading.Thread(
        target=lambda: loaded.append(
            mgr.load_model(
                model_path,
                backend_choice=BackendChoice.TENSORRT,
                kernel_mode=KernelMode.TRT_ENGINE_ONLY,
                progress=Progress(),
            )
        )
    )
    t_load.start()
    assert entered.wait(timeout=2.0)

    shutdown_done = threading.Event()
    t_sd = threading.Thread(target=lambda: (mgr.shutdown_all(), shutdown_done.set()))
    t_sd.start()
    assert not shutdown_done.wait(timeout=0.05)

    gate.set()
    t_load.join(timeout=2.0)
    t_sd.join(timeout=2.0)
    assert shutdown_done.is_set()
    assert raw.destroyed_before_models_released is False
    assert len(raw.models) == 0
    assert len(raw.contexts) == 0


def test_trim_chain_cache_and_lru_eviction(tmp_path: Path) -> None:
    m1_path = write_onnx_file(tmp_path / "M1.onnx")
    m2_path = write_onnx_file(tmp_path / "M2.onnx")
    m3_path = write_onnx_file(tmp_path / "M3.onnx")

    lib, raw = make_fake_library(native_supported_models={"M1", "M2", "M3"})
    mgr = RuntimeManager(library_loader=lambda _d: lib, max_cached_models=2)

    m1 = mgr.load_model(m1_path, backend_choice=BackendChoice.TENSORRT)
    m1_ref = weakref.ref(m1)
    m2 = mgr.load_model(m2_path, backend_choice=BackendChoice.TENSORRT)
    m3 = mgr.load_model(m3_path, backend_choice=BackendChoice.TENSORRT)

    # m1 was evicted from strong LRU, but stays alive while caller holds m1 -> weak cache reuses it
    assert mgr.load_model(m1_path, backend_choice=BackendChoice.TENSORRT) is m1

    # Dropping m1 and trimming chain cache frees unreferenced model handle
    del m1, m2, m3
    mgr.trim_chain_cache()
    gc.collect()
    assert m1_ref() is None
    assert len(raw.models) == 0
    mgr.shutdown_all()


def test_model_bytes_snapshot_survives_source_overwrite_or_delete(tmp_path: Path) -> None:
    model_path = write_onnx_file(tmp_path / "IllustrationJaNai_V3_detail.onnx")
    original_bytes = model_path.read_bytes()

    lib, _ = make_fake_library(native_supported_models={"IllustrationJaNai_V3_detail"})
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    model = mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT)

    # Overwrite and then delete file on disk; model.bytes must return immutable load snapshot
    model_path.write_bytes(b"corrupted")
    assert model.bytes == original_bytes
    model_path.unlink()
    assert model.bytes == original_bytes


def test_same_size_same_mtime_replacement_not_stale_cached(tmp_path: Path) -> None:
    model_path = write_onnx_file(
        tmp_path / "Model.onnx",
        weights=[("w1", [4, 3, 3, 3], 10, b"\x01" * 16)],
    )
    stat0 = model_path.stat()
    bytes_v1 = model_path.read_bytes()

    lib, raw = make_fake_library(native_supported_models={"Model"})
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    m1 = mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT)
    assert m1.bytes == bytes_v1

    # Replace with exact same length and identical mtime_ns
    model_path_bytes_v2 = bytes_v1.replace(b"\x01" * 16, b"\x02" * 16)
    assert len(model_path_bytes_v2) == len(bytes_v1)
    model_path.write_bytes(model_path_bytes_v2)
    os.utime(model_path, ns=(stat0.st_atime_ns, stat0.st_mtime_ns))

    m2 = mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT)
    assert m2 is not m1
    assert m2.bytes == model_path_bytes_v2
    assert len(raw.load_calls) == 2


def test_load_model_from_descriptor_detects_disk_swap(tmp_path: Path) -> None:
    model_path = write_onnx_file(tmp_path / "4x_IllustrationJaNai_V3_detail.onnx")
    desc = load_model_descriptor(model_path)

    lib, _ = make_fake_library(native_supported_models={"4x_IllustrationJaNai_V3_detail"})
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    session = mgr.load_model(desc, backend_choice=BackendChoice.TENSORRT)
    assert session.metadata.scale == 4

    # Modify file on disk after descriptor was loaded -> load_model refuses stale descriptor
    model_path.write_bytes(b"tampered-on-disk")
    with pytest.raises(AjiError, match="changed on disk"):
        mgr.load_model(desc, backend_choice=BackendChoice.TENSORRT, tile_w=256, tile_h=256)


def test_partially_fixed_input_preserves_fixed_axis(tmp_path: Path) -> None:
    model_path = write_onnx_file(
        tmp_path / "PartialFixed.onnx",
        in_channels=3,
        height=128,
        width=None,
    )
    lib, raw = make_fake_library(native_supported_models=set())
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    session = mgr.load_model(
        model_path,
        backend_choice=BackendChoice.TENSORRT,
        kernel_mode=KernelMode.TRT_ENGINE_ONLY,
        tile_w=510,
        tile_h=512,
    )
    assert raw.load_calls[-1]["tile_h"] == 128
    assert raw.load_calls[-1]["tile_w"] == 510
    assert session.metadata.tile_h == 128


def test_cancelled_single_flight_waiter_unblocks(tmp_path: Path) -> None:
    from api.node_context import Aborted, Progress

    model_path = write_onnx_file(tmp_path / "CustomTrt.onnx")
    entered = threading.Event()
    gate = threading.Event()
    lib, _ = make_fake_library(
        native_supported_models=set(),
        simulate_async_polls=1,
        on_poll_enter=entered,
        poll_gate=gate,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)

    t_owner = threading.Thread(
        target=lambda: mgr.load_model(
            model_path,
            backend_choice=BackendChoice.TENSORRT,
            kernel_mode=KernelMode.TRT_ENGINE_ONLY,
            progress=Progress(),
        )
    )
    t_owner.start()
    assert entered.wait(timeout=2.0)

    class WaiterProgress(Progress):
        def __init__(self) -> None:
            self._aborted = False

        @property
        def aborted(self) -> bool:
            return self._aborted

        def suspend(self) -> None:
            self._aborted = True
            raise Aborted()

    with pytest.raises(Aborted):
        mgr.load_model(
            model_path,
            backend_choice=BackendChoice.TENSORRT,
            kernel_mode=KernelMode.TRT_ENGINE_ONLY,
            progress=WaiterProgress(),
        )

    gate.set()
    t_owner.join(timeout=2.0)
    mgr.shutdown_all()


def test_cancelled_different_key_load_does_not_wait_or_start_build(tmp_path: Path) -> None:
    from api.node_context import Aborted, Progress

    model_path = write_onnx_file(tmp_path / "ConcurrentBuild.onnx")
    entered = threading.Event()
    gate = threading.Event()
    lib, raw = make_fake_library(
        native_supported_models=set(), simulate_async_polls=1,
        on_poll_enter=entered, poll_gate=gate,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)

    class CancelWhileWaiting(Progress):
        def suspend(self) -> None:
            raise Aborted()

    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(
            mgr.load_model, model_path, backend_choice=BackendChoice.TENSORRT,
            tile_w=512, progress=Progress(),
        )
        try:
            assert entered.wait(timeout=2.0)
            waiter = pool.submit(
                mgr.load_model, model_path, backend_choice=BackendChoice.TENSORRT,
                tile_w=256, progress=CancelWhileWaiting(),
            )
            with pytest.raises(Aborted):
                waiter.result(timeout=2.0)
            assert len(raw.load_calls) == 1
            assert not owner.done()
        finally:
            gate.set()
        owner.result(timeout=2.0)

    # The cancelled request must leave its cache key and the capture lock usable.
    mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT, tile_w=256, progress=Progress())
    assert len(raw.load_calls) == 2
    mgr.shutdown_all()
    assert not raw.models


def test_concurrent_context_destroy_and_get_memory(tmp_path: Path) -> None:
    model_path = write_onnx_file(tmp_path / "IllustrationJaNai_V3_detail.onnx")
    entered = threading.Event()
    gate = threading.Event()
    lib, raw = make_fake_library(
        native_supported_models={"IllustrationJaNai_V3_detail"},
        on_upscale_enter=entered,
        upscale_gate=gate,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    model = mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT)
    ctx = model._ctx

    assert ctx.get_memory() is not None

    # Hold model active in upscale while two threads call ctx.destroy() concurrently
    img = np.zeros((8, 8, 3), dtype=np.float32)
    t_up = threading.Thread(target=lambda: model.upscale_array(img))
    t_up.start()
    assert entered.wait(timeout=2.0)

    # Closing model in thread 1 blocks until upscale finishes; concurrent ctx.destroy() in threads 2 & 3
    # must wait for teardown completion rather than destroying early
    d1_done = threading.Event()
    d2_done = threading.Event()
    t_c = threading.Thread(target=model.close)
    t_c.start()
    t_d1 = threading.Thread(target=lambda: (ctx.destroy(), d1_done.set()))
    t_d2 = threading.Thread(target=lambda: (ctx.destroy(), d2_done.set()))
    t_d1.start()
    t_d2.start()
    assert not d1_done.wait(timeout=0.05)

    gate.set()
    t_up.join(timeout=2.0)
    t_c.join(timeout=2.0)
    t_d1.join(timeout=2.0)
    t_d2.join(timeout=2.0)
    assert d1_done.is_set() and d2_done.is_set()
    assert raw.destroyed_before_models_released is False
    assert ctx.get_memory() is None


def test_bgr_rgb_roundtrip_and_immutability(tmp_path: Path) -> None:
    model_path = write_onnx_file(tmp_path / "IllustrationJaNai_V3_detail.onnx")
    lib, _ = make_fake_library(native_supported_models={"IllustrationJaNai_V3_detail"}, scale=4)
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    model = mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT)

    bgr = np.zeros((8, 12, 3), dtype=np.float32)
    bgr[:, :, 0] = 0.2
    bgr[:, :, 1] = 0.6
    bgr[:, :, 2] = 0.9
    bgr.setflags(write=False)

    out = model.upscale_array(bgr)
    assert out.shape == (32, 48, 3)
    assert out.dtype == np.float32
    assert np.allclose(out[:, :, 0], round(0.2 * 255) / 255.0, atol=1e-4)
    assert np.allclose(out[:, :, 1], round(0.6 * 255) / 255.0, atol=1e-4)
    assert np.allclose(out[:, :, 2], round(0.9 * 255) / 255.0, atol=1e-4)

    gray = np.full((8, 12), 0.4, dtype=np.float32)
    gray.setflags(write=False)
    out_gray = model.upscale_array(gray)
    assert out_gray.shape == (32, 48)
    assert np.allclose(out_gray, round(0.4 * 255) / 255.0, atol=1e-4)


def test_progress_cancellation_and_oom_error(tmp_path: Path) -> None:
    from api.node_context import Aborted, Progress

    model_path = write_onnx_file(tmp_path / "IllustrationJaNai_V3_detail.onnx")

    class AbortProgress(Progress):
        def __init__(self) -> None:
            self.seen: list[float] = []
            self._aborted = False

        @property
        def aborted(self) -> bool:
            return self._aborted

        def set_progress(self, progress: float) -> None:
            self.seen.append(progress)
            if len(self.seen) >= 2:
                self._aborted = True

    lib, _ = make_fake_library(tile_count_for_progress=4)
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    model = mgr.load_model(model_path, backend_choice=BackendChoice.TENSORRT)

    img = np.zeros((16, 16, 3), dtype=np.float32)
    prog = AbortProgress()
    with pytest.raises(Aborted):
        model.upscale_array(img, progress=prog)
    assert len(prog.seen) == 2

    lib_oom, _ = make_fake_library(simulate_oom_on_upscale=True)
    mgr_oom = RuntimeManager(library_loader=lambda _d: lib_oom)
    model_oom = mgr_oom.load_model(model_path, backend_choice=BackendChoice.TENSORRT)
    with pytest.raises(AjiOutOfMemoryError, match="smaller tile size"):
        model_oom.upscale_array(img)


def test_async_build_cancellation(tmp_path: Path) -> None:
    from api.node_context import Aborted, Progress

    model_path = write_onnx_file(tmp_path / "CustomTrt.onnx")

    class CancelDuringBuild(Progress):
        def __init__(self) -> None:
            self.calls = 0

        @property
        def aborted(self) -> bool:
            return self.calls >= 2

        def suspend(self) -> None:
            self.calls += 1
            if self.aborted:
                raise Aborted()

    lib, raw = make_fake_library(
        native_supported_models=set(),
        simulate_async_polls=5,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)

    with pytest.raises(Aborted):
        mgr.load_model(
            model_path,
            backend_choice=BackendChoice.TENSORRT,
            kernel_mode=KernelMode.TRT_ENGINE_ONLY,
            progress=CancelDuringBuild(),
        )
    assert len(raw.models) == 0


def test_cancellation_during_final_ready_poll_releases_model(tmp_path: Path) -> None:
    from api.node_context import Aborted, Progress

    model_path = write_onnx_file(tmp_path / "FinalReadyCancel.onnx")
    on_poll = threading.Event()
    gate = threading.Event()

    class CancelFlag(Progress):
        def __init__(self) -> None:
            self._aborted = False

        @property
        def aborted(self) -> bool:
            return self._aborted

    prog = CancelFlag()
    lib, raw = make_fake_library(
        native_supported_models=set(),
        simulate_async_polls=1,
        on_poll_enter=on_poll,
        poll_gate=gate,
    )
    mgr = RuntimeManager(library_loader=lambda _d: lib)

    def _trigger_abort() -> None:
        assert on_poll.wait(timeout=5.0)
        prog._aborted = True
        gate.set()

    t = threading.Thread(target=_trigger_abort)
    t.start()
    try:
        with pytest.raises(Aborted):
            mgr.load_model(
                model_path,
                backend_choice=BackendChoice.TENSORRT,
                kernel_mode=KernelMode.TRT_ENGINE_ONLY,
                progress=prog,
            )
    finally:
        gate.set()
        t.join(timeout=5.0)

    # Newly ready native handle must be released and never cached
    assert len(raw.models) == 0
    assert len(mgr._models) == 0


def test_production_discovery_caches_defaults_until_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_dll = tmp_path / "inference" / "aji.dll"
    fake_dll.parent.mkdir(parents=True)
    fake_dll.write_bytes(b"dll")

    lib, raw = make_fake_library(native_supported_models={"IllustrationJaNai_V3_detail"})
    lib.path = fake_dll

    engines_v1 = tmp_path / "store" / "engines"
    engines_v2 = engines_v1 / "mangajanai-gui"
    engines_v1.mkdir(parents=True)
    trtexec_p = tmp_path / "store" / "trtexec.exe"
    trtexec_p.write_bytes(b"exe")

    current_cache = [engines_v1]
    monkeypatch.setattr(
        "chaiNNer_mangajanai._runtime.discover_libaji_path", lambda _c=None: fake_dll
    )
    monkeypatch.setattr(
        "chaiNNer_mangajanai._runtime.AjiLibrary.load", lambda _p: lib
    )
    monkeypatch.setattr(
        "chaiNNer_mangajanai._runtime.discover_engine_cache_dir",
        lambda _p=None: current_cache[0],
    )
    monkeypatch.setattr(
        "chaiNNer_mangajanai._runtime.discover_trtexec_path",
        lambda _p=None: trtexec_p,
    )

    mgr = RuntimeManager()
    ctx1 = mgr.get_or_create_context(backend_choice=BackendChoice.TENSORRT)
    assert ctx1.cache_dir == str(engines_v1)
    assert ctx1.trtexec == str(trtexec_p)

    # Even if a sub-directory appears mid-session, cached defaults prevent context churn
    engines_v2.mkdir(parents=True)
    current_cache[0] = engines_v2
    ctx2 = mgr.get_or_create_context(backend_choice=BackendChoice.TENSORRT)
    assert ctx2 is ctx1
    assert len(mgr._contexts) == 1

    # After shutdown_all(), fresh discovery picks up the new path
    mgr.shutdown_all()
    ctx3 = mgr.get_or_create_context(backend_choice=BackendChoice.TENSORRT)
    assert ctx3.cache_dir == str(engines_v2)
    mgr.shutdown_all()
