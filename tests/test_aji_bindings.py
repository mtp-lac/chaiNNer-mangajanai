from __future__ import annotations

import ctypes
import json
import sys
from ctypes import POINTER, c_char_p, c_int, c_size_t, c_uint64, c_void_p
from pathlib import Path
from typing import Any

import pytest

from chaiNNer_mangajanai._aji_bindings import (
    AJI_IMAGE_API_VERSION,
    AJI_PROGRESS_FN,
    AjiBackend,
    AjiImgBuffer,
    AjiImgCreateParams,
    AjiImgDevice,
    AjiImgMemory,
    AjiImgModelInfo,
    AjiImgModelParams,
    AjiLibrary,
    AjiLibraryNotFoundError,
    discover_aji_store_dirs,
    discover_engine_cache_dir,
    discover_libaji_path,
    discover_model_dirs,
    discover_runtime_pack_dirs,
    discover_trtexec_path,
)
from tests.fake_aji import FakeAjiRaw


def test_struct_field_names_offsets_and_api_version() -> None:
    assert AJI_IMAGE_API_VERSION == 1
    assert AjiBackend.TENSORRT == 1
    assert AjiBackend.DIRECTML == 2
    assert AjiBackend.TENSORRT_RTX == 3
    assert AjiBackend.VULKAN == 4

    assert [f[0] for f in AjiImgDevice._fields_] == [
        "id",
        "name",
        "vram_bytes",
        "sm_major",
        "sm_minor",
    ]
    assert [f[0] for f in AjiImgCreateParams._fields_] == [
        "api_version",
        "backend",
        "device_id",
        "cache_dir",
        "trtexec",
        "trtexec_env",
        "log",
        "log_opaque",
    ]
    assert [f[0] for f in AjiImgModelParams._fields_] == [
        "onnx_path",
        "tile_w",
        "tile_h",
        "overlap",
        "flags",
    ]
    assert [f[0] for f in AjiImgModelInfo._fields_] == [
        "scale",
        "in_channels",
        "out_channels",
        "tile_w",
        "tile_h",
        "overlap",
    ]
    assert [f[0] for f in AjiImgBuffer._fields_] == [
        "width",
        "height",
        "channels",
        "stride",
        "data",
    ]
    assert [f[0] for f in AjiImgMemory._fields_] == [
        "device_free",
        "device_total",
        "ctx_activations",
        "ctx_scratch",
        "model_weights",
        "model_activations",
        "model_buffers",
        "activations_shared",
    ]

    # Exact 64-bit C ABI layout verification
    if ctypes.sizeof(c_void_p) == 8:
        assert ctypes.sizeof(AjiImgDevice) == 152
        assert AjiImgDevice.name.offset == 8
        assert AjiImgDevice.vram_bytes.offset == 136
        assert AjiImgDevice.sm_major.offset == 144
        assert AjiImgDevice.sm_minor.offset == 148

        assert ctypes.sizeof(AjiImgCreateParams) == 56
        assert AjiImgCreateParams.backend.offset == 4
        assert AjiImgCreateParams.device_id.offset == 8
        assert AjiImgCreateParams.cache_dir.offset == 16
        assert AjiImgCreateParams.log.offset == 40
        assert AjiImgCreateParams.log_opaque.offset == 48

        assert ctypes.sizeof(AjiImgModelParams) == 24
        assert ctypes.sizeof(AjiImgModelInfo) == 24

        assert ctypes.sizeof(AjiImgBuffer) == 32
        assert AjiImgBuffer.stride.offset == 16
        assert AjiImgBuffer.data.offset == 24

        assert ctypes.sizeof(AjiImgMemory) == 64
        assert AjiImgMemory.activations_shared.offset == 56


def test_optional_symbol_probing_and_signatures() -> None:
    raw_full = FakeAjiRaw(include_optional_symbols=True)
    lib_full = AjiLibrary.from_raw(raw_full)
    assert lib_full.has_release_device
    assert lib_full.has_memory_get
    assert lib_full.has_native_probe

    assert lib_full.aji_img_create.argtypes == [POINTER(AjiImgCreateParams), c_char_p, c_size_t]
    assert lib_full.aji_img_create.restype == c_void_p
    assert lib_full.aji_img_upscale.argtypes == [
        c_void_p,
        POINTER(AjiImgBuffer),
        POINTER(AjiImgBuffer),
        AJI_PROGRESS_FN,
        c_void_p,
    ]
    assert lib_full.aji_img_release.argtypes == [POINTER(c_void_p)]
    assert lib_full.aji_img_destroy.argtypes == [POINTER(c_void_p)]
    assert lib_full.aji_img_release_device.argtypes == [c_int, c_uint64]
    assert lib_full.aji_img_memory_get.argtypes == [c_void_p, c_void_p, POINTER(AjiImgMemory)]
    assert lib_full.aji_img_native_probe.argtypes == [
        c_void_p,
        POINTER(AjiImgModelParams),
        POINTER(AjiImgMemory),
    ]

    raw_old = FakeAjiRaw(include_optional_symbols=False)
    lib_old = AjiLibrary.from_raw(raw_old)
    assert not lib_old.has_release_device
    assert not lib_old.has_memory_get
    assert not lib_old.has_native_probe


def test_missing_required_symbol_raises() -> None:
    class Incomplete:
        pass

    with pytest.raises(RuntimeError, match="missing required symbol"):
        AjiLibrary.from_raw(Incomplete())


def test_discover_libaji_path_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib_name = "aji.dll" if sys.platform == "win32" else "libaji.so"
    configured_dir = tmp_path / "configured"
    env_dir = tmp_path / "env"
    configured_dir.mkdir()
    env_dir.mkdir()
    (env_dir / lib_name).write_bytes(b"env")
    (configured_dir / lib_name).write_bytes(b"cfg")

    monkeypatch.setenv("AJI_LIB_DIR", str(env_dir))
    assert discover_libaji_path(configured_dir) == (configured_dir / lib_name).resolve()

    empty_dir = tmp_path / "empty_cache"
    empty_dir.mkdir()
    assert discover_libaji_path(empty_dir) == (env_dir / lib_name).resolve()


def test_discover_libaji_mangajanai_converter_gui_default_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform != "win32":
        pytest.skip("Windows-specific MangaJaNaiConverterGui install layout")

    monkeypatch.delenv("AJI_LIB_PATH", raising=False)
    monkeypatch.delenv("AJI_LIB_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "pf"))
    monkeypatch.setattr("shutil.which", lambda _name: None)

    inference_dir = tmp_path / "local" / "Programs" / "MangaJaNaiConverterGui" / "inference"
    inference_dir.mkdir(parents=True)
    aji_dll = inference_dir / "aji.dll"
    aji_dll.write_bytes(b"gui-aji")

    assert discover_libaji_path() == aji_dll.resolve()

    # Pointing AJI_LIB_DIR at an install root with an inference/ subfolder also works
    custom_root = tmp_path / "custom_gui"
    (custom_root / "inference").mkdir(parents=True)
    custom_dll = custom_root / "inference" / "aji.dll"
    custom_dll.write_bytes(b"custom-gui")
    monkeypatch.setenv("AJI_LIB_DIR", str(custom_root))
    assert discover_libaji_path() == custom_dll.resolve()


def test_discover_aji_stores_shared_and_local_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform != "win32":
        pytest.skip("Windows-specific MangaJaNai store layout")

    monkeypatch.delenv("AJI_STORE_DIR", raising=False)
    monkeypatch.delenv("AJI_HOME", raising=False)
    monkeypatch.delenv("AJI_TRTEXEC", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr("shutil.which", lambda _name: None)

    gui_root = tmp_path / "local" / "Programs" / "MangaJaNaiConverterGui"
    gui_lib = gui_root / "inference" / "aji.dll"
    gui_lib.parent.mkdir(parents=True)
    gui_lib.write_bytes(b"gui-aji")

    # 1. App-local runtime store: %LOCALAPPDATA%\Programs\MangaJaNaiConverterGui\runtime
    local_store = gui_root / "runtime"
    local_trt_old = local_store / "packs" / "trt-runtime" / "11.9.0-cuda13.4"
    local_trt_new = local_store / "packs" / "trt-runtime" / "11.10.0-cuda13.4"
    local_trt_v9 = local_store / "packs" / "trt-runtime" / "9.3.0-cuda12.2"
    local_sm_old = local_store / "packs" / "trt-sm86" / "11.9.0"
    local_sm_new = local_store / "packs" / "trt-sm86" / "11.10.0"
    local_models = local_store / "packs" / "models-illustrationjanai-bf16" / "3.0.0"
    local_engines = local_store / "engines" / "mangajanai-gui"
    for d in (
        local_trt_old,
        local_trt_new,
        local_trt_v9,
        local_sm_old,
        local_sm_new,
        local_models,
        local_engines,
    ):
        d.mkdir(parents=True)
    (local_trt_old / "trtexec.exe").write_bytes(b"old-11.9")
    (local_trt_new / "trtexec.exe").write_bytes(b"new-11.10")
    (local_trt_v9 / "trtexec.exe").write_bytes(b"v9")

    assert discover_aji_store_dirs(gui_lib) == [local_store.resolve()]
    assert discover_engine_cache_dir(gui_lib) == local_engines.resolve()
    # Numeric version sorting selects 11.10.0 over 11.9.0 and 9.3.0
    assert discover_trtexec_path(gui_lib) == (local_trt_new / "trtexec.exe").resolve()
    # Single compatible runtime set only (never registers competing versions simultaneously)
    pack_dirs = discover_runtime_pack_dirs(gui_lib)
    assert pack_dirs == [local_trt_new.resolve(), local_sm_new.resolve()]
    assert discover_model_dirs(gui_lib) == [local_models.resolve()]

    # 2. Shared user store (%LOCALAPPDATA%\the-database\aji) takes precedence consistently
    #    both with and without lib_path when no manifest overrides it
    shared_store = tmp_path / "local" / "the-database" / "aji"
    shared_trt = shared_store / "packs" / "trt-runtime" / "11.4.0-cuda13.4"
    shared_models = shared_store / "packs" / "models-mangajanai" / "1.0.0"
    shared_engines = shared_store / "engines" / "mangajanai-gui"
    for d in (shared_trt, shared_models, shared_engines):
        d.mkdir(parents=True)
    (shared_trt / "trtexec.exe").write_bytes(b"shared-trtexec")

    assert discover_aji_store_dirs() == [shared_store.resolve(), local_store.resolve()]
    assert discover_aji_store_dirs(gui_lib) == [shared_store.resolve(), local_store.resolve()]
    assert discover_engine_cache_dir(gui_lib) == shared_engines.resolve()
    assert discover_trtexec_path(gui_lib) == (shared_trt / "trtexec.exe").resolve()
    assert discover_runtime_pack_dirs(gui_lib) == [shared_trt.resolve()]

    # 3. Valid aji-runtime.json pointing to app-local store overrides default shared precedence
    manifest_path = gui_lib.parent / "aji-runtime.json"
    manifest_path.write_text(
        json.dumps(
            {
                "format": 1,
                "trt": str(local_trt_old),
                "trt_builder": [str(local_sm_old)],
                "models": [str(local_models)],
            }
        ),
        encoding="utf-8",
    )
    assert discover_aji_store_dirs(gui_lib)[0] == local_store.resolve()
    assert discover_engine_cache_dir(gui_lib) == local_engines.resolve()
    assert discover_trtexec_path(gui_lib) == (local_trt_old / "trtexec.exe").resolve()
    assert discover_runtime_pack_dirs(gui_lib) == [
        local_trt_old.resolve(),
        local_sm_old.resolve(),
    ]

    # 4. Malformed or stale manifest falls back cleanly without crashing
    manifest_path.write_text("{not-valid-json", encoding="utf-8")
    assert discover_engine_cache_dir(gui_lib) == shared_engines.resolve()
    manifest_path.write_text(
        json.dumps({"format": 1, "trt": str(tmp_path / "nonexistent" / "packs" / "trt")}),
        encoding="utf-8",
    )
    assert discover_runtime_pack_dirs(gui_lib) == [shared_trt.resolve()]


def test_aji_library_load_closes_dll_dirs_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform != "win32":
        pytest.skip("Windows add_dll_directory lifecycle test")

    fake_dll = tmp_path / "aji.dll"
    fake_dll.write_bytes(b"stub")
    pack_dir = tmp_path / "pack_trt"
    pack_dir.mkdir()

    created_handles: list[Any] = []

    class FakeDllHandle:
        def __init__(self, path: str) -> None:
            self.path = path
            self.closed = False

        def close(self) -> None:
            self.closed = True

    def fake_add_dll_dir(p: str) -> FakeDllHandle:
        h = FakeDllHandle(p)
        created_handles.append(h)
        return h

    monkeypatch.setattr("os.add_dll_directory", fake_add_dll_dir)
    monkeypatch.setattr(
        "chaiNNer_mangajanai._aji_bindings.discover_runtime_pack_dirs",
        lambda _p=None: [pack_dir],
    )

    # Case 1: ctypes.CDLL raises OSError -> all handles closed
    def fail_cdll(*_a: Any, **_kw: Any) -> Any:
        raise OSError("missing dependent DLL")

    monkeypatch.setattr("ctypes.CDLL", fail_cdll)
    with pytest.raises(OSError, match="missing dependent DLL"):
        AjiLibrary.load(fake_dll)
    assert len(created_handles) == 2
    assert all(h.closed for h in created_handles)

    # Case 2: CDLL succeeds, required symbol missing -> all handles closed
    created_handles.clear()
    monkeypatch.setattr("ctypes.CDLL", lambda *_a, **_kw: object())
    with pytest.raises(RuntimeError, match="missing required symbol"):
        AjiLibrary.load(fake_dll)
    assert len(created_handles) == 2
    assert all(h.closed for h in created_handles)

    # Case 3: Full success -> handles stay open until close_dll_dirs()
    created_handles.clear()
    monkeypatch.setattr("ctypes.CDLL", lambda *_a, **_kw: FakeAjiRaw())
    lib = AjiLibrary.load(fake_dll)
    assert len(created_handles) == 2
    assert all(not h.closed for h in created_handles)
    lib.close_dll_dirs()
    assert all(h.closed for h in created_handles)


def test_discover_libaji_not_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AJI_LIB_PATH", raising=False)
    monkeypatch.delenv("AJI_LIB_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "none1"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "none2"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "none3"))
    monkeypatch.setattr("shutil.which", lambda _name: None)

    with pytest.raises(AjiLibraryNotFoundError):
        discover_libaji_path(tmp_path / "missing")
