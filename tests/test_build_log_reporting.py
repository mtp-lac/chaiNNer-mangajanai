from __future__ import annotations

from pathlib import Path

import pytest

from chaiNNer_mangajanai._runtime import AjiError, BackendChoice, RuntimeManager
from tests.fake_aji import make_fake_library
from tests.onnx_builder import write_onnx_file


@pytest.mark.parametrize("reference_channel", ["primary", "callback"])
@pytest.mark.parametrize("log_state", ["present", "missing", "outside_cache", "directory"])
def test_load_failure_includes_available_build_log_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    log_state: str, reference_channel: str,
) -> None:
    model_path = write_onnx_file(tmp_path / "BuildFailure.onnx")
    cache_dir = tmp_path / "engine cache (test)"
    cache_dir.mkdir()
    log_dir = tmp_path if log_state == "outside_cache" else cache_dir
    build_log = log_dir / "model.engine.build.log"
    if log_state == "present" or log_state == "outside_cache":
        build_log.write_text("compiler startup\n[E] Unsupported operator: BrokenOp\n", encoding="utf-8")
    elif log_state == "directory":
        build_log.mkdir()

    lib, raw = make_fake_library(fail_first_load=True)
    original_load = lib.aji_img_load
    primary_error = f"TensorRT engine build failed for BuildFailure (see {build_log})"

    def fail_with_build_log(*args: object) -> object:
        result = original_load(*args)
        ctx = next(iter(raw.contexts.values()))
        ctx.last_error = primary_error if reference_channel == "primary" else "engine build failed"
        raw._emit_log(ctx, 0, primary_error)
        return result

    monkeypatch.setattr(lib, "aji_img_load", fail_with_build_log)
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    try:
        with pytest.raises(AjiError) as exc:
            mgr.load_model(
                model_path, backend_choice=BackendChoice.TENSORRT,
                cache_dir=str(cache_dir),
            )
        message = str(exc.value)
        assert primary_error in message
        if log_state == "present":
            assert "[E] Unsupported operator: BrokenOp" in message
        else:
            assert "libaji build log" not in message
            assert "Unsupported operator: BrokenOp" not in message
    finally:
        mgr.shutdown_all()


def test_build_log_tail_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_path = write_onnx_file(tmp_path / "LargeBuildLog.onnx")
    build_log = tmp_path / "large.engine.build.log"
    build_log.write_text(
        "old diagnostic must not appear\n" + "x" * 10000 + "\n"
        + "\n".join(f"compiler detail {i}" for i in range(100))
        + "\n[E] final compiler failure\n",
        encoding="utf-8",
    )
    lib, raw = make_fake_library(fail_first_load=True)
    original_load = lib.aji_img_load

    def fail_with_build_log(*args: object) -> object:
        result = original_load(*args)
        next(iter(raw.contexts.values())).last_error = f"build failed (see {build_log})"
        return result

    monkeypatch.setattr(lib, "aji_img_load", fail_with_build_log)
    mgr = RuntimeManager(library_loader=lambda _d: lib)
    try:
        with pytest.raises(AjiError) as exc:
            mgr.load_model(
                model_path, backend_choice=BackendChoice.TENSORRT,
                cache_dir=str(tmp_path),
            )
        message = str(exc.value)
        assert "[E] final compiler failure" in message
        assert "old diagnostic must not appear" not in message
        assert "compiler detail 0\n" not in message
        assert len(message) < 10000
        assert len(message.splitlines()) <= 36
    finally:
        mgr.shutdown_all()
