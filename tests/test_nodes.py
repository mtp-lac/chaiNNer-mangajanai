from __future__ import annotations

from pathlib import Path

import numpy as np

from api import NodeContext, registry
from chaiNNer_mangajanai._runtime import MangaJaNaiModel, runtime_manager
from tests.fake_aji import make_fake_library
from tests.onnx_builder import write_onnx_file


def test_package_discovery_and_node_checks() -> None:
    import chaiNNer_mangajanai  # noqa: F401

    pkg_parent = Path(__file__).resolve().parent.parent
    registry.load_nodes(pkg_parent)

    expected_schemas = {
        "chainner:mangajanai:load_model",
        "chainner:mangajanai:upscale_image",
        "chainner:mangajanai:get_model_info",
        "chainner:mangajanai:probe_native_kernel",
    }
    assert expected_schemas.issubset(set(registry.nodes.keys()))

    # Load Model has single file input (like PyTorch Load Model)
    load_node, _ = registry.nodes["chainner:mangajanai:load_model"]
    assert len(load_node.inputs) == 1
    assert load_node.outputs[0].label == "Model"

    # Upscale Image holds backend, kernel mode, tile, overlap, even_tiles, separate_alpha
    up_node, _ = registry.nodes["chainner:mangajanai:upscale_image"]
    assert len(up_node.inputs) == 10
    sep_alpha = [i for i in up_node.inputs if i.label == "Separate Alpha"][0]
    assert sep_alpha.id == 2

    info_node, _ = registry.nodes["chainner:mangajanai:get_model_info"]
    assert info_node.outputs[0].output_type == "0 | Input0.scaleWidth"
    assert [o.id for o in info_node.outputs] == [0, 1, 2, 11, 12, 13, 14, 15, 16]

    # Settings must NOT register libaji_dir as a CacheSetting (which renders as a cache toggle + Clear button)
    setting_keys = [s.key for s in chaiNNer_mangajanai.package.settings]
    assert "libaji_dir" not in setting_keys
    assert "engine_cache" in setting_keys


def test_end_to_end_pytorch_style_node_pipeline(tmp_path: Path) -> None:
    import chaiNNer_mangajanai  # noqa: F401
    from chaiNNer_mangajanai.mangajanai.io.load_model import load_model_node
    from chaiNNer_mangajanai.mangajanai.processing.upscale_image import upscale_image_node
    from chaiNNer_mangajanai.mangajanai.utility.get_model_info import get_model_info_node
    from chaiNNer_mangajanai.mangajanai.utility.probe_native_kernel import probe_native_kernel_node

    onnx_path = write_onnx_file(
        tmp_path / "4x_IllustrationJaNai_V3_detail.onnx",
        weights=[
            ("layers.0.ocab.weight", [180, 180, 3, 3], 16, b"\x00" * 128),
        ],
        in_channels=3,
        out_channels=3,
        height=None,
        width=None,
        nodes=[("DepthToSpace", {"blocksize": 4})],
        opset=18,
    )

    lib, raw = make_fake_library(
        native_supported_models={"4x_IllustrationJaNai_V3_detail"},
        scale=4,
    )
    runtime_manager._library_loader = lambda _d: lib

    ctx = NodeContext(
        settings_dict={
            "backend": "auto",
            "gpu_index": 0,
            "default_kernel_mode": "auto",
            "engine_cache": str(tmp_path / "cache"),
        }
    )

    # Probe Native Kernel utility works before upscaling
    supported, details, prec, w_mb, act_mb, free_mb = probe_native_kernel_node(
        ctx, onnx_path, "default", 512, 512, 128
    )
    assert supported is True
    assert prec == "bf16"
    assert w_mb == 128.0
    assert act_mb == 256.0
    assert free_mb > 0.0
    assert "native custom kernels" in details

    # Load Model requires only the path (no GPU context created yet)
    model, dirname, stem = load_model_node(onnx_path)
    assert isinstance(model, MangaJaNaiModel)
    assert dirname == tmp_path
    assert stem == "4x_IllustrationJaNai_V3_detail"
    assert len(raw.load_calls) == 0

    # Host stock OnnxModel interface compatibility (Save Model, Get Model Info, Optimize Model)
    assert model.sub_type == "MangaJaNai"
    assert model.bytes == onnx_path.read_bytes()
    assert model.info.opset == 18
    assert model.info.dtype == "bf16"
    assert model.info.scale_width == 4
    assert model.info.scale_height == 4

    # Broadcast Navi type & PyTorch-style info tags on Load Model output
    node_data, _ = registry.nodes["chainner:mangajanai:load_model"]
    out_prop = node_data.outputs[0]
    tags = out_prop.get_broadcast_data(model)["tags"]
    assert "HAT" in tags
    assert "RGB🠚RGB" in tags
    assert "BF16" in tags
    assert "opset18" in tags
    assert "Dynamic" in tags
    assert "Native Kernel" in tags

    btype = out_prop.get_broadcast_type(model)
    assert btype["fields"]["subType"]["value"] == "MangaJaNai"
    assert btype["fields"]["arch"]["value"] == "HAT"
    assert btype["fields"]["scaleWidth"] == 4

    # Get Model Info node consumes MangaJaNaiModel descriptor
    info = get_model_info_node(model)
    assert info[:8] == (4, 3, 3, "HAT", "bf16", 18, True, True)
    assert info[8] >= 0.0

    # Upscale Image node holds all model/inference configuration
    rgb_in = np.full((16, 20, 3), 0.5, dtype=np.float32)
    rgb_in.setflags(write=False)
    rgb_out = upscale_image_node(
        ctx,
        rgb_in,
        model,
        "default",
        "native_only",
        512,
        512,
        512,
        128,
        True,
        False,
    )
    assert rgb_out.shape == (64, 80, 3)
    assert len(raw.load_calls) == 1
    assert raw.load_calls[0]["even"] is True
    assert raw.load_calls[0]["tile_w"] == 512
    assert (runtime_manager.trim_chain_cache, "chain") in ctx.cleanups

    # 4-ch RGBA with Separate Alpha reuses cached session
    rgba_in = np.zeros((16, 20, 4), dtype=np.float32)
    rgba_in[:, :, :3] = 0.75
    rgba_in[:8, :, 3] = 1.0
    rgba_in[8:, :, 3] = 0.25
    rgba_in.setflags(write=False)
    rgba_out = upscale_image_node(
        ctx,
        rgba_in,
        model,
        "default",
        "native_only",
        512,
        512,
        512,
        128,
        True,
        True,
    )
    assert rgba_out.shape == (64, 80, 4)
    assert len(raw.load_calls) == 1
    assert np.allclose(rgba_out[:32, :, 3], 1.0, atol=1e-2)
    assert np.allclose(rgba_out[32:, :, 3], 0.25, atol=1e-2)


def test_one_channel_model_separate_alpha_rgba(tmp_path: Path) -> None:
    import chaiNNer_mangajanai  # noqa: F401
    from chaiNNer_mangajanai.mangajanai.io.load_model import load_model_node
    from chaiNNer_mangajanai.mangajanai.processing.upscale_image import upscale_image_node

    onnx_path = write_onnx_file(
        tmp_path / "2x_Manga1ch.onnx",
        weights=[("conv.weight", [64, 1, 3, 3], 16, b"\x00" * 64)],
        in_channels=1,
        out_channels=1,
        height=None,
        width=None,
    )
    lib, _ = make_fake_library(in_channels=1, out_channels=1, scale=2)
    runtime_manager._library_loader = lambda _d: lib
    ctx = NodeContext(settings_dict={"backend": "tensorrt", "gpu_index": 0})
    model, _, _ = load_model_node(onnx_path)

    rgba_in = np.zeros((8, 10, 4), dtype=np.float32)
    rgba_in[:, :, :3] = 0.5
    rgba_in[:4, :, 3] = 1.0
    rgba_in[4:, :, 3] = 0.2
    rgba_in.setflags(write=False)

    out = upscale_image_node(
        ctx,
        rgba_in,
        model,
        "default",
        "trt_engine_only",
        512,
        512,
        512,
        128,
        False,
        True,
    )
    assert out.shape == (16, 20, 4)
    assert np.allclose(out[:8, :, 3], 1.0, atol=1e-2)
    assert np.allclose(out[8:, :, 3], 0.2, atol=1e-2)
