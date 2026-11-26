from __future__ import annotations

from pathlib import Path

import pytest

from chaiNNer_mangajanai._onnx_inspect import (
    _MAX_STRING_BYTES,
    OnnxInspectError,
    inspect_onnx_file,
    precision_hint,
)
from tests.onnx_builder import _len_field, _tag, _value_info_nchw, _varint, write_onnx_file


def test_inspect_bf16_dynamic_hat_model(tmp_path: Path) -> None:
    model_path = write_onnx_file(
        tmp_path / "IllustrationJaNai_V3_detail.onnx",
        weights=[
            ("conv_after_body.weight", [180, 180, 3, 3], 16, b"\x00" * 1024),
            ("layers.0.ocab.relative_position_bias", [180], 1, b"\x00" * 64),
        ],
        in_channels=3,
        out_channels=3,
        height=None,
        width=None,
        nodes=[("DepthToSpace", {"blocksize": 2}), ("DepthToSpace", {"blocksize": 2})],
        opset=20,
    )
    meta = inspect_onnx_file(model_path)
    assert meta.precision == "bf16"
    assert meta.weights.bf16 == 180 * 180 * 3 * 3
    assert meta.weights.fp32 == 180
    assert meta.in_channels == 3
    assert meta.out_channels == 3
    assert meta.scale == 4
    assert meta.arch == "HAT"
    assert meta.total_params == 180 * 180 * 3 * 3 + 180
    assert meta.is_dynamic_spatial is True
    assert meta.fixed_height is None
    assert meta.fixed_width is None
    assert meta.opset == 20


def test_inspect_fixed_output_scale_and_filename_fallback(tmp_path: Path) -> None:
    fixed = write_onnx_file(
        tmp_path / "generic_model.onnx",
        weights=[("conv1.weight", [64, 3, 3, 3], 10, b"\x00" * 64)],
        in_channels=3,
        height=64,
        width=64,
        out_channels=3,
        out_height=256,
        out_width=256,
    )
    meta_fixed = inspect_onnx_file(fixed)
    assert meta_fixed.scale == 4
    assert meta_fixed.arch == "ONNX"

    named = write_onnx_file(
        tmp_path / "4x_IllustrationJaNai_V3detail_HAT_L.onnx",
        weights=[("w", [64, 3, 3, 3], 16, b"")],
        in_channels=3,
    )
    meta_named = inspect_onnx_file(named)
    assert meta_named.scale == 4
    assert meta_named.arch == "HAT"

    pack_only = write_onnx_file(
        tmp_path / "4x_IllustrationJaNai_V3detail.onnx",
        weights=[("w", [64, 3, 3, 3], 16, b"")],
        in_channels=3,
    )
    meta_pack_only = inspect_onnx_file(pack_only)
    assert meta_pack_only.scale == 4
    assert meta_pack_only.arch == "ONNX"


def test_inspect_fp16_fixed_shape_and_initializer_filtering(tmp_path: Path) -> None:
    model_path = write_onnx_file(
        tmp_path / "fixed_fp16.onnx",
        weights=[("conv1.weight", [64, 3, 3, 3], 10, b"\x00" * 64)],
        in_channels=3,
        height=256,
        width=256,
        include_initializer_as_input=True,
    )
    meta = inspect_onnx_file(model_path)
    assert meta.precision == "fp16"
    assert meta.is_dynamic_spatial is False
    assert meta.fixed_height == 256
    assert meta.fixed_width == 256
    assert meta.in_channels == 3


def test_inspect_malformed_and_nested_boundary_onnx_raises(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.onnx"
    bad.write_bytes(b"\x08\x96\x01")  # no GraphProto
    with pytest.raises(OnnxInspectError):
        inspect_onnx_file(bad)

    truncated = tmp_path / "truncated.onnx"
    truncated.write_bytes(b"\x3a\x7f")
    with pytest.raises(OnnxInspectError):
        inspect_onnx_file(truncated)

    # Nested boundary crossing: Graph(len=3) -> Tensor(len=1) -> dtype tag 0x10 with varint outside Tensor/Graph
    crossed = tmp_path / "crossed.onnx"
    crossed.write_bytes(bytes.fromhex("3a 03 2a 01 10 01"))
    with pytest.raises(OnnxInspectError):
        inspect_onnx_file(crossed)

    # Varint >64 bits (10th byte > 0x01)
    overflow = tmp_path / "overflow.onnx"
    overflow.write_bytes(b"\x3a\x0d\x2a\x0b\x08" + b"\x80" * 9 + b"\x02")
    with pytest.raises(OnnxInspectError, match="exceeds 64 bits"):
        inspect_onnx_file(overflow)

    # Packed dims truncated mid-varint inside packed field
    packed_trunc = tmp_path / "packed_trunc.onnx"
    packed_trunc.write_bytes(b"\x3a\x05\x2a\x03\x0a\x01\x80")
    with pytest.raises(OnnxInspectError):
        inspect_onnx_file(packed_trunc)

    # Mismatched end-group tag (start group field 1 = 0x0b, end group field 2 = 0x14)
    bad_group = tmp_path / "bad_group.onnx"
    valid = build_onnx_bytes_for_test()
    bad_group.write_bytes(valid + b"\x0b\x14")
    with pytest.raises(OnnxInspectError, match="Mismatched protobuf end-group"):
        inspect_onnx_file(bad_group)

    # Field number > 2^29 - 1
    bad_field = tmp_path / "bad_field.onnx"
    # field = 1 << 29, wire = 0 -> varint = (1 << 32)
    bad_field.write_bytes(b"\x80\x80\x80\x80\x10\x00")
    with pytest.raises(OnnxInspectError, match="field number"):
        inspect_onnx_file(bad_field)


def build_onnx_bytes_for_test() -> bytes:
    from tests.onnx_builder import build_onnx_bytes

    return build_onnx_bytes(weights=[("w", [64, 3, 3, 3], 10, b"")], height=256, width=256)


def test_repeated_singular_graph_merges_instead_of_overwriting(tmp_path: Path) -> None:
    p = tmp_path / "merged_graph.onnx"
    base = build_onnx_bytes_for_test()
    # Append empty singular ModelProto.graph (3a 00); metadata must remain fp16 fixed 256x256
    p.write_bytes(base + bytes.fromhex("3a 00"))
    meta = inspect_onnx_file(p)
    assert meta.precision == "fp16"
    assert meta.is_dynamic_spatial is False
    assert meta.fixed_height == 256
    assert meta.fixed_width == 256


def test_negative_signed_initializer_dim_ignored(tmp_path: Path) -> None:
    # Negative dimension (-1) in TensorProto.dims must decode as <0 and yield 0 elements
    model_path = write_onnx_file(
        tmp_path / "neg_dim.onnx",
        weights=[("bad", [-1, 3], 16, b"")],
        in_channels=3,
    )
    meta = inspect_onnx_file(model_path)
    assert meta.weights.bf16 == 0
    assert meta.precision == "unknown"


def test_excessive_rank_and_element_count_rejected(tmp_path: Path) -> None:
    from tests.onnx_builder import build_onnx_bytes

    high_rank = tmp_path / "high_rank.onnx"
    high_rank.write_bytes(
        build_onnx_bytes(weights=[("w", [1] * 33, 1, b"")])
    )
    with pytest.raises(OnnxInspectError, match="rank"):
        inspect_onnx_file(high_rank)

    huge_elems = tmp_path / "huge_elems.onnx"
    huge_elems.write_bytes(
        build_onnx_bytes(weights=[("w", [(1 << 30), (1 << 30)], 1, b"")])
    )
    with pytest.raises(OnnxInspectError, match="element count"):
        inspect_onnx_file(huge_elems)

    # Oversized ValueInfo rank (>32)
    high_vi_rank = tmp_path / "high_vi_rank.onnx"
    dims_33 = b"".join(_len_field(1, _tag(1, 0) + _varint(2)) for _ in range(33))
    tensor_t = _tag(1, 0) + _varint(1) + _len_field(2, dims_33)
    vi = _len_field(1, b"input") + _len_field(2, _len_field(1, tensor_t))
    high_vi_rank.write_bytes(_len_field(7, _len_field(11, vi)))
    with pytest.raises(OnnxInspectError, match="ValueInfo shape rank"):
        inspect_onnx_file(high_vi_rank)

    # Oversized string exceeding _MAX_STRING_BYTES rejected before reading
    big_str = tmp_path / "big_str.onnx"
    big_name = b"a" * (_MAX_STRING_BYTES + 1)
    big_vi = _len_field(1, big_name)
    big_str.write_bytes(_len_field(7, _len_field(11, big_vi)))
    with pytest.raises(OnnxInspectError, match="exceeds limit"):
        inspect_onnx_file(big_str)


def test_parallel_d2s_branches_conflicting_ratios_oneof_switch_and_arch_tokens(
    tmp_path: Path,
) -> None:
    # Parallel 2x DepthToSpace branches into Add -> 2x (NOT 4x!)
    parallel = write_onnx_file(
        tmp_path / "parallel.onnx",
        in_channels=3,
        out_channels=3,
        nodes=[
            ("DepthToSpace", {"blocksize": 2}, ["input"], ["b1"]),
            ("DepthToSpace", {"blocksize": 2}, ["input"], ["b2"]),
            ("Add", None, ["b1", "b2"], ["output"]),
        ],
    )
    assert inspect_onnx_file(parallel).scale == 2

    # Conflicting anisotropic ratios (64x64 -> 128x256) must NOT fall through to filename "4x_"
    anisotropic = write_onnx_file(
        tmp_path / "4x_generic.onnx",
        in_channels=3,
        height=64,
        width=64,
        out_channels=3,
        out_height=128,
        out_width=256,
    )
    assert inspect_onnx_file(anisotropic).scale is None

    # TypeProto oneof switch: tensor[1,9,64,64] -> sequence_type (field 4) -> tensor[1,3,128,128]
    t1 = _len_field(1, _tag(1, 0) + _varint(1) + _len_field(2, b"".join(_len_field(1, _tag(1, 0) + _varint(v)) for v in (1, 9, 64, 64))))
    seq = _len_field(4, b"")
    t2 = _len_field(1, _tag(1, 0) + _varint(1) + _len_field(2, b"".join(_len_field(1, _tag(1, 0) + _varint(v)) for v in (1, 3, 128, 128))))
    vi_oneof = _len_field(1, b"input") + _len_field(2, t1 + seq + t2)
    oneof_file = tmp_path / "oneof.onnx"
    oneof_file.write_bytes(_len_field(7, _len_field(11, vi_oneof)))
    meta_oneof = inspect_onnx_file(oneof_file)
    assert meta_oneof.in_channels == 3
    assert meta_oneof.fixed_height == 128
    assert meta_oneof.fixed_width == 128

    # Ordinary filename "update.onnx" must NOT misclassify as DAT ("dat" inside "update")
    update_file = write_onnx_file(
        tmp_path / "update.onnx",
        weights=[("conv.weight", [64, 3, 3, 3], 16, b"")],
    )
    assert inspect_onnx_file(update_file).arch == "ONNX"


def test_detect_architecture_graph_signatures_and_v3detail_pack(tmp_path: Path) -> None:
    # Pack name IllustrationJaNai_V3detail must NOT force HAT for FDAT/DAT2/SPAN models
    cases = [
        (
            "4x_IllustrationJaNai_V3detail_FDAT_M_40k.onnx",
            [("groups.0.blocks.0.ffn.smix.weight", [64, 3, 3, 3], 16, b"")],
            "FDAT",
        ),
        (
            "2x_IllustrationJaNai_V3detail_SPAN_S_40k.onnx",
            [("block_1.c1_r.eval_conv.weight", [48, 48, 3, 3], 10, b"")],
            "SPAN",
        ),
        (
            "4x_IllustrationJaNai_V3detail_DAT2_28k.onnx",
            [("before_RG.1.weight", [180], 16, b"")],
            "DAT",
        ),
        (
            "4x_IllustrationJaNai_V3detail_HAT_L_28k.onnx",
            [("layers.0.residual_group.blocks.0.conv_block.cab.0.weight", [180, 180, 3, 3], 16, b"")],
            "HAT",
        ),
    ]
    for idx, (filename, weights, expected_arch) in enumerate(cases):
        # With full pack filename
        with_pack = write_onnx_file(tmp_path / filename, weights=weights, in_channels=3)
        assert inspect_onnx_file(with_pack).arch == expected_arch

        # Even when renamed to a generic filename, graph initializers still identify the arch
        renamed = write_onnx_file(tmp_path / f"generic_{idx}.onnx", weights=weights, in_channels=3)
        assert inspect_onnx_file(renamed).arch == expected_arch

        # Graph signature takes precedence over a conflicting filename hint
        misnamed = write_onnx_file(tmp_path / f"misnamed_hat_{idx}.onnx", weights=weights, in_channels=3)
        assert inspect_onnx_file(misnamed).arch == expected_arch


def test_precision_hints() -> None:
    assert "bf16" in (precision_hint("tensorrt_rtx", (8, 9), "RTX 4090", "fp32") or "")
    assert precision_hint("tensorrt_rtx", (8, 9), "RTX 4090", "bf16") is None
    assert "no bf16 support" in (precision_hint("tensorrt", (7, 5), "RTX 2080", "bf16") or "")
    assert "cannot run bf16" in (precision_hint("directml", None, "RX 7900", "bf16") or "")
