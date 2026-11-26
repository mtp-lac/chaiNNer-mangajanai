"""Minimal ONNX protobuf builder for unit tests."""

from __future__ import annotations

from pathlib import Path


def _varint(val: int) -> bytes:
    if val < 0:
        val = (1 << 64) + val
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _tag(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _len_field(field: int, payload: bytes) -> bytes:
    return _tag(field, 2) + _varint(len(payload)) + payload


def _tensor_proto(name: str, dims: list[int], data_type: int, raw_bytes: bytes = b"") -> bytes:
    buf = bytearray()
    for d in dims:
        buf += _tag(1, 0) + _varint(d)
    buf += _tag(2, 0) + _varint(data_type)
    buf += _len_field(8, name.encode("utf-8"))
    if raw_bytes:
        buf += _len_field(9, raw_bytes)
    return bytes(buf)


def _value_info_nchw(name: str, channels: int | None, height: int | None, width: int | None) -> bytes:
    dim_msgs = []
    # batch = 1
    dim_msgs.append(_len_field(1, _tag(1, 0) + _varint(1)))
    for d, param in ((channels, "C"), (height, "H"), (width, "W")):
        if d is not None:
            dim_msgs.append(_len_field(1, _tag(1, 0) + _varint(d)))
        else:
            dim_msgs.append(_len_field(1, _len_field(2, param.encode("utf-8"))))
    shape_msg = b"".join(dim_msgs)
    tensor_type = _tag(1, 0) + _varint(1) + _len_field(2, shape_msg)
    type_proto = _len_field(1, tensor_type)
    return _len_field(1, name.encode("utf-8")) + _len_field(2, type_proto)


def _node_proto(
    op_type: str,
    attrs: dict[str, int] | None = None,
    inputs: list[str] | None = None,
    outputs: list[str] | None = None,
) -> bytes:
    buf = bytearray()
    for inp in (inputs or []):
        buf += _len_field(1, inp.encode("utf-8"))
    for out in (outputs or []):
        buf += _len_field(2, out.encode("utf-8"))
    buf += _len_field(4, op_type.encode("utf-8"))
    for attr_name, attr_val in (attrs or {}).items():
        attr_msg = _len_field(1, attr_name.encode("utf-8")) + _tag(3, 0) + _varint(attr_val)
        buf += _len_field(5, attr_msg)
    return bytes(buf)


def build_onnx_bytes(
    *,
    weights: list[tuple[str, list[int], int, bytes]] | None = None,
    in_channels: int | None = 3,
    height: int | None = None,
    width: int | None = None,
    out_channels: int | None = None,
    out_height: int | None = None,
    out_width: int | None = None,
    nodes: list[tuple[Any, ...]] | None = None,
    include_initializer_as_input: bool = False,
    opset: int | None = 18,
) -> bytes:
    """Build a valid minimal ONNX ModelProto with initializers, nodes, and NCHW I/O."""
    graph = bytearray()
    weight_specs = weights or [("w", [64, 3, 3, 3], 16, b"\x00" * 16)]

    for idx, node_spec in enumerate(nodes or []):
        if len(node_spec) == 2:
            op_type, attrs = node_spec
            inps = ["input" if idx == 0 else f"t{idx - 1}"]
            outs = ["output" if idx == len(nodes or []) - 1 else f"t{idx}"]
        else:
            op_type, attrs, inps, outs = node_spec
        graph += _len_field(1, _node_proto(op_type, attrs, inps, outs))

    if include_initializer_as_input:
        graph += _len_field(11, _value_info_nchw(weight_specs[0][0], 3, 3, 3))

    graph += _len_field(11, _value_info_nchw("input", in_channels, height, width))

    if out_channels is not None or out_height is not None or out_width is not None:
        graph += _len_field(
            12,
            _value_info_nchw(
                "output",
                out_channels if out_channels is not None else in_channels,
                out_height,
                out_width,
            ),
        )

    for name, dims, dtype, payload in weight_specs:
        graph += _len_field(5, _tensor_proto(name, dims, dtype, payload))

    model = bytearray(_len_field(7, bytes(graph)))
    if opset is not None:
        opset_msg = _len_field(1, b"") + _tag(2, 0) + _varint(opset)
        model += _len_field(8, opset_msg)
    return bytes(model)


def write_onnx_file(path: Path, **kwargs) -> Path:
    path.write_bytes(build_onnx_bytes(**kwargs))
    return path
