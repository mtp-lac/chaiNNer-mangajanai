"""Minimal pure-Python ONNX protobuf inspector for MangaJaNai models.

Reads ``ModelProto -> GraphProto -> initializer / input / output / node`` without
requiring ``onnx`` or ``protobuf`` pip packages, seeking directly over weight
payloads so large models (300+ MB) inspect in milliseconds.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Literal

Precision = Literal["fp32", "fp16", "bf16", "unknown"]

# onnx.proto field numbers
_MODEL_GRAPH = 7
_MODEL_OPSET_IMPORT = 8
_OPSET_DOMAIN = 1
_OPSET_VERSION = 2

_GRAPH_NODE = 1
_GRAPH_INITIALIZER = 5
_GRAPH_INPUT = 11
_GRAPH_OUTPUT = 12

_NODE_INPUT = 1
_NODE_OUTPUT = 2
_NODE_OP_TYPE = 4
_NODE_ATTR = 5
_ATTR_NAME = 1
_ATTR_I = 3

_TENSOR_DIMS = 1
_TENSOR_DATA_TYPE = 2
_TENSOR_NAME = 8

_VALUE_INFO_NAME = 1
_VALUE_INFO_TYPE = 2
_TYPE_TENSOR = 1
_TYPE_ONEOF_OTHERS = (4, 5, 8, 9)  # sequence, map, sparse_tensor, optional
_TENSOR_TYPE_ELEM = 1
_TENSOR_TYPE_SHAPE = 2
_SHAPE_DIM = 1
_DIM_VALUE = 1
_DIM_PARAM = 2

# TensorProto.DataType
_FLOAT = 1
_FLOAT16 = 10
_BFLOAT16 = 16

# Protobuf wire types
_WIRE_VARINT = 0
_WIRE_I64 = 1
_WIRE_LEN = 2
_WIRE_SGROUP = 3
_WIRE_EGROUP = 4
_WIRE_I32 = 5

_MAX_DEPTH = 64
_MAX_VARINT_BYTES = 10
_MAX_FIELD_NUMBER = (1 << 29) - 1
_MAX_TENSOR_RANK = 32
_MAX_TENSOR_ELEMENTS = 1 << 34
_MAX_STRING_BYTES = 4096
_MAX_METADATA_BYTES = 4 * 1024 * 1024

_SCALE_FILENAME_RE = re.compile(r"(?:^|[_\-\s])(\d+)x(?:[_\-\s.]|$)", re.IGNORECASE)

_GRAPH_ARCH_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "HAT",
        re.compile(
            r"(?:^|[._\-\s/])(?:ocab|overlapping_cross_attn|overlap_attn|conv_block\.cab)(?:[._\-\s/\d]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "FDAT",
        re.compile(
            r"(?:^|[._\-\s/])(?:fdat|ffn\.smix|inter\.(?:cg|sg))(?:[._\-\s/\d]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "DAT",
        re.compile(
            r"(?:^|[._\-\s/])(?:before_rg|attn\.attns\.\d+\.pos\.pos1|spatial_attn|channel_attn)(?:[._\-\s/\d]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "SPAN",
        re.compile(
            r"(?:^|[._\-\s/])(?:span|c[123]_r\.eval_conv)(?:[._\-\s/\d]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "ESRGAN",
        re.compile(
            r"(?:^|[._\-\s/])(?:esrgan|rrdb|rdb)(?:[._\-\s/\d]|$)", re.IGNORECASE
        ),
    ),
    (
        "Compact",
        re.compile(r"(?:^|[._\-\s/])srvgg(?:[._\-\s/\d]|$)", re.IGNORECASE),
    ),
)

_FILENAME_ARCH_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "FDAT",
        re.compile(r"(?:^|[._\-\s/])fdat(?:[._\-\s/\d]|$)", re.IGNORECASE),
    ),
    (
        "HAT",
        re.compile(r"(?:^|[._\-\s/])hat(?:[._\-\s/\d]|$)", re.IGNORECASE),
    ),
    (
        "DAT",
        re.compile(r"(?:^|[._\-\s/])dat(?:[._\-\s/\d]|$)", re.IGNORECASE),
    ),
    (
        "ESRGAN",
        re.compile(r"(?:^|[._\-\s/])(?:esrgan|rrdb)(?:[._\-\s/\d]|$)", re.IGNORECASE),
    ),
    (
        "SPAN",
        re.compile(r"(?:^|[._\-\s/])span(?:[._\-\s/\d]|$)", re.IGNORECASE),
    ),
    (
        "Compact",
        re.compile(r"(?:^|[._\-\s/])(?:compact|srvgg)(?:[._\-\s/\d]|$)", re.IGNORECASE),
    ),
)


class OnnxInspectError(ValueError):
    """Raised when an ONNX protobuf is malformed or cannot be read."""


@dataclass(frozen=True)
class OnnxWeights:
    fp32: int = 0
    fp16: int = 0
    bf16: int = 0

    @property
    def total(self) -> int:
        return self.fp32 + self.fp16 + self.bf16

    @property
    def precision(self) -> Precision:
        counts: list[tuple[int, Precision]] = [
            (self.fp32, "fp32"),
            (self.fp16, "fp16"),
            (self.bf16, "bf16"),
        ]
        top_count = max(c for c, _ in counts)
        if top_count == 0:
            return "unknown"
        winners = [p for c, p in counts if c == top_count]
        if len(winners) != 1:
            return "unknown"
        return winners[0]


@dataclass(frozen=True)
class OnnxModelMetadata:
    weights: OnnxWeights
    precision: Precision
    in_channels: int | None
    is_dynamic_spatial: bool
    fixed_height: int | None
    fixed_width: int | None
    opset: int = 0
    out_channels: int | None = None
    scale: int | None = None
    arch: str = "ONNX"
    total_params: int = 0


@dataclass(frozen=True)
class _NodeEdge:
    op_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    blocksize: int | None


@dataclass
class _GraphAccum:
    fp32: int = 0
    fp16: int = 0
    bf16: int = 0
    initializer_names: set[str] = field(default_factory=set)
    inputs: list[tuple[str | None, list[int | None] | None]] = field(
        default_factory=list
    )
    outputs: list[tuple[str | None, list[int | None] | None]] = field(
        default_factory=list
    )
    op_types: set[str] = field(default_factory=set)
    nodes: list[_NodeEdge] = field(default_factory=list)


def _decode_signed_int64(raw: int) -> int:
    return raw - (1 << 64) if raw >= (1 << 63) else raw


class _PbReader:
    """Streaming protobuf reader enforcing enclosing message bounds and metadata budgets."""

    def __init__(self, stream: BinaryIO, file_len: int) -> None:
        self._s = stream
        self._len = file_len
        self.pos = 0
        self.metadata_bytes = 0

    def charge_metadata(self, n: int) -> None:
        self.metadata_bytes += n
        if self.metadata_bytes > _MAX_METADATA_BYTES:
            raise OnnxInspectError("ONNX metadata exceeds safety memory budget")

    def _read_exact(self, n: int, limit: int) -> bytes:
        bound = min(limit, self._len)
        if n < 0 or self.pos + n > bound:
            raise OnnxInspectError("Unexpected EOF while reading ONNX protobuf")
        data = self._s.read(n)
        if len(data) != n:
            raise OnnxInspectError("Short read while reading ONNX protobuf")
        self.pos += n
        return data

    def _read_byte(self, limit: int) -> int:
        return self._read_exact(1, limit)[0]

    def read_string(self, limit: int, label: str) -> str:
        str_end = self.len_end(limit)
        n = str_end - self.pos
        if n > _MAX_STRING_BYTES:
            raise OnnxInspectError(
                f"Protobuf string {label} ({n} bytes) exceeds limit {_MAX_STRING_BYTES}"
            )
        self.charge_metadata(n)
        raw = self._read_exact(n, str_end)
        _assert_exact_end(self, str_end, label)
        return raw.decode("utf-8", errors="replace")

    def read_varint(self, limit: int) -> int:
        value = 0
        shift = 0
        for idx in range(_MAX_VARINT_BYTES):
            b = self._read_byte(limit)
            if idx == _MAX_VARINT_BYTES - 1 and b > 0x01:
                raise OnnxInspectError("Malformed protobuf varint (exceeds 64 bits)")
            value |= (b & 0x7F) << shift
            if not (b & 0x80):
                return value
            shift += 7
        raise OnnxInspectError("Malformed protobuf varint (too many bytes)")

    def read_tag(self, limit: int) -> tuple[int, int]:
        raw = self.read_varint(limit)
        field_num = raw >> 3
        wire = raw & 0x7
        if field_num == 0 or field_num > _MAX_FIELD_NUMBER:
            raise OnnxInspectError(f"Malformed protobuf field number {field_num}")
        return field_num, wire

    def len_end(self, limit: int) -> int:
        length = self.read_varint(limit)
        end = self.pos + length
        if end > limit or end > self._len:
            raise OnnxInspectError("Protobuf length-delimited field exceeds bounds")
        return end

    def seek_to(self, pos: int, limit: int) -> None:
        bound = min(limit, self._len)
        if pos < 0 or pos > bound:
            raise OnnxInspectError("Protobuf seek out of bounds")
        self._s.seek(pos, os.SEEK_SET)
        self.pos = pos

    def skip(
        self, wire: int, limit: int, depth: int = 0, start_field: int = 0
    ) -> None:
        if depth > _MAX_DEPTH:
            raise OnnxInspectError("Protobuf nesting exceeds maximum depth")
        if wire == _WIRE_VARINT:
            self.read_varint(limit)
        elif wire == _WIRE_I64:
            self.seek_to(self.pos + 8, limit)
        elif wire == _WIRE_LEN:
            end = self.len_end(limit)
            self.seek_to(end, limit)
        elif wire == _WIRE_I32:
            self.seek_to(self.pos + 4, limit)
        elif wire == _WIRE_SGROUP:
            while self.pos < limit:
                end_field, w = self.read_tag(limit)
                if w == _WIRE_EGROUP:
                    if end_field != start_field:
                        raise OnnxInspectError(
                            f"Mismatched protobuf end-group tag {end_field} != {start_field}"
                        )
                    return
                self.skip(w, limit, depth + 1, end_field)
            raise OnnxInspectError("Unterminated protobuf group")
        elif wire == _WIRE_EGROUP:
            raise OnnxInspectError("Unexpected protobuf end-group tag")
        else:
            raise OnnxInspectError(f"Invalid protobuf wire type {wire}")


def _assert_exact_end(pb: _PbReader, end: int, label: str) -> None:
    if pb.pos != end:
        raise OnnxInspectError(f"Protobuf {label} boundary mismatch ({pb.pos} != {end})")


def _read_opset_import(pb: _PbReader, end: int, depth: int) -> tuple[str, int]:
    if depth > _MAX_DEPTH:
        raise OnnxInspectError("Protobuf nesting exceeds maximum depth")
    domain = ""
    version = 0
    while pb.pos < end:
        field_num, wire = pb.read_tag(end)
        if field_num == _OPSET_DOMAIN and wire == _WIRE_LEN:
            domain = pb.read_string(end, "opset domain")
        elif field_num == _OPSET_VERSION and wire == _WIRE_VARINT:
            version = _decode_signed_int64(pb.read_varint(end))
        else:
            pb.skip(wire, end, depth + 1, field_num)
    _assert_exact_end(pb, end, "OperatorSetIdProto")
    return domain, version


def _read_attribute(pb: _PbReader, end: int, depth: int) -> tuple[str | None, int | None]:
    if depth > _MAX_DEPTH:
        raise OnnxInspectError("Protobuf nesting exceeds maximum depth")
    name: str | None = None
    int_val: int | None = None
    while pb.pos < end:
        field_num, wire = pb.read_tag(end)
        if field_num == _ATTR_NAME and wire == _WIRE_LEN:
            name = pb.read_string(end, "AttributeProto.name")
        elif field_num == _ATTR_I and wire == _WIRE_VARINT:
            int_val = _decode_signed_int64(pb.read_varint(end))
        else:
            pb.skip(wire, end, depth + 1, field_num)
    _assert_exact_end(pb, end, "AttributeProto")
    return name, int_val


def _read_node(pb: _PbReader, end: int, depth: int) -> _NodeEdge:
    if depth > _MAX_DEPTH:
        raise OnnxInspectError("Protobuf nesting exceeds maximum depth")
    inputs: list[str] = []
    outputs: list[str] = []
    op_type = ""
    blocksize: int | None = None
    while pb.pos < end:
        field_num, wire = pb.read_tag(end)
        if field_num == _NODE_INPUT and wire == _WIRE_LEN:
            inputs.append(pb.read_string(end, "NodeProto.input"))
        elif field_num == _NODE_OUTPUT and wire == _WIRE_LEN:
            outputs.append(pb.read_string(end, "NodeProto.output"))
        elif field_num == _NODE_OP_TYPE and wire == _WIRE_LEN:
            op_type = pb.read_string(end, "NodeProto.op_type")
        elif field_num == _NODE_ATTR and wire == _WIRE_LEN:
            attr_end = pb.len_end(end)
            attr_name, attr_i = _read_attribute(pb, attr_end, depth + 1)
            if attr_name == "blocksize" and attr_i is not None:
                blocksize = attr_i
        else:
            pb.skip(wire, end, depth + 1, field_num)
    _assert_exact_end(pb, end, "NodeProto")
    return _NodeEdge(
        op_type=op_type,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        blocksize=blocksize,
    )


def _append_tensor_dim(dims: list[int], val: int) -> None:
    if len(dims) >= _MAX_TENSOR_RANK:
        raise OnnxInspectError(
            f"TensorProto rank exceeds maximum {_MAX_TENSOR_RANK}"
        )
    dims.append(val)


def _read_tensor(
    pb: _PbReader, end: int, depth: int
) -> tuple[str | None, int, int]:
    """Return ``(name, data_type, element_count)`` for a TensorProto."""
    if depth > _MAX_DEPTH:
        raise OnnxInspectError("Protobuf nesting exceeds maximum depth")

    dims: list[int] = []
    dtype = 0
    name: str | None = None

    while pb.pos < end:
        field_num, wire = pb.read_tag(end)
        if field_num == _TENSOR_DIMS and wire == _WIRE_VARINT:
            _append_tensor_dim(dims, _decode_signed_int64(pb.read_varint(end)))
        elif field_num == _TENSOR_DIMS and wire == _WIRE_LEN:
            packed_end = pb.len_end(end)
            while pb.pos < packed_end:
                _append_tensor_dim(
                    dims, _decode_signed_int64(pb.read_varint(packed_end))
                )
            _assert_exact_end(pb, packed_end, "packed TensorProto.dims")
        elif field_num == _TENSOR_DATA_TYPE and wire == _WIRE_VARINT:
            dtype = _decode_signed_int64(pb.read_varint(end))
        elif field_num == _TENSOR_NAME and wire == _WIRE_LEN:
            name = pb.read_string(end, "TensorProto.name")
        else:
            pb.skip(wire, end, depth + 1, field_num)

    _assert_exact_end(pb, end, "TensorProto")

    if dims:
        count = 1
        for d in dims:
            if d < 0:
                count = 0
                break
            if d > 0 and count > _MAX_TENSOR_ELEMENTS // d:
                raise OnnxInspectError("Initializer element count exceeds safety limit")
            count *= d
    else:
        count = 1 if dtype in (_FLOAT, _FLOAT16, _BFLOAT16) else 0

    return name, dtype, count


def _read_dimension(pb: _PbReader, end: int, depth: int) -> int | None:
    if depth > _MAX_DEPTH:
        raise OnnxInspectError("Protobuf nesting exceeds maximum depth")
    dim_val: int | None = None
    while pb.pos < end:
        field_num, wire = pb.read_tag(end)
        if field_num == _DIM_VALUE and wire == _WIRE_VARINT:
            dim_val = _decode_signed_int64(pb.read_varint(end))
        elif field_num == _DIM_PARAM and wire == _WIRE_LEN:
            pb.skip(wire, end, depth + 1, field_num)
            dim_val = None
        else:
            pb.skip(wire, end, depth + 1, field_num)
    _assert_exact_end(pb, end, "TensorShapeProto.Dimension")
    return dim_val


def _read_tensor_shape(
    pb: _PbReader, end: int, depth: int, dims: list[int | None]
) -> None:
    if depth > _MAX_DEPTH:
        raise OnnxInspectError("Protobuf nesting exceeds maximum depth")
    while pb.pos < end:
        field_num, wire = pb.read_tag(end)
        if field_num == _SHAPE_DIM and wire == _WIRE_LEN:
            if len(dims) >= _MAX_TENSOR_RANK:
                raise OnnxInspectError(
                    f"ValueInfo shape rank exceeds maximum {_MAX_TENSOR_RANK}"
                )
            dim_end = pb.len_end(end)
            dims.append(_read_dimension(pb, dim_end, depth + 1))
        else:
            pb.skip(wire, end, depth + 1, field_num)
    _assert_exact_end(pb, end, "TensorShapeProto")


def _read_type_tensor(
    pb: _PbReader, end: int, depth: int, shape: list[int | None] | None
) -> list[int | None] | None:
    if depth > _MAX_DEPTH:
        raise OnnxInspectError("Protobuf nesting exceeds maximum depth")
    while pb.pos < end:
        field_num, wire = pb.read_tag(end)
        if field_num == _TENSOR_TYPE_SHAPE and wire == _WIRE_LEN:
            shape_end = pb.len_end(end)
            if shape is None:
                shape = []
            _read_tensor_shape(pb, shape_end, depth + 1, shape)
        elif field_num == _TENSOR_TYPE_ELEM and wire == _WIRE_VARINT:
            pb.read_varint(end)
        else:
            pb.skip(wire, end, depth + 1, field_num)
    _assert_exact_end(pb, end, "TypeProto.Tensor")
    return shape


def _read_type_proto(
    pb: _PbReader,
    end: int,
    depth: int,
    shape: list[int | None] | None,
    active_oneof: int | None,
) -> tuple[list[int | None] | None, int | None]:
    if depth > _MAX_DEPTH:
        raise OnnxInspectError("Protobuf nesting exceeds maximum depth")
    while pb.pos < end:
        field_num, wire = pb.read_tag(end)
        if field_num == _TYPE_TENSOR and wire == _WIRE_LEN:
            if active_oneof is not None and active_oneof != _TYPE_TENSOR:
                shape = None
            active_oneof = _TYPE_TENSOR
            tensor_end = pb.len_end(end)
            shape = _read_type_tensor(pb, tensor_end, depth + 1, shape)
        elif field_num in _TYPE_ONEOF_OTHERS:
            active_oneof = field_num
            shape = None
            pb.skip(wire, end, depth + 1, field_num)
        else:
            pb.skip(wire, end, depth + 1, field_num)
    _assert_exact_end(pb, end, "TypeProto")
    return shape, active_oneof


def _read_value_info(
    pb: _PbReader, end: int, depth: int
) -> tuple[str | None, list[int | None] | None]:
    if depth > _MAX_DEPTH:
        raise OnnxInspectError("Protobuf nesting exceeds maximum depth")
    name: str | None = None
    shape: list[int | None] | None = None
    active_oneof: int | None = None
    while pb.pos < end:
        field_num, wire = pb.read_tag(end)
        if field_num == _VALUE_INFO_NAME and wire == _WIRE_LEN:
            name = pb.read_string(end, "ValueInfoProto.name")
        elif field_num == _VALUE_INFO_TYPE and wire == _WIRE_LEN:
            type_end = pb.len_end(end)
            shape, active_oneof = _read_type_proto(
                pb, type_end, depth + 1, shape, active_oneof
            )
        else:
            pb.skip(wire, end, depth + 1, field_num)
    _assert_exact_end(pb, end, "ValueInfoProto")
    return name, shape


def _read_graph(pb: _PbReader, end: int, acc: _GraphAccum) -> None:
    while pb.pos < end:
        field_num, wire = pb.read_tag(end)
        if field_num == _GRAPH_NODE and wire == _WIRE_LEN:
            node_end = pb.len_end(end)
            edge = _read_node(pb, node_end, depth=1)
            if edge.op_type:
                acc.op_types.add(edge.op_type)
            pb.charge_metadata(32)
            acc.nodes.append(edge)
        elif field_num == _GRAPH_INITIALIZER and wire == _WIRE_LEN:
            tensor_end = pb.len_end(end)
            t_name, dtype, count = _read_tensor(pb, tensor_end, depth=1)
            if t_name is not None:
                acc.initializer_names.add(t_name)
            if dtype == _FLOAT:
                acc.fp32 += count
            elif dtype == _FLOAT16:
                acc.fp16 += count
            elif dtype == _BFLOAT16:
                acc.bf16 += count
        elif field_num == _GRAPH_INPUT and wire == _WIRE_LEN:
            vi_end = pb.len_end(end)
            acc.inputs.append(_read_value_info(pb, vi_end, depth=1))
        elif field_num == _GRAPH_OUTPUT and wire == _WIRE_LEN:
            vo_end = pb.len_end(end)
            acc.outputs.append(_read_value_info(pb, vo_end, depth=1))
        else:
            pb.skip(wire, end, depth=1, start_field=field_num)

    _assert_exact_end(pb, end, "GraphProto")


def detect_architecture(
    initializer_names: set[str],
    op_types: set[str],
    filename_hint: str | None = None,
) -> str:
    """Identify the MangaJaNai/Spandrel architecture from graph initializers, then filename."""
    for arch_name, pattern in _GRAPH_ARCH_RULES:
        for init_name in initializer_names:
            if init_name and pattern.search(init_name):
                return arch_name

    stem = Path(filename_hint).stem if filename_hint else ""
    if stem:
        for arch_name, pattern in _FILENAME_ARCH_RULES:
            if pattern.search(stem):
                return arch_name

    return "ONNX"


_UNKNOWN_SCALE_OPS = frozenset({"Resize", "Upsample", "ConvTranspose"})


def _infer_connected_d2s_scale(
    nodes: list[_NodeEdge],
    input_name: str | None,
    output_name: str | None,
) -> int | None:
    """Trace connected paths from ``output_name`` back to ``input_name`` for DepthToSpace scale."""
    if not input_name or not output_name or not nodes:
        return None

    producer_by_tensor: dict[str, _NodeEdge] = {}
    for edge in nodes:
        for out_t in edge.outputs:
            if out_t:
                producer_by_tensor[out_t] = edge

    if output_name not in producer_by_tensor:
        return None

    memo: dict[str, set[int]] = {}
    visiting: set[str] = set()

    def _trace(tensor_name: str) -> set[int]:
        if tensor_name == input_name:
            return {1}
        if tensor_name in memo:
            return memo[tensor_name]
        if tensor_name in visiting:
            return set()
        edge = producer_by_tensor.get(tensor_name)
        if edge is None or edge.op_type in _UNKNOWN_SCALE_OPS:
            return set()

        visiting.add(tensor_name)
        upstream: set[int] = set()
        for inp in edge.inputs:
            if inp:
                upstream.update(_trace(inp))
        visiting.remove(tensor_name)

        if not upstream:
            memo[tensor_name] = set()
            return set()

        factor = 1
        if edge.op_type == "DepthToSpace":
            if edge.blocksize is None or edge.blocksize <= 0:
                memo[tensor_name] = set()
                return set()
            factor = edge.blocksize

        result: set[int] = set()
        for s in upstream:
            prod = s * factor
            if 1 <= prod <= 32:
                result.add(prod)
        memo[tensor_name] = result
        return result

    scales = _trace(output_name)
    if len(scales) != 1:
        return None
    val = next(iter(scales))
    return val if 2 <= val <= 32 else None


def _infer_scale(
    in_h: int | None,
    in_w: int | None,
    out_h: int | None,
    out_w: int | None,
    nodes: list[_NodeEdge],
    in_name: str | None,
    out_name: str | None,
    filename_hint: str | None,
) -> int | None:
    h_ratio: int | None = None
    w_ratio: int | None = None

    if isinstance(in_h, int) and in_h > 0 and isinstance(out_h, int) and out_h > 0:
        if out_h % in_h != 0:
            return None
        h_ratio = out_h // in_h

    if isinstance(in_w, int) and in_w > 0 and isinstance(out_w, int) and out_w > 0:
        if out_w % in_w != 0:
            return None
        w_ratio = out_w // in_w

    if h_ratio is not None and w_ratio is not None:
        return h_ratio if h_ratio == w_ratio else None

    known_axis_ratio = h_ratio if h_ratio is not None else w_ratio

    candidate = _infer_connected_d2s_scale(nodes, in_name, out_name)
    if candidate is None and filename_hint:
        m = _SCALE_FILENAME_RE.search(filename_hint)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 32:
                candidate = val

    if known_axis_ratio is not None:
        if candidate is not None and candidate != known_axis_ratio:
            return None
        return known_axis_ratio

    return candidate


def _finalize_graph_metadata(
    acc: _GraphAccum, opset: int, filename_hint: str | None = None
) -> OnnxModelMetadata:
    real_inputs = [
        (name, shape)
        for name, shape in acc.inputs
        if shape is not None and (name is None or name not in acc.initializer_names)
    ]
    if not real_inputs:
        real_inputs = [(name, shape) for name, shape in acc.inputs if shape is not None]

    in_name: str | None = None
    in_channels: int | None = None
    is_dynamic_spatial = True
    fixed_height: int | None = None
    fixed_width: int | None = None

    for name, shape in real_inputs:
        if len(shape) == 4:
            in_name = name
            ch = shape[1]
            h = shape[2]
            w = shape[3]
            if isinstance(ch, int) and ch > 0:
                in_channels = ch
            if isinstance(h, int) and h > 0 and isinstance(w, int) and w > 0:
                is_dynamic_spatial = False
                fixed_height = h
                fixed_width = w
            else:
                is_dynamic_spatial = True
                fixed_height = h if isinstance(h, int) and h > 0 else None
                fixed_width = w if isinstance(w, int) and w > 0 else None
            break

    out_name: str | None = None
    out_channels: int | None = None
    out_h: int | None = None
    out_w: int | None = None
    for name, shape in acc.outputs:
        if shape is not None and len(shape) == 4:
            out_name = name
            ch = shape[1]
            if isinstance(ch, int) and ch > 0:
                out_channels = ch
            out_h = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else None
            out_w = shape[3] if isinstance(shape[3], int) and shape[3] > 0 else None
            break

    scale = _infer_scale(
        fixed_height,
        fixed_width,
        out_h,
        out_w,
        acc.nodes,
        in_name,
        out_name,
        filename_hint,
    )
    arch = detect_architecture(acc.initializer_names, acc.op_types, filename_hint)
    weights = OnnxWeights(fp32=acc.fp32, fp16=acc.fp16, bf16=acc.bf16)

    return OnnxModelMetadata(
        weights=weights,
        precision=weights.precision,
        in_channels=in_channels,
        is_dynamic_spatial=is_dynamic_spatial,
        fixed_height=fixed_height,
        fixed_width=fixed_width,
        opset=opset,
        out_channels=out_channels,
        scale=scale,
        arch=arch,
        total_params=weights.total,
    )


def inspect_onnx_stream(
    stream: BinaryIO, *, filename_hint: str | None = None
) -> OnnxModelMetadata:
    """Inspect an open seekable ONNX binary stream."""
    stream.seek(0, os.SEEK_END)
    file_len = stream.tell()
    stream.seek(0, os.SEEK_SET)
    pb = _PbReader(stream, file_len)

    acc: _GraphAccum | None = None
    primary_opset = 0
    fallback_opset = 0

    while pb.pos < file_len:
        field_num, wire = pb.read_tag(file_len)
        if field_num == _MODEL_GRAPH and wire == _WIRE_LEN:
            graph_end = pb.len_end(file_len)
            if acc is None:
                acc = _GraphAccum()
            _read_graph(pb, graph_end, acc)
        elif field_num == _MODEL_OPSET_IMPORT and wire == _WIRE_LEN:
            opset_end = pb.len_end(file_len)
            domain, version = _read_opset_import(pb, opset_end, depth=1)
            if domain in ("", "ai.onnx") and version > primary_opset:
                primary_opset = version
            if version > fallback_opset:
                fallback_opset = version
        else:
            pb.skip(wire, file_len, depth=0, start_field=field_num)

    _assert_exact_end(pb, file_len, "ModelProto")

    if acc is None:
        raise OnnxInspectError("ONNX ModelProto contains no GraphProto")

    opset = primary_opset if primary_opset > 0 else fallback_opset
    return _finalize_graph_metadata(acc, opset, filename_hint=filename_hint)


def inspect_onnx_file(path: str | Path) -> OnnxModelMetadata:
    """Inspect an ONNX file on disk."""
    p = Path(path)
    with open(p, "rb") as f:
        return inspect_onnx_stream(f, filename_hint=p.name)


def precision_hint(
    backend: str,
    compute_capability: tuple[int, int] | None,
    gpu_name: str,
    precision: Precision,
) -> str | None:
    """Return a performance/compatibility hint for the precision/GPU pair, or None."""
    if backend in ("directml", "vulkan"):
        if precision == "fp32":
            return f"fp32 model on {gpu_name}: an fp16 export typically runs faster on {backend}."
        if precision == "bf16":
            return f"{backend} cannot run bf16 models; use an fp16 or fp32 export."
        return None

    # CUDA backends: tensorrt / tensorrt_rtx
    if compute_capability is None:
        return None

    major, _ = compute_capability
    if precision == "fp32":
        if major >= 8:
            return (
                f"fp32 model on {gpu_name}: a bf16 or fp16 export typically runs "
                "about 1.5-2x faster."
            )
        return f"fp32 model on {gpu_name}: an fp16 export typically runs about 2x faster."

    if precision == "bf16" and major < 8:
        return f"{gpu_name} has no bf16 support; use an fp16 or fp32 export."

    return None
