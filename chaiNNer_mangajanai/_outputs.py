from __future__ import annotations

import navi
from api import BaseOutput, OutputKind
from nodes.utils.format import format_channel_numbers

from ._runtime import MangaJaNaiModel


class MangaJaNaiModelOutput(BaseOutput):
    """Output for a loaded MangaJaNai model descriptor."""

    def __init__(
        self,
        model_type: navi.ExpressionJson | None = None,
        label: str = "Model",
        kind: OutputKind = "generic",
    ):
        effective_type = (
            model_type
            if model_type is not None
            else navi.named("OnnxModel", {"subType": navi.literal("MangaJaNai")})
        )
        super().__init__(
            effective_type,
            label,
            kind=kind,
            associated_type=MangaJaNaiModel,
        )

    def get_broadcast_data(self, value: MangaJaNaiModel) -> dict[str, list[str]]:
        tags: list[str] = [
            value.arch,
            format_channel_numbers(value.in_channels, value.out_channels),
        ]
        if value.precision != "unknown":
            tags.append(value.precision.upper())
        if value.opset > 0:
            tags.append(f"opset{value.opset}")
        tags.append(
            "Dynamic"
            if value.is_dynamic_spatial
            else f"Fixed {value.fixed_width}x{value.fixed_height}"
        )
        if value.total_params >= 100_000:
            tags.append(f"{value.total_params / 1_000_000:.1f}M")
        else:
            tags.append(f"{value.file_size_bytes / (1024 * 1024):.1f} MB")
        if value.native_arch_candidate:
            tags.append("Native Kernel")
        return {"tags": tags}

    def get_broadcast_type(self, value: MangaJaNaiModel):
        fields: dict[str, navi.ExpressionJson] = {
            "subType": navi.literal("MangaJaNai"),
            "arch": navi.literal(value.arch),
            "inputChannels": value.in_channels,
            "outputChannels": value.out_channels,
        }
        if value.scale is not None:
            fields["scaleWidth"] = value.scale
            fields["scaleHeight"] = value.scale
        return navi.named("OnnxModel", fields)
