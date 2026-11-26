from __future__ import annotations

from nodes.properties.outputs import BoolOutput, NumberOutput, TextOutput

from ..._inputs import MangaJaNaiModelInput
from ..._runtime import MangaJaNaiModel
from .. import utility_group

_BYTES_PER_MIB = float(1024 * 1024)

if utility_group is not None:

    @utility_group.register(
        schema_id="chainner:mangajanai:get_model_info",
        name="Get Model Info",
        description=(
            "Inspects a loaded MangaJaNai ONNX model's scale (0 when unknown), "
            "channels, architecture, precision, opset, spatial shape mode, "
            "native custom-kernel eligibility, and file size."
        ),
        icon="MdInfo",
        inputs=[MangaJaNaiModelInput()],
        outputs=[
            NumberOutput("Scale", output_type="0 | Input0.scaleWidth").with_id(0),
            NumberOutput("Input Channels", output_type="Input0.inputChannels").with_id(1),
            NumberOutput("Output Channels", output_type="Input0.outputChannels").with_id(2),
            TextOutput("Architecture", output_type="Input0.arch").with_id(11),
            TextOutput("Precision").with_id(12),
            NumberOutput("Opset").with_id(13),
            BoolOutput("Dynamic Shape").with_id(14),
            BoolOutput("Native Kernel Candidate").with_id(15),
            NumberOutput("Model Size (MB)").with_id(16),
        ],
    )
    def get_model_info_node(
        model: MangaJaNaiModel,
    ) -> tuple[int, int, int, str, str, int, bool, bool, float]:
        size_mb = round(model.file_size_bytes / _BYTES_PER_MIB, 2)
        return (
            model.scale if model.scale is not None else 0,
            model.in_channels,
            model.out_channels,
            model.arch,
            model.precision,
            model.opset,
            model.is_dynamic_spatial,
            model.native_arch_candidate,
            size_mb,
        )
