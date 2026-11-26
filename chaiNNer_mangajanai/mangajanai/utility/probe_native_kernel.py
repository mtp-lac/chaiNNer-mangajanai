from __future__ import annotations

from pathlib import Path

from api import NodeContext
from nodes.properties.inputs import NumberInput, OnnxFileInput
from nodes.properties.outputs import BoolOutput, NumberOutput, TextOutput

from ..._inputs import MangaJaNaiBackendDropdown
from ..._runtime import BackendChoice, runtime_manager
from ...settings import get_settings
from .. import utility_group

_BYTES_PER_MIB = float(1024 * 1024)

if utility_group is not None:

    @utility_group.register(
        schema_id="chainner:mangajanai:probe_native_kernel",
        name="Probe Native Kernel",
        description=(
            "Checks whether an ONNX model (such as IllustrationJaNai_V3_detail HAT-L) "
            "lowers to MangaJaNai's native custom CUDA kernels at the given tile size "
            "without building a TensorRT engine, and reports estimated VRAM usage."
        ),
        icon="MdMemory",
        inputs=[
            OnnxFileInput(primary_input=True).with_id(0),
            MangaJaNaiBackendDropdown(include_default=True).with_id(1),
            NumberInput(
                "Tile Width",
                min=64,
                max=4096,
                step=16,
                default=512,
                unit="px",
            ).with_id(2),
            NumberInput(
                "Tile Height",
                min=64,
                max=4096,
                step=16,
                default=512,
                unit="px",
            ).with_id(3),
            NumberInput(
                "Overlap",
                min=0,
                max=512,
                step=16,
                default=128,
                unit="px",
            ).with_id(4),
        ],
        outputs=[
            BoolOutput("Native Kernel Supported"),
            TextOutput("Details"),
            TextOutput("Precision"),
            NumberOutput("VRAM Weights (MB)"),
            NumberOutput("VRAM Activations (MB)"),
            NumberOutput("Device Free VRAM (MB)"),
        ],
        side_effects=True,
        node_context=True,
    )
    def probe_native_kernel_node(
        context: NodeContext,
        path: Path,
        backend: str,
        tile_w: int,
        tile_h: int,
        overlap: int,
    ) -> tuple[bool, str, str, float, float, float]:
        settings = get_settings(context)
        eff_backend = BackendChoice(
            settings.backend if backend == "default" else backend
        )
        res = runtime_manager.probe_native_kernel(
            path,
            backend_choice=eff_backend,
            gpu_index=settings.gpu_index,
            tile_w=tile_w,
            tile_h=tile_h,
            overlap=overlap,
            cache_dir=settings.engine_cache,
        )

        details = res.reason
        if res.hint:
            details = f"{details} Hint: {res.hint}"

        if res.memory is not None:
            weights_mb = round(res.memory.model_weights / _BYTES_PER_MIB, 2)
            act_mb = round(res.memory.model_activations / _BYTES_PER_MIB, 2)
            free_mb = round(res.memory.device_free / _BYTES_PER_MIB, 2)
        else:
            weights_mb = 0.0
            act_mb = 0.0
            free_mb = 0.0

        return (
            res.supported,
            details,
            res.precision,
            weights_mb,
            act_mb,
            free_mb,
        )
