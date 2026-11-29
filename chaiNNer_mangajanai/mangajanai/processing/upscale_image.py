from __future__ import annotations

import numpy as np

from api import NodeContext
from nodes.groups import Condition, if_enum_group, if_group
from nodes.impl.upscale.convenient_upscale import convenient_upscale
from nodes.properties.inputs import BoolInput, ImageInput, NumberInput
from nodes.properties.outputs import ImageOutput

from ..._inputs import (
    MangaJaNaiBackendDropdown,
    MangaJaNaiKernelModeDropdown,
    MangaJaNaiModelInput,
    MangaJaNaiTilePresetDropdown,
)
from ..._runtime import (
    BackendChoice,
    KernelMode,
    MangaJaNaiModel,
    runtime_manager,
)
from ...settings import get_settings
from .. import processing_group

if processing_group is not None:

    @processing_group.register(
        schema_id="chainner:mangajanai:upscale_image",
        name="Upscale Image",
        description=(
            "Upscales an image using a MangaJaNai (libaji) ONNX model. "
            "Supports MangaJaNai's native custom CUDA kernels (such as HAT-L for "
            "IllustrationJaNai_V3_detail on RTX 30/40/50 GPUs) as well as "
            "TensorRT, TensorRT-RTX, DirectML, and Vulkan backends."
        ),
        icon="MdAutoAwesome",
        inputs=[
            ImageInput().with_id(1),
            MangaJaNaiModelInput().with_id(0),
            MangaJaNaiBackendDropdown(include_default=True)
            .with_id(3)
            .with_docs(
                "Select the libaji execution backend or use the MangaJaNai package setting."
            ),
            MangaJaNaiKernelModeDropdown(include_default=True)
            .with_id(4)
            .with_docs(
                "Auto lets libaji select native kernels or a backend engine and handle any "
                "required compilation or cache reuse. 'Native Kernels Only' checks that "
                "libaji activated native kernels after loading finishes."
            ),
            MangaJaNaiTilePresetDropdown()
            .with_id(5)
            .with_docs(
                "Tile size in input pixels. The configured dimensions are passed directly "
                "to libaji, which decides whether native kernels can use them (512 px default)."
            ),
            if_enum_group(5, -1)(
                NumberInput(
                    "Tile Width",
                    min=64,
                    max=4096,
                    step=16,
                    default=512,
                    unit="px",
                ).with_id(6),
                NumberInput(
                    "Tile Height",
                    min=64,
                    max=4096,
                    step=16,
                    default=512,
                    unit="px",
                ).with_id(7),
            ),
            NumberInput(
                "Overlap",
                min=0,
                max=512,
                step=16,
                default=128,
                unit="px",
            )
            .with_id(8)
            .with_docs(
                "Minimum input-pixel overlap between neighbouring tiles (0 uses libaji's "
                "default of 128 px). Values below 128 may show seams on screentone or "
                "detailed illustration textures."
            ),
            BoolInput("Even Tiles", default=False)
            .with_id(9)
            .with_docs(
                "Enables AJI_IMG_LOAD_EVEN_TILES: splits each image into the fewest even "
                "tiles (multiples of 16) up to the configured tile size."
            ),
            if_group(Condition.type(1, "Image { channels: 4 } "))(
                BoolInput("Separate Alpha", default=False)
                .with_id(2)
                .with_docs(
                    "Upscale the alpha channel separately from color instead of using "
                    "black/white background alpha recovery."
                )
            ),
        ],
        outputs=[
            ImageOutput(
                "Image",
                image_type="convenientUpscaleOnnx(Input0, Input1)",
            )
        ],
        limited_to_8bpc=True,
        node_context=True,
    )
    def upscale_image_node(
        context: NodeContext,
        img: np.ndarray,
        model: MangaJaNaiModel,
        backend: str,
        kernel_mode: str,
        tile_preset: int,
        custom_tile_w: int,
        custom_tile_h: int,
        overlap: int,
        even_tiles: bool,
        separate_alpha: bool,
    ) -> np.ndarray:
        settings = get_settings(context)
        context.add_cleanup(runtime_manager.trim_chain_cache, after="chain")

        eff_backend = BackendChoice(
            settings.backend if backend == "default" else backend
        )
        eff_kernel = KernelMode(
            settings.default_kernel_mode
            if kernel_mode == "default"
            else kernel_mode
        )
        tile_w = custom_tile_w if tile_preset == -1 else tile_preset
        tile_h = custom_tile_h if tile_preset == -1 else tile_preset

        try:
            session = runtime_manager.load_model(
                model,
                backend_choice=eff_backend,
                gpu_index=settings.gpu_index,
                kernel_mode=eff_kernel,
                tile_w=tile_w,
                tile_h=tile_h,
                overlap=overlap,
                even_tiles=even_tiles,
                cache_dir=settings.engine_cache,
                progress=context,
            )
            meta = session.metadata

            def _run_upscale(i: np.ndarray, p) -> np.ndarray:
                res = session.upscale_array(i, progress=p)
                # Host convenient_upscale.denoise_and_flatten_alpha reduces along axis=2
                if res.ndim == 2:
                    return res[:, :, np.newaxis]
                return res

            return convenient_upscale(
                img,
                meta.in_channels,
                meta.out_channels,
                _run_upscale,
                separate_alpha,
                progress=context,
            )
        except BaseException:
            runtime_manager.trim_chain_cache()
            raise
