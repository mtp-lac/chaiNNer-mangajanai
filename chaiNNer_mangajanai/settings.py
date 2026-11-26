from __future__ import annotations

import os
from dataclasses import dataclass

from api import CacheSetting, DropdownSetting, NodeContext, NumberSetting
from logger import logger

from . import package

if package is not None:
    package.add_setting(
        DropdownSetting(
            label="Default Backend",
            key="backend",
            description=(
                "Default inference backend for MangaJaNai (libaji). "
                "Auto tries TensorRT-RTX, TensorRT, DirectML, and Vulkan."
            ),
            options=[
                {"label": "Auto (Recommended)", "value": "auto"},
                {"label": "TensorRT-RTX", "value": "tensorrt_rtx"},
                {"label": "TensorRT", "value": "tensorrt"},
                {"label": "DirectML", "value": "directml"},
                {"label": "Vulkan", "value": "vulkan"},
            ],
            default="auto",
        )
    )

    package.add_setting(
        NumberSetting(
            label="GPU Index",
            key="gpu_index",
            description=(
                "Zero-based GPU index within the selected libaji backend "
                "(TensorRT, TensorRT-RTX, DirectML, or Vulkan)."
            ),
            min=0,
            max=15,
            default=0,
        )
    )

    package.add_setting(
        DropdownSetting(
            label="Default Kernel Mode",
            key="default_kernel_mode",
            description=(
                "Controls whether MangaJaNai uses its custom native CUDA kernels "
                "(e.g. HAT-L for IllustrationJaNai_V3_detail on RTX 30/40/50) or "
                "builds a standard TensorRT engine."
            ),
            options=[
                {"label": "Auto (Prefer Native Kernels)", "value": "auto"},
                {"label": "Native Kernels Only", "value": "native_only"},
                {"label": "TensorRT Engine Only", "value": "trt_engine_only"},
            ],
            default="auto",
        )
    )

    package.add_setting(
        CacheSetting(
            label="Engine & Timing Cache",
            key="engine_cache",
            description=(
                "Directory for cached TensorRT engines and timing caches. "
                "Leave disabled to reuse MangaJaNai's engine cache "
                "(%LOCALAPPDATA%\\the-database\\aji\\engines or "
                "MangaJaNaiConverterGui\\runtime\\engines) when present, "
                "or cache next to each ONNX model."
            ),
            directory="mangajanai_engine_cache",
        )
    )


@dataclass(frozen=True)
class MangaJaNaiSettings:
    backend: str
    gpu_index: int
    default_kernel_mode: str
    engine_cache: str | None


def get_settings(context: NodeContext) -> MangaJaNaiSettings:
    settings = context.settings

    engine_cache = settings.get_cache_location("engine_cache")
    if engine_cache and not os.path.exists(engine_cache):
        os.makedirs(engine_cache, exist_ok=True)
        logger.info("Created MangaJaNai engine cache at: %s", engine_cache)

    return MangaJaNaiSettings(
        backend=settings.get_str("backend", "auto"),
        gpu_index=settings.get_int("gpu_index", 0, parse_str=True),
        default_kernel_mode=settings.get_str("default_kernel_mode", "auto"),
        engine_cache=engine_cache,
    )
