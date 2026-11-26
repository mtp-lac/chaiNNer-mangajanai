from api import add_package
from logger import logger
from system import is_arm_mac

package_description = (
    "MangaJaNai integrates libaji (animejanai-inference) into chaiNNer to upscale "
    "manga and illustrations using TensorRT, TensorRT-RTX, DirectML, or Vulkan, "
    "including MangaJaNai's native custom CUDA kernels for models such as "
    "IllustrationJaNai_V3_detail (HAT-L 4x), DAT2, FDAT, ESRGAN, and SPAN."
)

install_hint = (
    "Place libaji binaries (aji.dll / libaji.so and its backend runtime files) "
    "in the configured libaji directory or set AJI_LIB_DIR."
)

package = add_package(
    __file__,
    id="chaiNNer_mangajanai",
    name="MangaJaNai",
    description=package_description,
    dependencies=[],
    icon="MdAutoAwesome",
    color="#E53E3E",
)

if not is_arm_mac:
    mangajanai_category = package.add_category(
        name="MangaJaNai",
        description=(
            "Nodes for running MangaJaNai / IllustrationJaNai ONNX models via "
            "libaji custom TensorRT/CUDA kernels and fallback backends."
        ),
        icon="MdAutoAwesome",
        color="#E53E3E",
        install_hint=install_hint,
    )
    logger.debug("Loaded package %s", package.name)
else:
    package.disabled = True
    package.disabled_reason = "MangaJaNai (libaji) is only supported on Windows and Linux."
    mangajanai_category = None  # type: ignore
