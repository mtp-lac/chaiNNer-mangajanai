# chaiNNer MangaJaNai (`libaji`) Custom Node Package

A custom [chaiNNer](https://github.com/chaiNNer-org/chaiNNer) package (`chaiNNer_mangajanai`) that integrates the **MangaJaNai / AnimeJaNai inference engine (`libaji`)** from [`the-database/animejanai-inference`](https://github.com/the-database/animejanai-inference) via its stable still-image C ABI (`include/aji_image.h` v1).

## Features

- **PyTorch-Style Node Layout**:
  - **Load Model** simply loads and inspects the `.onnx` file and displays model metadata pills on the `Model` output (`arch`, channels, precision, opset, shape mode, parameter count, `Native Kernel` eligibility) alongside `Directory` and `Name`.
  - **Upscale Image** holds all execution configuration (`Backend`, `Kernel Mode`, `Tile Size` / custom `Tile Width` & `Tile Height`, `Overlap`, `Even Tiles`, `Separate Alpha`).
- **Native Custom CUDA / TensorRT Kernels (`src/native/*`)**:
  - Automatically lowers supported 3-channel dynamic-shape ONNX models — including **`IllustrationJaNai_V3_detail` (HAT-L 4x bf16)**, DAT / DAT2, FDAT, ESRGAN, SPAN, SPANF3, and Compact — directly onto MangaJaNai's fused Tensor Core CUDA kernels (`tfm` + `gconv`) on NVIDIA Ampere / Ada / Blackwell GPUs (SM 8.0+).
  - `libaji` owns kernel selection, compilation, and cache reuse. The node passes load options to the library and waits for its result; the optional **Probe Native Kernel** diagnostic does not gate execution. **Kernel Mode** selects `Auto`, `Native Kernels Only` (checked after loading), or `TensorRT Engine Only`.
- **Multi-Backend Support**:
  - `Auto` (matches `MangaJaNaiCLI` policy: tries TensorRT-RTX on supported consumer RTX/GTX GPUs, then TensorRT, DirectML, Vulkan)
  - `TensorRT-RTX` (`AJI_IMG_TENSORRT_RTX`)
  - `TensorRT` (`AJI_IMG_TENSORRT`)
  - `DirectML` (`AJI_IMG_DIRECTML`, Windows)
  - `Vulkan` (`AJI_IMG_VULKAN`)
- **Error Details in chaiNNer**: Failed context creation, model loading/building, and inference include the library's primary error and up to 16 recent warning/error callback messages in the node exception. If the library references a `.build.log` inside the configured engine cache, the error also includes its last 32 lines (reading at most 8 KiB). The diagnostic Probe node returns these details in its unsupported reason. Warnings alone do not fail successful operations.
- **Zero Extra Python Dependencies**: Uses pure Python (`ctypes` + `numpy`) and a built-in streaming protobuf inspector for ONNX weight precision, architecture, scale, and shape checks.
- **Zero Frontend Patch Required**: Uses chaiNNer's existing `OnnxModel { subType: "MangaJaNai" }` Navi type and `convenientUpscaleOnnx`, keeping type checking and static output dimension inference working out of the box.

## Included Nodes

| Node | Group | Purpose |
| --- | --- | --- |
| **Load Model** | `MangaJaNai / Input & Output` | Loads and inspects an ONNX model file, displaying architecture, channels, precision, opset, shape, size, and native-kernel tags. |
| **Upscale Image** | `MangaJaNai / Processing` | Configures Backend, Kernel Mode, Tile Size, Overlap, Even Tiles, and Separate Alpha, and runs GPU tiled upscaling via `libaji`. |
| **Get Model Info** | `MangaJaNai / Utility` | Outputs scale, channels, architecture, precision, opset, shape mode, native-kernel eligibility, and model size (MB). |
| **Probe Native Kernel** | `MangaJaNai / Utility` | Calls `aji_img_native_probe` to test if a model lowers to native custom CUDA kernels at a tile size and reports VRAM estimates without building an engine. |

## Setup

### 1. Obtain `libaji` Binaries

- **If you already have MangaJaNaiConverterGui installed** in its default Windows location (`%LOCALAPPDATA%\Programs\MangaJaNaiConverterGui`), **no extra setup is needed** — `chaiNNer_mangajanai` automatically detects:
  - `aji.dll` and `aji-runtime.json` in `%LOCALAPPDATA%\Programs\MangaJaNaiConverterGui\inference\`
  - TensorRT / TensorRT-RTX runtimes (`packs\trt-runtime\*`, `packs\trt-sm*\*`, `packs\trtrtx-runtime\*`, including `trtexec.exe`) and pre-built TensorRT engine caches (`engines\mangajanai-gui` or `engines`) in either:
    - `%LOCALAPPDATA%\the-database\aji` (shared user store), or
    - `%LOCALAPPDATA%\Programs\MangaJaNaiConverterGui\runtime` (app-local store)
  - Downloaded MangaJaNai / IllustrationJaNai `.onnx` models live under `packs\models-*\` in whichever of those two store locations you selected in MangaJaNaiConverterGui.
- **Otherwise** (standalone `animejanai-inference` / `libaji` release, Linux, or a custom install path), obtain `aji.dll` (or `libaji.so` on Linux) and its sibling backend DLLs (`aji_trtrtx.dll`, `aji_trt.dll`, `aji_dml.dll`, `aji_vk.dll`, plus `aji-runtime.json` or TensorRT/CUDA/DirectML runtime DLLs as needed), and make them discoverable via any of (in precedence order):
  1. Environment variable `AJI_LIB_PATH` (full path to `aji.dll` / `libaji.so`) or `AJI_LIB_DIR` (directory containing `aji.dll`, or an install root with an `inference/` or `bin/` subfolder), or
  2. Copy the binaries into `chaiNNer_mangajanai/bin/` (installed at `<backend-src>/packages/chaiNNer_mangajanai/bin/` — e.g. `resources/src/packages/chaiNNer_mangajanai/bin/` in packaged chaiNNer or `backend/src/packages/chaiNNer_mangajanai/bin/` in a source checkout), or
  3. Install **MangaJaNaiConverterGui** to its default location (`%LOCALAPPDATA%\Programs\MangaJaNaiConverterGui`).
  - Optional overrides: `AJI_STORE_DIR` / `AJI_HOME` (custom aji store root) and `AJI_TRTEXEC` (explicit `trtexec` path).

### 2. Install into chaiNNer

Run the installer pointing at either a chaiNNer source checkout or an extracted/installed chaiNNer directory:

```bash
python install.py --chainner-dir "C:\Path\To\chaiNNer"
```

Options:
- `--symlink`: Symlink the package directory instead of copying files (useful for development).
- `--uninstall`: Remove the package and revert the import line in `server.py`.

## Running `IllustrationJaNai_V3_detail` (HAT-L 4x bf16)

1. Use an NVIDIA RTX 30 / 40 / 50 series GPU (**SM 8.0+** — required for `bf16` and MangaJaNai's native HAT-L kernels).
2. Load `IllustrationJaNai_V3_detail.onnx` in **Load Model** (it immediately displays `HAT`, `RGB🠚RGB`, `BF16`, `Dynamic`, and `Native Kernel` tags).
3. On **Upscale Image**, set **Backend** to `Auto`, `TensorRT`, or `TensorRT-RTX`, and set **Kernel Mode** to `Auto (Prefer Native Kernels)` or `Native Kernels Only`.
4. Choose a tile size appropriate for the model (512 px default). The configured tile dimensions are passed directly to `libaji`, which decides whether native kernels can use them; **Even Tiles** can request 16-pixel tile splitting when needed.
5. Optionally run **Probe Native Kernel** first to verify native lowering and inspect weight/activation VRAM usage before upscaling.

## Development & Tests

```bash
python -m pytest -v
```
