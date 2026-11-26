from __future__ import annotations

import os
from pathlib import Path

from nodes.properties.inputs import OnnxFileInput
from nodes.properties.outputs import DirectoryOutput, FileNameOutput
from nodes.utils.utils import split_file_path

from ..._outputs import MangaJaNaiModelOutput
from ..._runtime import MangaJaNaiModel, load_model_descriptor
from .. import io_group

if io_group is not None:

    @io_group.register(
        schema_id="chainner:mangajanai:load_model",
        name="Load Model",
        description=(
            "Load an ONNX super-resolution model file (.onnx) for MangaJaNai "
            "(libaji) inference and inspect its architecture, channels, scale, "
            "precision, and opset metadata. Configure backend, kernel mode, and "
            "tiling on the Upscale Image node."
        ),
        icon="MdAutoAwesome",
        inputs=[
            OnnxFileInput(primary_input=True).with_docs(
                "Select an ONNX model file (.onnx). MangaJaNaiConverterGui downloads "
                "models into %LOCALAPPDATA%\\the-database\\aji\\packs\\models-* or "
                "%LOCALAPPDATA%\\Programs\\MangaJaNaiConverterGui\\runtime\\packs\\models-*."
            )
        ],
        outputs=[
            MangaJaNaiModelOutput(kind="tagged").suggest(),
            DirectoryOutput("Directory", of_input=0).with_id(2),
            FileNameOutput("Name", of_input=0).with_id(1),
        ],
        side_effects=True,
    )
    def load_model_node(path: Path) -> tuple[MangaJaNaiModel, Path, str]:
        assert os.path.exists(path), f"Model file at location {path} does not exist"
        assert os.path.isfile(path), f"Path {path} is not a file"

        model = load_model_descriptor(path)
        dirname, basename, _ = split_file_path(path)
        return model, dirname, basename
