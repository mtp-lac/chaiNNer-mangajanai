"""Pytest configuration and lightweight chaiNNer backend shims for testing."""

from __future__ import annotations

import ast
import importlib
import inspect
import logging
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Generic, TypeVar, Union, get_args

import numpy as np
import pytest

_T = TypeVar("_T")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _resolve_annotation(annotation: Any, globs: dict[str, Any]) -> Any:
    if not isinstance(annotation, str):
        return annotation

    names = {
        "Any": Any,
        "bool": bool,
        "bytes": bytes,
        "float": float,
        "int": int,
        "str": str,
    }
    generics = {"tuple": tuple, "Tuple": tuple, "list": list, "dict": dict, "set": set, "Union": Union}

    def resolve(node: ast.AST) -> Any:
        if isinstance(node, ast.Name):
            if node.id in names:
                return names[node.id]
            value = globs.get(node.id)
            if isinstance(value, type):
                return value
        elif isinstance(node, ast.Constant):
            if node.value is None:
                return type(None)
            if node.value is Ellipsis:
                return Ellipsis
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "np"
            and node.attr == "ndarray"
        ):
            return np.ndarray
        elif isinstance(node, ast.Tuple):
            return tuple(resolve(item) for item in node.elts)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return Union[resolve(node.left), resolve(node.right)]
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in generics
        ):
            return generics[node.value.id][resolve(node.slice)]
        raise ValueError(f"Unsupported type annotation: {annotation}")

    return resolve(ast.parse(annotation, "<ann>", "eval").body)


def _install_chainner_shims() -> None:
    if "api" in sys.modules:
        return

    # --- logger ---
    logger_mod = types.ModuleType("logger")
    logger_mod.logger = logging.getLogger("chaiNNer_test")  # type: ignore[attr-defined]
    sys.modules["logger"] = logger_mod

    # --- system ---
    system_mod = types.ModuleType("system")
    system_mod.is_arm_mac = False  # type: ignore[attr-defined]
    system_mod.is_windows = sys.platform == "win32"  # type: ignore[attr-defined]
    sys.modules["system"] = system_mod

    # --- gpu ---
    gpu_mod = types.ModuleType("gpu")

    @dataclass
    class NvDevice:
        index: int
        name: str
        compute_capability: tuple[int, int] | None = (8, 9)

    class _Nvidia:
        is_available = True
        devices = [NvDevice(0, "NVIDIA GeForce RTX 4090", (8, 9))]
        driver_major_version = 580

    gpu_mod.NvDevice = NvDevice  # type: ignore[attr-defined]
    gpu_mod.nvidia = _Nvidia()  # type: ignore[attr-defined]
    sys.modules["gpu"] = gpu_mod

    # --- navi ---
    navi_mod = types.ModuleType("navi")
    navi_mod.ExpressionJson = Any  # type: ignore[attr-defined]
    navi_mod.literal = lambda v: {"type": "string-literal" if isinstance(v, str) else "numeric-literal", "value": v}  # type: ignore[attr-defined]
    navi_mod.named = lambda name, fields=None: {"type": "named", "name": name, "fields": fields}  # type: ignore[attr-defined]
    navi_mod.intersect = lambda *items: {"type": "intersection", "items": list(items)}  # type: ignore[attr-defined]
    navi_mod.intersect_with_error = lambda *items: {"type": "union", "items": list(items)}  # type: ignore[attr-defined]
    navi_mod.int_interval = lambda mn=None, mx=None: {"type": "int-interval", "min": mn, "max": mx}  # type: ignore[attr-defined]
    navi_mod.interval = lambda mn=None, mx=None: {"type": "interval", "min": mn, "max": mx}  # type: ignore[attr-defined]
    navi_mod.Image = lambda **kw: {"type": "named", "name": "Image", "fields": kw}  # type: ignore[attr-defined]
    sys.modules["navi"] = navi_mod

    # --- api ---
    api_pkg = types.ModuleType("api")
    api_node_context = types.ModuleType("api.node_context")

    class Aborted(Exception):
        pass

    class Progress:
        @property
        def aborted(self) -> bool:
            return False

        @property
        def paused(self) -> bool:
            return False

        def check_aborted(self) -> None:
            if self.aborted:
                raise Aborted()

        def suspend(self) -> None:
            self.check_aborted()

        def set_progress(self, progress: float) -> None:
            self.check_aborted()

        def sub_progress(self, offset: float, length: float) -> "Progress":
            return self

    class SettingsParser:
        def __init__(self, raw: dict[str, Any] | None = None) -> None:
            self._raw = raw or {}

        def get_bool(self, key: str, default: bool) -> bool:
            v = self._raw.get(key, default)
            if isinstance(v, bool):
                return v
            raise ValueError(key)

        def get_int(self, key: str, default: int, parse_str: bool = False) -> int:
            v = self._raw.get(key, default)
            if parse_str and isinstance(v, str):
                return int(v)
            if isinstance(v, int) and not isinstance(v, bool):
                return v
            raise ValueError(key)

        def get_str(self, key: str, default: str) -> str:
            v = self._raw.get(key, default)
            if isinstance(v, str):
                return v
            raise ValueError(key)

        def get_cache_location(self, key: str) -> str | None:
            v = self._raw.get(key)
            if isinstance(v, str) or v is None:
                return v or None
            raise ValueError(key)

    class NodeContext(Progress):
        def __init__(
            self,
            settings_dict: dict[str, Any] | None = None,
            storage_dir: Path | None = None,
        ) -> None:
            self._settings = SettingsParser(settings_dict)
            self._storage_dir = storage_dir or Path(".")
            self.cleanups: list[tuple[Callable[[], None], str]] = []

        @property
        def settings(self) -> SettingsParser:
            return self._settings

        @property
        def storage_dir(self) -> Path:
            return self._storage_dir

        def add_cleanup(self, fn: Callable[[], None], after: str = "chain") -> None:
            self.cleanups.append((fn, after))

    @dataclass
    class ToggleSetting:
        label: str
        key: str
        description: str
        default: bool = False
        disabled: bool = False
        type: str = "toggle"

    @dataclass
    class DropdownSetting:
        label: str
        key: str
        description: str
        options: list[dict[str, str]]
        default: str
        disabled: bool = False
        type: str = "dropdown"

    @dataclass
    class NumberSetting:
        label: str
        key: str
        description: str
        min: float
        max: float
        default: float = 0
        disabled: bool = False
        type: str = "number"

    @dataclass
    class CacheSetting:
        label: str
        key: str
        description: str
        directory: str
        default: str = ""
        disabled: bool = False
        type: str = "cache"

    @dataclass
    class Dependency:
        display_name: str
        pypi_name: str
        version: str
        size_estimate: int | float
        auto_update: bool = True
        extra_index_url: str | None = None
        import_name: str | None = None

    class BaseInput(Generic[_T]):
        def __init__(self, input_type: Any, label: str, kind: str = "generic", has_handle: bool = True) -> None:
            self.input_type = input_type
            self.label = label
            self.kind = kind
            self.has_handle = has_handle
            self.id = -1
            self.docs: tuple[str, ...] = ()
            self.associated_type: Any = None

        def with_id(self, input_id: int):
            self.id = input_id
            return self

        def with_docs(self, *docs: str):
            self.docs = docs
            return self

    class BaseOutput(Generic[_T]):
        def __init__(
            self,
            output_type: Any,
            label: str,
            kind: str = "generic",
            has_handle: bool = True,
            associated_type: Any = None,
        ) -> None:
            self.output_type = output_type
            self.label = label
            self.kind = kind
            self.has_handle = has_handle
            self.id = -1
            self.associated_type = associated_type
            self.suggested = False

        def with_id(self, output_id: int):
            self.id = output_id
            return self

        def suggest(self):
            self.suggested = True
            return self

    @dataclass
    class Group:
        info: dict[str, Any]
        items: list[Any]

    def group(kind: str, options: dict[str, Any] | None = None):
        def inner(*items: Any) -> Group:
            return Group({"kind": kind, "options": options or {}}, list(items))
        return inner

    def _flatten_inputs(items: list[Any]) -> list[BaseInput]:
        out: list[BaseInput] = []
        for item in items:
            if isinstance(item, Group):
                out.extend(_flatten_inputs(item.items))
            else:
                out.append(item)
        return out

    class CheckFailedError(Exception):
        pass

    def _union_set(t: Any) -> set[Any]:
        if isinstance(t, types.UnionType):
            return set(get_args(t))
        s = str(t)
        if s.startswith("typing.Union["):
            return set(get_args(t))
        if s.startswith("typing.Optional["):
            return {*_union_set(get_args(t)[0]), type(None)}
        return {t}

    def _check_node(fn: Callable[..., Any], name: str, inputs: list[BaseInput], outputs: list[BaseOutput], node_context: bool) -> None:
        expected = (
            name.lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("&", "and")
            .replace("/", "_")
            .replace("\\", "_")
        )
        if fn.__name__ != expected + "_node":
            raise CheckFailedError(f"{fn.__name__} != {expected}_node")
        file_name = Path(inspect.getfile(fn)).stem
        if file_name != expected:
            raise CheckFailedError(f"{file_name}.py != {expected}.py")

        ann = {k: _resolve_annotation(v, fn.__globals__) for k, v in getattr(fn, "__annotations__", {}).items()}
        ret = ann.pop("return", None)
        if node_context:
            first_key = next(iter(ann))
            if ann.pop(first_key) is not NodeContext:
                raise CheckFailedError(f"Expected NodeContext first parameter in {fn.__name__}")

        if len(ann) != len(inputs):
            raise CheckFailedError(f"Input count mismatch in {fn.__name__}: {len(ann)} != {len(inputs)}")
        for (p_name, p_type), inp in zip(ann.items(), inputs, strict=True):
            if inp.associated_type is not None and p_type != inp.associated_type:
                raise CheckFailedError(f"Param {p_name}: {p_type} != {inp.associated_type}")

        if len(outputs) == 1:
            o = outputs[0]
            if o.associated_type is not None and not _union_set(ret).issubset(_union_set(o.associated_type)):
                raise CheckFailedError(f"Return {ret} not subset of {o.associated_type}")
        elif len(outputs) > 1:
            args = get_args(ret)
            if len(args) != len(outputs):
                raise CheckFailedError(f"Return tuple length mismatch: {len(args)} != {len(outputs)}")
            for r_t, o in zip(args, outputs, strict=True):
                if o.associated_type is not None and not _union_set(r_t).issubset(_union_set(o.associated_type)):
                    raise CheckFailedError(f"Return elem {r_t} not subset of {o.associated_type}")

    @dataclass
    class NodeData:
        schema_id: str
        name: str
        description: str
        icon: str
        inputs: list[BaseInput]
        outputs: list[BaseOutput]
        node_context: bool
        side_effects: bool
        limited_to_8bpc: bool | str
        run: Callable[..., Any]

    @dataclass
    class NodeGroup:
        category: Any
        id: str
        name: str
        nodes: list[NodeData] = field(default_factory=list)

        def register(
            self,
            schema_id: str,
            *,
            name: str,
            description: str | list[str],
            inputs: list[Any],
            outputs: list[BaseOutput],
            icon: str = "BsQuestionCircleFill",
            side_effects: bool = False,
            limited_to_8bpc: bool | str = False,
            node_context: bool = False,
            **_extra: Any,
        ):
            flat_inputs = _flatten_inputs(inputs)
            for idx, o in enumerate(outputs):
                if o.id == -1:
                    o.id = idx

            def decorator(fn: Callable[..., Any]):
                _check_node(fn, name, flat_inputs, outputs, node_context)
                self.nodes.append(
                    NodeData(
                        schema_id=schema_id,
                        name=name,
                        description=description if isinstance(description, str) else "\n\n".join(description),
                        icon=icon,
                        inputs=flat_inputs,
                        outputs=outputs,
                        node_context=node_context,
                        side_effects=side_effects,
                        limited_to_8bpc=limited_to_8bpc,
                        run=fn,
                    )
                )
                return fn

            return decorator

    @dataclass
    class Category:
        package: Any
        id: str
        name: str
        description: str
        icon: str
        color: str
        install_hint: str | None = None
        node_groups: list[NodeGroup] = field(default_factory=list)

        def add_node_group(self, name: str) -> NodeGroup:
            ng = NodeGroup(category=self, id=f"{self.id}/{name.lower()}", name=name)
            self.node_groups.append(ng)
            return ng

    @dataclass
    class Package:
        where: str
        id: str
        name: str
        description: str
        icon: str
        color: str
        dependencies: list[Dependency] = field(default_factory=list)
        categories: list[Category] = field(default_factory=list)
        settings: list[Any] = field(default_factory=list)
        disabled: bool = False
        disabled_reason: str | None = None

        def add_category(self, name: str, description: str, icon: str, color: str, install_hint: str | None = None) -> Category:
            cat = Category(self, name.lower(), name, description, icon, color, install_hint)
            self.categories.append(cat)
            return cat

        def add_setting(self, setting: Any) -> None:
            self.settings.append(setting)

    class PackageRegistry:
        def __init__(self) -> None:
            self.packages: dict[str, Package] = {}
            self.nodes: dict[str, tuple[NodeData, NodeGroup]] = {}

        def add(self, pkg: Package) -> Package:
            self.packages[pkg.where] = pkg
            return pkg

        def load_nodes(self, base_dir: Path) -> None:
            for pkg in list(self.packages.values()):
                pkg_root = Path(pkg.where).parent
                for root_dir, _, files in os.walk(pkg_root):
                    for file in sorted(files):
                        if file.endswith(".py") and not file.startswith("_"):
                            fp = Path(root_dir) / file
                            rel = fp.relative_to(base_dir)
                            mod_name = ".".join(rel.with_suffix("").parts)
                            importlib.import_module(mod_name)
            self.nodes = {}
            for pkg in self.packages.values():
                for cat in pkg.categories:
                    for grp in cat.node_groups:
                        for node in grp.nodes:
                            self.nodes[node.schema_id] = (node, grp)

    registry = PackageRegistry()

    def add_package(
        where: str,
        id: str,
        name: str,
        description: str,
        dependencies: list[Dependency] | None = None,
        icon: str = "",
        color: str = "",
    ) -> Package:
        return registry.add(Package(where, id, name, description, icon, color, dependencies or []))

    api_node_context.Aborted = Aborted  # type: ignore[attr-defined]
    api_node_context.Progress = Progress  # type: ignore[attr-defined]
    api_node_context.NodeContext = NodeContext  # type: ignore[attr-defined]
    api_pkg.KB = 1024  # type: ignore[attr-defined]
    api_pkg.MB = 1024**2  # type: ignore[attr-defined]
    api_pkg.GB = 1024**3  # type: ignore[attr-defined]
    api_pkg.Aborted = Aborted  # type: ignore[attr-defined]
    api_pkg.Progress = Progress  # type: ignore[attr-defined]
    api_pkg.NodeContext = NodeContext  # type: ignore[attr-defined]
    api_pkg.BaseInput = BaseInput  # type: ignore[attr-defined]
    api_pkg.BaseOutput = BaseOutput  # type: ignore[attr-defined]
    api_pkg.OutputKind = str  # type: ignore[attr-defined]
    api_pkg.ToggleSetting = ToggleSetting  # type: ignore[attr-defined]
    api_pkg.DropdownSetting = DropdownSetting  # type: ignore[attr-defined]
    api_pkg.NumberSetting = NumberSetting  # type: ignore[attr-defined]
    api_pkg.CacheSetting = CacheSetting  # type: ignore[attr-defined]
    api_pkg.Dependency = Dependency  # type: ignore[attr-defined]
    api_pkg.group = group  # type: ignore[attr-defined]
    api_pkg.registry = registry  # type: ignore[attr-defined]
    api_pkg.add_package = add_package  # type: ignore[attr-defined]
    sys.modules["api"] = api_pkg
    sys.modules["api.node_context"] = api_node_context

    # --- nodes.* ---
    nodes_pkg = types.ModuleType("nodes")
    nodes_groups = types.ModuleType("nodes.groups")

    class Condition:
        def __init__(self, payload: Any) -> None:
            self.payload = payload

        @staticmethod
        def enum(enum_id: int, value: Any) -> "Condition":
            return Condition(("enum", enum_id, value))

        @staticmethod
        def type(input_id: int, expr: str) -> "Condition":
            return Condition(("type", input_id, expr))

        def to_json(self) -> Any:
            return self.payload

    nodes_groups.Condition = Condition  # type: ignore[attr-defined]
    nodes_groups.if_group = lambda cond: group("conditional", {"condition": cond.to_json()})  # type: ignore[attr-defined]
    nodes_groups.if_enum_group = lambda eid, val: nodes_groups.if_group(Condition.enum(eid, val))  # type: ignore[attr-defined]

    nodes_props = types.ModuleType("nodes.properties")
    nodes_inputs = types.ModuleType("nodes.properties.inputs")
    nodes_outputs = types.ModuleType("nodes.properties.outputs")

    class DropDownInput(BaseInput[_T], Generic[_T]):
        def __init__(self, input_type: Any, label: str, options: list[dict[str, Any]], default_value: Any = None, associated_type: Any = None, **_kw: Any) -> None:
            super().__init__(input_type, label, kind="dropdown")
            self.options = options
            self.default = default_value if default_value is not None else options[0]["value"]
            self.associated_type = associated_type or type(self.default)

    class BoolInput(BaseInput):
        def __init__(self, label: str, default: bool = False) -> None:
            super().__init__("bool", label, kind="dropdown")
            self.default = default
            self.associated_type = bool

    class NumberInput(BaseInput):
        def __init__(self, label: str, *, precision: int = 0, default: int | float = 0, **_kw: Any) -> None:
            super().__init__("number", label, kind="number")
            self.default = default
            self.associated_type = int if precision == 0 else float

    class OnnxFileInput(BaseInput):
        def __init__(self, primary_input: bool = False) -> None:
            super().__init__("File", "Model", kind="file")
            self.primary_input = primary_input
            self.associated_type = Path

    class ImageInput(BaseInput):
        def __init__(self, label: str = "Image") -> None:
            super().__init__("Image", label)
            self.associated_type = np.ndarray

    nodes_inputs.DropDownInput = DropDownInput  # type: ignore[attr-defined]
    nodes_inputs.BoolInput = BoolInput  # type: ignore[attr-defined]
    nodes_inputs.NumberInput = NumberInput  # type: ignore[attr-defined]
    nodes_inputs.OnnxFileInput = OnnxFileInput  # type: ignore[attr-defined]
    nodes_inputs.ImageInput = ImageInput  # type: ignore[attr-defined]

    class ImageOutput(BaseOutput):
        def __init__(self, label: str = "Image", *, image_type: Any = "Image", **_kw: Any) -> None:
            super().__init__(image_type, label, associated_type=np.ndarray)

    class NumberOutput(BaseOutput):
        def __init__(self, label: str, output_type: Any = "number") -> None:
            super().__init__(output_type, label, associated_type=Union[int, float])

    class BoolOutput(BaseOutput):
        def __init__(self, label: str = "Logical", *, output_type: Any = "bool") -> None:
            super().__init__(output_type, label, associated_type=None)

    class TextOutput(BaseOutput):
        def __init__(self, label: str, output_type: Any = "string") -> None:
            super().__init__(output_type, label, associated_type=None)

    class DirectoryOutput(BaseOutput):
        def __init__(self, label: str = "Directory", of_input: int | None = None) -> None:
            super().__init__("Directory", label, associated_type=Path)

    def FileNameOutput(label: str = "Name", of_input: int | None = None) -> TextOutput:
        return TextOutput(label=label)

    nodes_outputs.ImageOutput = ImageOutput  # type: ignore[attr-defined]
    nodes_outputs.NumberOutput = NumberOutput  # type: ignore[attr-defined]
    nodes_outputs.BoolOutput = BoolOutput  # type: ignore[attr-defined]
    nodes_outputs.TextOutput = TextOutput  # type: ignore[attr-defined]
    nodes_outputs.DirectoryOutput = DirectoryOutput  # type: ignore[attr-defined]
    nodes_outputs.FileNameOutput = FileNameOutput  # type: ignore[attr-defined]

    nodes_utils = types.ModuleType("nodes.utils")
    nodes_utils_utils = types.ModuleType("nodes.utils.utils")
    nodes_utils_format = types.ModuleType("nodes.utils.format")

    def split_file_path(path: Path) -> tuple[Path, str, str]:
        return path.parent, path.stem, path.suffix

    nodes_utils_utils.split_file_path = split_file_path  # type: ignore[attr-defined]
    _ch_names = {1: "GRAY", 3: "RGB", 4: "RGBA"}
    nodes_utils_format.format_channel_numbers = lambda i, o: f"{_ch_names.get(i, i)}🠚{_ch_names.get(o, o)}"  # type: ignore[attr-defined]

    nodes_impl = types.ModuleType("nodes.impl")
    nodes_impl_upscale = types.ModuleType("nodes.impl.upscale")
    nodes_impl_conv = types.ModuleType("nodes.impl.upscale.convenient_upscale")

    def _as_target_channels(img: np.ndarray, target_c: int) -> np.ndarray:
        c = 1 if img.ndim == 2 else img.shape[2]
        if c == target_c:
            return img[:, :, 0] if c == 1 and img.ndim == 3 else img
        if target_c == 3:
            if c == 1:
                g = img if img.ndim == 2 else img[:, :, 0]
                return np.stack([g, g, g], axis=2)
            return img[:, :, :3]
        if target_c == 1:
            g = img if img.ndim == 2 else np.mean(img[:, :, :3], axis=2)
            return g
        raise ValueError(target_c)

    def convenient_upscale(
        img: np.ndarray,
        model_in_nc: int,
        model_out_nc: int,
        upscale: Callable[[np.ndarray, Progress | None], np.ndarray],
        separate_alpha: bool = False,
        clip: bool = True,
        progress: Progress | None = None,
    ) -> np.ndarray:
        in_c = 1 if img.ndim == 2 else img.shape[2]

        def run_op(arr: np.ndarray, p: Progress | None) -> np.ndarray:
            res = upscale(arr, p)
            return np.clip(res, 0.0, 1.0) if clip else res

        if model_in_nc != model_out_nc or in_c == model_in_nc:
            return run_op(_as_target_channels(img, model_in_nc), progress)

        if in_c == 4:
            unique = np.unique(img[:, :, 3])
            if len(unique) == 1:
                rgb = _as_target_channels(run_op(_as_target_channels(img[:, :, :3], model_in_nc), progress), 3)
                alpha = np.full(rgb.shape[:2], unique[0], dtype=np.float32)
                return np.dstack((rgb, alpha))
            if separate_alpha:
                rgb = _as_target_channels(
                    run_op(_as_target_channels(img[:, :, :3], model_in_nc), progress.sub_progress(0, 0.5) if progress else None),
                    3,
                )
                a_in = _as_target_channels(img[:, :, 3], model_in_nc)
                a_out = run_op(a_in, progress.sub_progress(0.5, 0.5) if progress else None)
                # Match host convenient_upscale.denoise_and_flatten_alpha reducing along axis=2
                alpha_min = np.min(a_out, axis=2)
                alpha_max = np.max(a_out, axis=2)
                alpha_mean = np.mean(a_out, axis=2)
                alpha = np.clip(alpha_max * alpha_mean + alpha_min * (1 - alpha_mean), 0, 1)
                return np.dstack((rgb, alpha))
            black = img[:, :, :3] * img[:, :, 3:4]
            white = (img[:, :, :3] - 1.0) * img[:, :, 3:4] + 1.0
            b_up = _as_target_channels(run_op(_as_target_channels(black, model_in_nc), progress.sub_progress(0, 0.5) if progress else None), 3)
            w_up = _as_target_channels(run_op(_as_target_channels(white, model_in_nc), progress.sub_progress(0.5, 0.5) if progress else None), 3)
            alpha = np.clip(np.mean(1.0 - (w_up - b_up), axis=2), 0.0, 1.0)
            return np.dstack((b_up, alpha))

        return _as_target_channels(run_op(_as_target_channels(img, model_in_nc), progress), in_c)

    nodes_impl_conv.convenient_upscale = convenient_upscale  # type: ignore[attr-defined]

    sys.modules["nodes"] = nodes_pkg
    sys.modules["nodes.groups"] = nodes_groups
    sys.modules["nodes.properties"] = nodes_props
    sys.modules["nodes.properties.inputs"] = nodes_inputs
    sys.modules["nodes.properties.outputs"] = nodes_outputs
    sys.modules["nodes.utils"] = nodes_utils
    sys.modules["nodes.utils.utils"] = nodes_utils_utils
    sys.modules["nodes.utils.format"] = nodes_utils_format
    sys.modules["nodes.impl"] = nodes_impl
    sys.modules["nodes.impl.upscale"] = nodes_impl_upscale
    sys.modules["nodes.impl.upscale.convenient_upscale"] = nodes_impl_conv


_install_chainner_shims()


@pytest.fixture(autouse=True)
def _reset_runtime_manager():
    from chaiNNer_mangajanai._runtime import runtime_manager

    yield
    runtime_manager.shutdown_all()
    runtime_manager._library_loader = None
