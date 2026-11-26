"""Installer for the chaiNNer_mangajanai custom node package."""

from __future__ import annotations

import argparse
import ast
import os
import shutil
import sys
import tempfile
from pathlib import Path

PACKAGE_NAME = "chaiNNer_mangajanai"
TARGET_MODULE = f"packages.{PACKAGE_NAME}"


def resolve_backend_src(chainner_dir: Path) -> Path:
    """Resolve chaiNNer's backend ``src`` directory from source or packaged install."""
    candidates = [
        chainner_dir / "backend" / "src",
        chainner_dir / "resources" / "src",
        chainner_dir,
    ]
    for cand in candidates:
        if (cand / "packages").is_dir() and (cand / "server.py").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        f"Could not find chaiNNer backend src (packages/ + server.py) under: {chainner_dir}"
    )


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically replace ``target`` with ``data`` via a flushed sibling temp file."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _is_package_import_stmt(stmt: ast.stmt) -> str | None:
    """Return imported ``packages.chaiNNer_*`` name if ``stmt`` is ``importlib.import_module(...)``."""
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return None
    call = stmt.value
    func = call.func
    if not (
        isinstance(func, ast.Attribute)
        and func.attr == "import_module"
        and isinstance(func.value, ast.Name)
        and func.value.id == "importlib"
    ):
        return None
    if len(call.args) != 1 or call.keywords:
        return None
    arg = call.args[0]
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        if arg.value.startswith("packages.chaiNNer_"):
            return arg.value
    return None


def _is_standalone_span(
    stmt: ast.stmt,
    lines_no_eol: list[str],
    all_stmts: list[ast.stmt],
    ignored_parents: set[int],
) -> bool:
    s_ln = stmt.lineno
    e_ln = getattr(stmt, "end_lineno", s_ln) or s_ln
    col_off = getattr(stmt, "col_offset", 0)
    end_col_off = getattr(stmt, "end_col_offset", None)

    for other in all_stmts:
        if id(other) == id(stmt) or id(other) in ignored_parents:
            continue
        o_s = getattr(other, "lineno", 0)
        o_e = getattr(other, "end_lineno", o_s) or o_s
        if o_s <= e_ln and o_e >= s_ln:
            return False

    prefix = lines_no_eol[s_ln - 1][:col_off]
    if prefix.strip():
        return False

    if end_col_off is not None:
        suffix = lines_no_eol[e_ln - 1][end_col_off:].lstrip()
        if suffix and not suffix.startswith("#"):
            return False

    return True


def _inspect_import_packages(
    text: str,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Inspect ``import_packages`` and return anchor, standalone target, and shared target spans."""
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise RuntimeError(f"Failed to parse server.py as Python: {exc}") from exc

    import_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "import_packages"
        ):
            import_fn = node
            break

    if import_fn is None:
        raise RuntimeError("Could not locate import_packages() function in server.py")

    lines_no_eol = text.splitlines(keepends=False)
    all_stmts = [n for n in ast.walk(tree) if isinstance(n, ast.stmt)]
    ignored_parents = {id(import_fn)}

    anchors: list[tuple[int, int]] = []
    mangajanai_standalone: list[tuple[int, int]] = []
    mangajanai_shared: list[tuple[int, int]] = []

    for stmt in import_fn.body:
        mod = _is_package_import_stmt(stmt)
        if mod is None:
            continue
        s_ln = stmt.lineno
        e_ln = getattr(stmt, "end_lineno", s_ln) or s_ln
        anchors.append((s_ln, e_ln))
        if mod == TARGET_MODULE:
            if _is_standalone_span(stmt, lines_no_eol, all_stmts, ignored_parents):
                mangajanai_standalone.append((s_ln, e_ln))
            else:
                mangajanai_shared.append((s_ln, e_ln))

    return anchors, mangajanai_standalone, mangajanai_shared


def validate_server_py_patchable(server_py: Path) -> None:
    """Verify ``server.py`` has ``import_packages()`` with package imports or existing patch."""
    raw_text = server_py.read_bytes().decode("utf-8")
    anchors, standalone, shared = _inspect_import_packages(raw_text)
    if anchors or standalone or shared:
        return
    raise RuntimeError(
        f"Could not locate package imports inside import_packages() in {server_py}"
    )


def patch_server_py(server_py: Path, *, uninstall: bool = False) -> bool:
    """Atomically and idempotently add or remove ``packages.chaiNNer_mangajanai`` in ``import_packages()``."""
    raw_bytes = server_py.read_bytes()
    raw_text = raw_bytes.decode("utf-8")
    anchors, mangajanai_standalone, mangajanai_shared = _inspect_import_packages(
        raw_text
    )

    if uninstall:
        if mangajanai_shared:
            lines_desc = ", ".join(str(s) for s, _ in mangajanai_shared)
            raise RuntimeError(
                f"Cannot automatically uninstall non-standalone {TARGET_MODULE} import "
                f"on line(s) {lines_desc} of {server_py}; remove it manually first."
            )
        if not mangajanai_standalone:
            return False

        lines = raw_text.splitlines(keepends=True)
        remove_lines: set[int] = set()
        for s_ln, e_ln in mangajanai_standalone:
            remove_lines.update(range(s_ln, e_ln + 1))

        new_text = "".join(
            line for idx, line in enumerate(lines, start=1) if idx not in remove_lines
        )
        _, rem_standalone, rem_shared = _inspect_import_packages(new_text)
        if rem_standalone or rem_shared:
            raise RuntimeError(f"Uninstall validation failed for {server_py}")

        _atomic_write_bytes(server_py, new_text.encode("utf-8"))
        return True

    if mangajanai_standalone or mangajanai_shared:
        return False

    if not anchors:
        raise RuntimeError(
            f"Could not locate package imports inside import_packages() in {server_py}"
        )

    lines = raw_text.splitlines(keepends=True)
    start_ln, end_ln = anchors[-1]
    start_line = lines[start_ln - 1]
    end_idx = end_ln - 1
    end_line = lines[end_idx]

    indent = start_line[: len(start_line) - len(start_line.lstrip(" \t"))]
    if end_line.endswith("\r\n"):
        newline = "\r\n"
    elif end_line.endswith("\n"):
        newline = "\n"
    else:
        newline = "\r\n" if "\r\n" in raw_text else "\n"
        lines[end_idx] = end_line + newline

    insert_line = f'{indent}importlib.import_module("{TARGET_MODULE}"){newline}'
    lines.insert(end_idx + 1, insert_line)
    new_text = "".join(lines)

    # Validate syntax and verify TARGET_MODULE sits inside import_packages() before writing
    _, new_standalone, new_shared = _inspect_import_packages(new_text)
    if not (new_standalone or new_shared):
        raise RuntimeError(
            f"Patched server.py failed AST verification for import_packages() in {server_py}"
        )

    backup = server_py.with_suffix(".py.bak")
    if not backup.exists():
        _atomic_write_bytes(backup, raw_bytes)

    _atomic_write_bytes(server_py, new_text.encode("utf-8"))
    return True


def _remove_target(target: Path) -> None:
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)


def _assert_disjoint_paths(src: Path, dest: Path) -> None:
    if src == dest or src.is_relative_to(dest) or dest.is_relative_to(src):
        raise ValueError(
            f"Refusing to install because source ({src}) and destination ({dest}) "
            "overlap or contain one another."
        )


def install_package(
    chainner_dir: Path,
    *,
    source_pkg: Path | None = None,
    symlink: bool = False,
) -> Path:
    """Install ``chaiNNer_mangajanai`` into chaiNNer and patch ``server.py`` safely."""
    pkg_src = (
        source_pkg.resolve()
        if source_pkg is not None
        else (Path(__file__).resolve().parent / PACKAGE_NAME).resolve()
    )
    if not pkg_src.is_dir():
        raise FileNotFoundError(f"Source package directory not found: {pkg_src}")

    backend_src = resolve_backend_src(chainner_dir)
    server_py = backend_src / "server.py"
    validate_server_py_patchable(server_py)

    dest_parent = (backend_src / "packages").resolve()
    dest = dest_parent / PACKAGE_NAME
    _assert_disjoint_paths(pkg_src, dest)
    if dest.exists() and not dest.is_symlink():
        _assert_disjoint_paths(pkg_src, dest.resolve())

    orig_server_bytes = server_py.read_bytes()
    stage_root = Path(
        tempfile.mkdtemp(dir=dest_parent, prefix=f".{PACKAGE_NAME}.stage.")
    )
    staged_pkg = stage_root / PACKAGE_NAME
    bak_root: Path | None = None
    old_backup: Path | None = None

    moved_to_backup = False
    installed_dest = False
    patched_server = False

    try:
        if symlink:
            os.symlink(pkg_src, staged_pkg, target_is_directory=True)
        else:
            shutil.copytree(
                pkg_src,
                staged_pkg,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )

        if dest.exists() or dest.is_symlink():
            bak_root = Path(
                tempfile.mkdtemp(dir=dest_parent, prefix=f".{PACKAGE_NAME}.bak.")
            )
            old_backup = bak_root / PACKAGE_NAME
            dest.rename(old_backup)
            moved_to_backup = True

        staged_pkg.rename(dest)
        installed_dest = True

        patch_server_py(server_py, uninstall=False)
        patched_server = True
    except BaseException as exc:
        if patched_server or installed_dest:
            try:
                _atomic_write_bytes(server_py, orig_server_bytes)
            except BaseException:
                pass
        rollback_failed = False
        try:
            if installed_dest and (dest.exists() or dest.is_symlink()):
                _remove_target(dest)
            if moved_to_backup and old_backup is not None and (
                old_backup.exists() or old_backup.is_symlink()
            ):
                old_backup.rename(dest)
        except BaseException as rb_exc:
            rollback_failed = True
            raise RuntimeError(
                f"Installation failed ({exc}) and rollback failed ({rb_exc}); "
                f"recovery backup retained at: {bak_root}"
            ) from exc
        if not rollback_failed and bak_root is not None and bak_root.exists():
            _remove_target(bak_root)
        raise
    else:
        if bak_root is not None and bak_root.exists():
            _remove_target(bak_root)
        return dest
    finally:
        if stage_root.exists():
            try:
                _remove_target(stage_root)
            except OSError:
                pass


def uninstall_package(chainner_dir: Path) -> bool:
    """Remove ``chaiNNer_mangajanai`` and revert the ``server.py`` import."""
    backend_src = resolve_backend_src(chainner_dir)
    removed_import = patch_server_py(backend_src / "server.py", uninstall=True)

    dest = backend_src / "packages" / PACKAGE_NAME
    removed_pkg = False
    if dest.exists() or dest.is_symlink():
        _remove_target(dest)
        removed_pkg = True

    return removed_pkg or removed_import


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install or uninstall the chaiNNer_mangajanai custom node package."
    )
    parser.add_argument(
        "--chainner-dir",
        required=True,
        type=Path,
        help="Path to chaiNNer repo root, packaged install dir, or backend/src.",
    )
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Create a directory symlink instead of copying files.",
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Uninstall chaiNNer_mangajanai and remove the server.py patch.",
    )
    args = parser.parse_args(argv)

    if args.uninstall:
        changed = uninstall_package(args.chainner_dir)
        print(
            "Uninstalled chaiNNer_mangajanai."
            if changed
            else "chaiNNer_mangajanai was not installed."
        )
        return 0

    dest = install_package(args.chainner_dir, symlink=args.symlink)
    print(f"Installed chaiNNer_mangajanai to: {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
