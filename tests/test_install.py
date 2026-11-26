from __future__ import annotations

from pathlib import Path

import pytest

from install import PACKAGE_NAME, install_package, uninstall_package

_SAMPLE_SERVER = """\
async def import_packages(config):
    importlib.import_module("packages.chaiNNer_standard")
    importlib.import_module("packages.chaiNNer_tensorrt")
    importlib.import_module("packages.chaiNNer_external")

    logger.info("Loading Nodes...")
"""


def _make_mock_chainner(root: Path, *, packaged: bool) -> Path:
    src = root / ("resources" if packaged else "backend") / "src"
    (src / "packages").mkdir(parents=True)
    (src / "server.py").write_text(_SAMPLE_SERVER, encoding="utf-8")
    return src


def test_install_idempotent_and_uninstall_source_checkout(tmp_path: Path) -> None:
    chainner_root = tmp_path / "chaiNNer"
    src = _make_mock_chainner(chainner_root, packaged=False)

    dest = install_package(chainner_root)
    assert (dest / "__init__.py").is_file()
    assert (src / "server.py.bak").is_file()

    server_text = (src / "server.py").read_text(encoding="utf-8")
    assert server_text.count('importlib.import_module("packages.chaiNNer_mangajanai")') == 1

    # Re-install must stay idempotent
    install_package(chainner_root)
    server_text_2 = (src / "server.py").read_text(encoding="utf-8")
    assert server_text_2.count('importlib.import_module("packages.chaiNNer_mangajanai")') == 1

    # Uninstall cleanly removes files and import line
    assert uninstall_package(chainner_root) is True
    assert not dest.exists()
    assert "chaiNNer_mangajanai" not in (src / "server.py").read_text(encoding="utf-8")


def test_install_and_uninstall_packaged_electron(tmp_path: Path) -> None:
    chainner_root = tmp_path / "chaiNNer-win"
    src = _make_mock_chainner(chainner_root, packaged=True)

    dest = install_package(chainner_root)
    assert dest == (src / "packages" / PACKAGE_NAME).resolve()
    assert (dest / "mangajanai" / "io" / "load_model.py").is_file()
    assert uninstall_package(chainner_root) is True
    assert not dest.exists()


def test_install_rejects_self_or_contained_source_without_deleting(tmp_path: Path) -> None:
    chainner_root = tmp_path / "chaiNNer"
    src = _make_mock_chainner(chainner_root, packaged=False)
    in_place_src = src / "packages" / PACKAGE_NAME
    in_place_src.mkdir()
    sentinel = in_place_src / "__init__.py"
    sentinel.write_text("# keep me\n", encoding="utf-8")

    with pytest.raises(ValueError, match="overlap"):
        install_package(chainner_root, source_pkg=in_place_src)
    assert sentinel.is_file()

    nested = in_place_src / "subpkg"
    nested.mkdir()
    with pytest.raises(ValueError, match="overlap"):
        install_package(chainner_root, source_pkg=nested)
    assert sentinel.is_file()


def test_uninstall_rejects_shared_statement_without_deleting_package(tmp_path: Path) -> None:
    chainner_root = tmp_path / "chaiNNer"
    src = _make_mock_chainner(chainner_root, packaged=False)
    shared = '    importlib.import_module("packages.chaiNNer_mangajanai"); keep()\n'
    (src / "server.py").write_text(_SAMPLE_SERVER + shared, encoding="utf-8")
    pkg_dir = src / "packages" / PACKAGE_NAME
    pkg_dir.mkdir()
    (pkg_dir / "sentinel.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-standalone"):
        uninstall_package(chainner_root)
    assert pkg_dir.exists()
    assert shared.strip() in (src / "server.py").read_text(encoding="utf-8")


def test_install_preserves_crlf_and_multiline_anchor_and_uninstall_multiline(tmp_path: Path) -> None:
    chainner_root = tmp_path / "chaiNNer"
    src = _make_mock_chainner(chainner_root, packaged=False)
    crlf_server = (
        "async def import_packages(config):\r\n"
        "    importlib.import_module(\r\n"
        '        "packages.chaiNNer_standard"\r\n'
        ")\r\n"
        '    logger.info("Loading Nodes...")\r\n'
    )
    server_py = src / "server.py"
    server_py.write_bytes(crlf_server.encode("utf-8"))

    install_package(chainner_root)
    assert (src / "server.py.bak").read_bytes() == crlf_server.encode("utf-8")

    patched_bytes = server_py.read_bytes()
    assert b"\r\n" in patched_bytes
    assert b"\r\n" not in patched_bytes.replace(b"\r\n", b"")
    patched_text = patched_bytes.decode("utf-8")
    assert '    importlib.import_module("packages.chaiNNer_mangajanai")\r\n' in patched_text
    # Ensure valid Python syntax
    import ast
    ast.parse(patched_text)

    # Also test multiline MangaJaNai import uninstall
    multiline_mj = (
        "async def import_packages(config):\r\n"
        "    importlib.import_module(\r\n"
        '        "packages.chaiNNer_mangajanai"\r\n'
        "    )\r\n"
        '    logger.info("Loading Nodes...")\r\n'
    )
    server_py.write_bytes(multiline_mj.encode("utf-8"))
    assert uninstall_package(chainner_root) is True
    assert "chaiNNer_mangajanai" not in server_py.read_bytes().decode("utf-8")


def test_staging_failure_preserves_existing_installation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chainner_root = tmp_path / "chaiNNer"
    src = _make_mock_chainner(chainner_root, packaged=False)
    existing = src / "packages" / PACKAGE_NAME
    existing.mkdir()
    sentinel = existing / "sentinel.txt"
    sentinel.write_text("existing-v1", encoding="utf-8")

    def _fail_copy(*_a, **_kw):
        raise OSError("copytree failed")

    monkeypatch.setattr("shutil.copytree", _fail_copy)
    with pytest.raises(OSError, match="copytree failed"):
        install_package(chainner_root)

    assert sentinel.read_text(encoding="utf-8") == "existing-v1"


def test_install_ignores_string_and_helper_imports_ast_scoped(tmp_path: Path) -> None:
    chainner_root = tmp_path / "chaiNNer"
    src = _make_mock_chainner(chainner_root, packaged=False)
    tricky_server = (
        'DOC = """\n'
        'importlib.import_module("packages.chaiNNer_mangajanai")\n'
        '"""\n'
        'def other_helper():\n'
        '    importlib.import_module("packages.chaiNNer_standard")\n'
        "\n"
        + _SAMPLE_SERVER
    )
    (src / "server.py").write_text(tricky_server, encoding="utf-8")

    install_package(chainner_root)
    patched = (src / "server.py").read_text(encoding="utf-8")
    # Real import_packages() still got patched; docstring untouched
    assert patched.count('importlib.import_module("packages.chaiNNer_mangajanai")') == 2

    uninstall_package(chainner_root)
    reverted = (src / "server.py").read_text(encoding="utf-8")
    # Docstring preserved; executable import inside import_packages removed
    assert reverted == tricky_server


def test_install_rollback_retains_backup_if_restore_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chainner_root = tmp_path / "chaiNNer"
    src = _make_mock_chainner(chainner_root, packaged=False)
    existing = src / "packages" / PACKAGE_NAME
    existing.mkdir()
    (existing / "sentinel.txt").write_text("previous", encoding="utf-8")

    # Force failure during patch_server_py AND failure during backup rename
    def _boom(*_a, **_kw):
        raise OSError("disk full")

    monkeypatch.setattr("install.patch_server_py", _boom)

    orig_rename = Path.rename

    def _fail_restore(self: Path, target: Path) -> Path:
        if ".bak." in str(self):
            raise PermissionError("locked on rollback")
        return orig_rename(self, target)

    monkeypatch.setattr(Path, "rename", _fail_restore)

    with pytest.raises(RuntimeError, match="recovery backup retained at:"):
        install_package(chainner_root)

    # Verify the recovery backup directory was NOT deleted
    bak_dirs = list((src / "packages").glob(f".{PACKAGE_NAME}.bak.*"))
    assert len(bak_dirs) == 1
    assert (bak_dirs[0] / PACKAGE_NAME / "sentinel.txt").read_text(encoding="utf-8") == "previous"
