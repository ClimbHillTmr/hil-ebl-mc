"""Tests for clean-room OSS compliance gate."""

from __future__ import annotations

import json
from pathlib import Path

from hil_ebl_mc.materials import ARCHIVED_NIST_ELEMENTS
from scripts.audit_oss_compliance import audit_directory


def test_current_repository_passes_clean_room_audit():
    root = Path(__file__).resolve().parents[1]
    assert audit_directory(root) == []


def test_archived_nist_tables_match_manifest_and_allowed_elements():
    root = Path(__file__).resolve().parents[1]
    nist_dir = root / "references" / "nist"
    manifest = json.loads((nist_dir / "retrieval_manifest.json").read_text(encoding="utf-8"))
    manifest_html = {entry["file"] for entry in manifest}
    allowed_names = set(ARCHIVED_NIST_ELEMENTS.values())

    found_html = set()
    for path in sorted(nist_dir.iterdir()):
        if path.name == "retrieval_manifest.json":
            continue
        assert path.suffix in {".html", ".csv"}, f"Unexpected NIST artifact: {path.name}"
        prefix, element = path.stem.split("_", 1)
        assert prefix in {"astar", "estar"}, f"Unexpected NIST prefix: {path.name}"
        assert element in allowed_names, f"Unapproved NIST element table: {path.name}"
        if path.suffix == ".html":
            found_html.add(path.name)

    assert found_html == manifest_html


def test_compliance_gate_blocks_private_paths_and_machine_paths(tmp_path: Path):
    (tmp_path / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Clean Project\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    assert audit_directory(tmp_path) == []

    (tmp_path / "data").mkdir()
    (tmp_path / "data/raw_scan.txt").write_text("1 2\n", encoding="utf-8")
    errs = audit_directory(tmp_path)
    assert any("Forbidden path" in e for e in errs)

    (tmp_path / "data/raw_scan.txt").unlink()
    (tmp_path / "data").rmdir()
    local_str = "/" + "Users/" + "alice/secret_dir/out.json"
    (tmp_path / "README.md").write_text(f"Path: {local_str}\n", encoding="utf-8")
    errs2 = audit_directory(tmp_path)
    assert any("machine-local-path" in e for e in errs2)
