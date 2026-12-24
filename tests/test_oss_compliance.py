"""Tests for clean-room OSS compliance gate."""

from __future__ import annotations

from pathlib import Path

from scripts.audit_oss_compliance import audit_directory


def test_current_repository_passes_clean_room_audit():
    root = Path(__file__).resolve().parents[1]
    assert audit_directory(root) == []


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
