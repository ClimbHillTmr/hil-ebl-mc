#!/usr/bin/env python3
"""Fail-closed clean-room open-source compliance gate for HIL-EBL-MC.

Verifies:
1. Clean-room Git history isolation (single orphan root lineage when inside a Git repo).
2. Zero private raw data files, crystallography dumps, credentials, or machine-local paths.
3. Zero blocked token digests across every tracked file and reachable Git blob.
4. Valid MIT LICENSE and 100% resolving relative Markdown links.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys

FORBIDDEN_PATH_RE = re.compile(
    r"(^|/)(data|papers|\.local|\.private|\.agents|\.claude|\.agent-sync)/"
    r"|\.(cif|raw|jip|wmf|xrr|pem|key|p12|pfx|sqlite|db)$"
    r"|(^|/)\.env(\.|$)",
    re.IGNORECASE,
)

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[bytes]]] = [
    ("private-key", re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "credential-token",
        re.compile(
            rb"\b(?:gh[pousr]_[A-Za-z0-9_]{30,}|github_pat_[A-Za-z0-9_]{40,}"
            rb"|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{32,})"
        ),
    ),
    (
        "machine-local-path",
        re.compile(rb"/(?:Users|home)/[A-Za-z0-9_.-]+/|[A-Z]:\\Users\\[A-Za-z0-9_.-]+\\"),
    ),
    ("local-hostname", re.compile(rb"@[A-Za-z0-9_-]+\.local\b")),
]

# One-way SHA-256 digests of non-public research identifiers (prevents disclosing
# internal keywords in the audit script itself while guaranteeing zero leakage).
BLOCKED_TOKEN_SHA256: frozenset[str] = frozenset(
    {
        "b3fa4bd40396605e7075be96b200fd61d7ebfb123be0f85a6f6b4b3847010857",
        "1df20329b0366c2276a4ef962c8ed8bc97319b0b4aa242646b9fb12f01909792",
        "28e729795b0eb2d1ef832f4ff988565bc23cf5ff5461489fb7c1f9c23b92820d",
        "0488e767b56b38595f0fb973361fd04616ee52e45f4619574a7fd1a545869be7",
        "cb161bf0f2d4df29fb2bc24354ab4551fd8084d1a38ed895e0b484664026b420",
        "06be0d7c3f054dc79ff6b0502cf1280c8cb6d6e616301b9575df4c8c71e67289",
        "ea74fc012e90cf8f7ee02a89811fc60205c65c52b5bbbe3a010fb438a62e0c9b",
        "c361fb22fd18962403f672626149b120e3f47043d673871c77eb490e37fcbb8f",
        "871be1f871bb62df5802cd724ab804556565694e9d3877b747ee516913783d03",
        "3dc12d394bf400148305a5c227323ef6d2b4536f72c4fc1743a04cb71e158c36",
        "109356e16859705c9487774f0760072a6168a7d0ab73018725bd90a2a98ca592",
        "ed0951f3361e805011a4706e1ae8b989d68e0cc0741955e65178223d97009cc8",
        "5f9b4c97983fdad61f0d876f2a2a82ab9277f6fd08703945759337f4c912cf31",
        "690f67921087c079c6d4137927be383b41f7f103d1431bf12be9aa8b6c7b4be2",
    }
)

TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_+.-]{3,}")
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")


def _scan_bytes(label: str, raw: bytes, errors: list[str]) -> None:
    for rule, pat in FORBIDDEN_PATTERNS:
        if pat.search(raw):
            errors.append(f"{label}: matched forbidden pattern [{rule}]")
    if b"\x00" in raw:
        return
    text = raw.decode("utf-8", errors="ignore")
    for tok in TOKEN_SPLIT_RE.findall(text):
        digest = hashlib.sha256(tok.lower().encode("utf-8")).hexdigest()
        if digest in BLOCKED_TOKEN_SHA256:
            errors.append(f"{label}: matched blocked proprietary token digest")
            break


def audit_directory(root: Path) -> list[str]:
    errors: list[str] = []
    for req in ("LICENSE", "README.md", "pyproject.toml"):
        if not (root / req).is_file():
            errors.append(f"Missing required root file: {req}")

    lic = root / "LICENSE"
    if lic.is_file() and "MIT License" not in lic.read_text(encoding="utf-8", errors="ignore"):
        errors.append("LICENSE must contain MIT License text")

    files_checked = 0
    for path in sorted(root.rglob("*")):
        if ".git" in path.parts or ".pytest_cache" in path.parts or ".ruff_cache" in path.parts:
            continue
        if "__pycache__" in path.parts or path.is_dir():
            continue
        rel = path.relative_to(root).as_posix()
        if FORBIDDEN_PATH_RE.search(rel):
            errors.append(f"Forbidden path in tree: {rel}")
            continue
        _scan_bytes(rel, path.read_bytes(), errors)
        files_checked += 1

        if path.suffix.lower() == ".md":
            content = path.read_text(encoding="utf-8", errors="ignore")
            for target in MD_LINK_RE.findall(content):
                target = target.strip()
                if not target or target.startswith(("http://", "https://", "mailto:")):
                    continue
                if not (path.parent / target).resolve().exists():
                    errors.append(f"Broken relative link in {rel}: {target}")

    git_dir = root / ".git"
    if git_dir.exists():
        roots = (
            subprocess.check_output(["git", "-C", str(root), "rev-list", "--max-parents=0", "HEAD"])
            .decode("utf-8")
            .strip()
            .splitlines()
        )
        if len(roots) != 1:
            errors.append(f"Expected 1 clean-room root commit, found {len(roots)}")
        log_bytes = subprocess.check_output(
            ["git", "-C", str(root), "log", "--format=%H%x09%ae%x09%ce%x09%B", "HEAD"]
        )
        _scan_bytes("git-commit-log", log_bytes, errors)

        objs = (
            subprocess.check_output(["git", "-C", str(root), "rev-list", "--objects", "HEAD"])
            .decode("utf-8", errors="ignore")
            .splitlines()
        )
        for line in objs:
            parts = line.split(" ", 1)
            sha = parts[0]
            obj_path = parts[1] if len(parts) > 1 else ""
            if obj_path and FORBIDDEN_PATH_RE.search(obj_path):
                errors.append(f"Forbidden historical Git path: {obj_path}")
            kind = (
                subprocess.check_output(["git", "-C", str(root), "cat-file", "-t", sha])
                .decode("utf-8")
                .strip()
            )
            if kind == "blob":
                blob = subprocess.check_output(["git", "-C", str(root), "cat-file", "blob", sha])
                _scan_bytes(f"git-blob:{sha[:8]}", blob, errors)

    if files_checked == 0:
        errors.append("No files checked")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    errors = audit_directory(args.root.resolve())
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print(f"Clean-room OSS compliance audit PASSED for {args.root.name} (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
