"""Opt-in restricted/nonfree algorithm management and machine-readable algorithm registry.

Design principles:
- Maturity (main / contrib / experimental) is tracked separately from distribution status
  (unreviewed / review_pending / restricted).
- Unreviewed entries are NEVER marked patent_free or cleared.
- nonfree_enabled() probes the actual optional cvnonfree backend binary via its capability
  handshake (opcode 1 -> b"RCVNF001"); setting a runtime environment variable alone can
  never fabricate nonfree capability.
- Default builds do not ship cvnonfree and do not disable any unconfirmed real operators.
"""

from __future__ import annotations

import copy
import json
import os
import struct
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
_REGISTRY_PATH = Path(__file__).resolve().parent / "_assets" / "algorithm_registry.json"
_HANDSHAKE_BANNER = b"RCVNF001"
_OP_HANDSHAKE = 1
_OP_TEST_FIXTURE = 60001
_REGISTRY_CACHE: Optional[Dict[str, Any]] = None


class NonFreeAlgorithmError(RuntimeError):
    """Raised when a restricted algorithm is invoked without an enabled nonfree backend."""


def _load_registry() -> Dict[str, Any]:
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is None:
        with _REGISTRY_PATH.open("r", encoding="utf-8") as fh:
            _REGISTRY_CACHE = json.load(fh)
    return _REGISTRY_CACHE


def _backend_file(path: Path) -> bool:
    """Treat inaccessible optional binaries, including stale WSL links, as absent."""
    try:
        return path.is_file()
    except OSError:
        return False


def _nonfree_cmd() -> Optional[List[str]]:
    custom = os.environ.get("RATTLECV_NONFREE_BIN")
    if custom:
        p = Path(custom)
        if os.name != "nt":
            return [str(p)] if _backend_file(p) else None
        if custom.startswith("/"):
            distro = os.environ.get("RATTLECV_WSL", "Ubuntu-24.04")
            return ["wsl", "-d", distro, "--", custom]
        return [str(p)] if _backend_file(p) else None

    bundled = Path(__file__).resolve().parent / "_bin" / "cvnonfree"
    if os.name != "nt" and _backend_file(bundled):
        return [str(bundled)]

    # Development checkout fallback (only if explicitly built via --//nonfree:enable_nonfree=true)
    local_bin = ROOT / "bazel-bin" / "nonfree" / "cvnonfree"
    if os.name == "nt":
        if not _backend_file(local_bin):
            return None
        distro = os.environ.get("RATTLECV_WSL", "Ubuntu-24.04")
        drive = ROOT.drive.rstrip(":").lower()
        rest = ROOT.as_posix().split(":", 1)[1]
        return ["wsl", "-d", distro, "--", f"/mnt/{drive}{rest}/bazel-bin/nonfree/cvnonfree"]
    return [str(local_bin)] if _backend_file(local_bin) else None


def _probe_nonfree_backend(cmd: Optional[List[str]]) -> bool:
    if not cmd:
        return False
    try:
        proc = subprocess.run(
            cmd,
            input=struct.pack("<HH", _OP_HANDSHAKE, 0),
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and proc.stdout == _HANDSHAKE_BANNER


def nonfree_enabled() -> bool:
    """Return True when the selected backend passes the capability handshake.

    The handshake checks protocol compatibility. It does not authenticate a custom executable.
    """
    return _probe_nonfree_backend(_nonfree_cmd())


def algorithm_info(name: str) -> Dict[str, Any]:
    """Return structured metadata for a public RattleCV symbol or registered algorithm.

    Distinguishes build availability, distribution/patent review status, maturity, and
    formal verification scope (never deriving functional correctness from memory safety).
    """
    reg = _load_registry()
    entries = reg.get("entries", {})
    if name not in entries:
        raise KeyError(f"Unknown RattleCV symbol or algorithm: {name!r}")
    info = copy.deepcopy(entries[name])
    info["name"] = name
    enabled = nonfree_enabled()
    info["available"] = enabled if info.get("requires_nonfree", False) else True
    info["nonfree_backend_enabled"] = enabled
    return info


def list_algorithms(
    *,
    kind: Optional[str] = None,
    status: Optional[str] = None,
    maturity: Optional[str] = None,
) -> List[str]:
    """List registered RattleCV symbols filtered by optional kind, distribution status, or maturity."""
    reg = _load_registry()
    out: List[str] = []
    for name, entry in reg.get("entries", {}).items():
        if kind is not None and entry.get("kind") != kind:
            continue
        if status is not None and entry.get("distribution_status") != status:
            continue
        if maturity is not None and entry.get("maturity") != maturity:
            continue
        out.append(name)
    return out


def _require_nonfree(name: str, reason: str = "") -> List[str]:
    cmd = _nonfree_cmd()
    if not _probe_nonfree_backend(cmd):
        detail = f" ({reason})" if reason else ""
        raise NonFreeAlgorithmError(
            f"Algorithm {name!r} requires the optional RattleCV nonfree backend{detail}. "
            "Default builds do not include restricted implementations. "
            "Ensure you hold any required third-party patent/commercial license, then rebuild "
            "locally with `bazel build --//nonfree:enable_nonfree=true //nonfree:cvnonfree` "
            "(or `RATTLECV_ENABLE_NONFREE=1 bash scripts/build-wheel.sh`)."
        )
    assert cmd is not None
    return cmd


def _call_nonfree_test_fixture(data: bytes) -> bytes:
    """Test-only patent-free fixture exercising the optional cvnonfree isolation boundary.

    Not part of the public user API; verifies pre-IPC gating, handshake, and op 60001 execution.
    """
    raw = bytes(data)
    if not (1 <= len(raw) <= 4096):
        raise ValueError("fixture input length must be in [1, 4096]")
    cmd = _require_nonfree("__nonfree_test_fixture__", "test-only isolation fixture")
    # Protocol: op (u16), n (u16), data (n bytes), terminator 0 (u16)
    payload = struct.pack("<HH", _OP_TEST_FIXTURE, len(raw)) + raw + struct.pack("<H", 0)
    proc = subprocess.run(cmd, input=payload, capture_output=True, timeout=10)
    if proc.returncode != 0 or len(proc.stdout) != len(raw):
        raise RuntimeError(
            f"cvnonfree fixture failed (rc={proc.returncode}, len={len(proc.stdout)}): "
            f"{proc.stderr.decode(errors='replace')}"
        )
    return proc.stdout
