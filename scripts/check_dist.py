"""Validate the exact archives destined for the default public publication job."""
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tarfile
import zipfile

ALLOWED_DEFAULT_BINS = {
    "rattlecv/_bin/cvpipe",
    "rattlecv/_bin/cvextra",
    "rattlecv/_bin/cvgui",
    "rattlecv/_bin/librcv.so",
}
FORBIDDEN_PATH_RE = re.compile(r"(?:^|/)(?:cvnonfree|test_[^/]+\.py|[^/]+_test\.py)$")


def _check_input_binaries(binaries: Path) -> None:
    if (binaries / "cvnonfree").exists():
        raise ValueError(f"Default distribution input directory must not contain cvnonfree: {binaries}")
    cvextra = binaries / "cvextra"
    if not cvextra.is_file():
        raise ValueError(f"Missing cvextra binary in {binaries}")
    # Live protocol negative check: default cvextra must reject reserved nonfree opcode 60001.
    probe = subprocess.run(
        [str(cvextra)],
        input=struct.pack("<HH", 60001, 0),
        capture_output=True,
        timeout=10,
    )
    if probe.returncode == 0:
        raise ValueError("Default cvextra unexpectedly accepted reserved nonfree opcode 60001")


def check(binaries: Path, dist: Path) -> None:
    _check_input_binaries(binaries)
    wheel, = dist.glob("*-manylinux_2_28_x86_64.whl")
    source, = dist.glob("*.tar.gz")
    if set(dist.iterdir()) != {wheel, source}:
        raise ValueError("Unexpected distribution files")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive entries found in wheel")

        bin_entries = {p for p in names if p.startswith("rattlecv/_bin/")}
        if bin_entries != ALLOWED_DEFAULT_BINS:
            raise ValueError(
                f"Unexpected rattlecv/_bin contents in default wheel: "
                f"extra={sorted(bin_entries - ALLOWED_DEFAULT_BINS)}, "
                f"missing={sorted(ALLOWED_DEFAULT_BINS - bin_entries)}"
            )

        for p in names:
            if FORBIDDEN_PATH_RE.search(p) or p.startswith("nonfree/") or "/nonfree/" in p:
                raise ValueError(f"Forbidden test or nonfree artifact in default wheel: {p}")

        for name in ("cvpipe", "cvextra", "cvgui", "librcv.so"):
            path = f"rattlecv/_bin/{name}"
            expected = (Path("build") if name == "librcv.so" else binaries) / name
            if archive.read(path) != expected.read_bytes():
                raise ValueError(f"Binary mismatch: {name}")

        reg_path = "rattlecv/_assets/algorithm_registry.json"
        if reg_path not in names:
            raise ValueError(f"Missing {reg_path} in wheel")
        reg = json.loads(archive.read(reg_path).decode("utf-8"))
        if reg.get("default_nonfree_enabled") is not False or reg.get("restricted_algorithms"):
            raise ValueError("Default wheel registry must have default_nonfree_enabled=False and empty restricted_algorithms")
        if "__nonfree_test_fixture__" in reg.get("entries", {}):
            raise ValueError("Test fixture leaked into packaged algorithm registry")

        for name in ("LICENSE", "NOTICE"):
            if not any(p.endswith("/" + name) for p in names):
                raise ValueError(f"Missing {name} in wheel")

    with tarfile.open(source) as archive:
        sdist_names = archive.getnames()
        if any("/_bin/" in p or p.endswith(".so") or p.endswith("/cvnonfree") for p in sdist_names):
            raise ValueError("Source archive contains native or nonfree binaries")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
