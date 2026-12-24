"""Validate the exact archives destined for the publication job."""
from pathlib import Path
import sys
import tarfile
import zipfile


def check(binaries, dist):
    wheel, = dist.glob("*-manylinux_2_28_x86_64.whl")
    source, = dist.glob("*.tar.gz")
    if set(dist.iterdir()) != {wheel, source}:
        raise ValueError("Unexpected distribution files")
    with zipfile.ZipFile(wheel) as archive:
        for name in ("cvpipe", "cvextra", "cvgui", "librcv.so"):
            path = f"rattlecv/_bin/{name}"
            expected = (Path("build") if name == "librcv.so" else binaries) / name
            if archive.namelist().count(path) != 1 or archive.read(path) != expected.read_bytes():
                raise ValueError(f"Binary mismatch: {name}")
        for name in ("LICENSE", "NOTICE"):
            if not any(p.endswith("/" + name) for p in archive.namelist()):
                raise ValueError(f"Missing {name} in wheel")
    with tarfile.open(source) as archive:
        if any("/_bin/" in p or p.endswith(".so") for p in archive.getnames()):
            raise ValueError("Source archive contains native binaries")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
