"""Produce a deterministic source-only submission archive. No local helper files."""

import argparse
import gzip
import hashlib
import io
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANUSCRIPT = (
    "main",
    "abstract",
    "references",
    "benchmark",
    "startup",
    "guard",
    "costs",
    "faults",
    "external",
    "gaps",
    "handoff",
    "feedback",
)
FIGURES = ("contrasts", "miss", "startup", "animals")
EPOCH = 1797638400


def archive():
    files = [f"{n}.tex" for n in MANUSCRIPT] + [f"figures/{n}.pdf" for n in FIGURES]
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9) as z:
        with tarfile.open(fileobj=z, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for name in files:
                src = HERE / name
                if src.is_symlink() or not src.resolve().is_relative_to(HERE):
                    raise ValueError("invalid source member")
                data = src.read_bytes()
                if name.endswith(".tex"):
                    text = data.decode()
                    if any(
                        x in text
                        for x in (
                            "/Users/",
                            "/home/",
                            "\\write18",
                            "\\immediate",
                            "\\openout",
                            "\\includeonly",
                            "TODO",
                            "FIXME",
                        )
                    ):
                        raise ValueError(f"inspect {name} before bundling")
                elif not data.startswith(b"%PDF-"):
                    raise ValueError("not a PDF drawing")
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o644
                info.mtime = EPOCH
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path, nargs="?", default=HERE / "source.tar.gz")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    b = archive()
    if args.check:
        # Header compression can differ across Python/zlib distributions.
        if gzip.decompress(args.destination.read_bytes()) != gzip.decompress(b):
            raise SystemExit("source archive is stale")
        b = args.destination.read_bytes()
    else:
        args.destination.write_bytes(b)
    print(hashlib.sha256(b).hexdigest(), args.destination.name)
