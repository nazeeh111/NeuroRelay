"""Build a single offline document from verified aggregate summaries."""

import argparse
import base64
import gzip
import json
from pathlib import Path

from .analyze import SOURCES
from .evidence import verify
from .recordings import MANIFEST, files, session


def build(dirs, output, stage="study"):
    records = {}
    for d in dirs:
        item = verify(d, stage=stage)
        key = item["report"]["cohort"]
        item["source"] = MANIFEST[key]["dandiset"]
        item["assets"] = {session(v["path"]): v for v in files(key)}
        records[key] = item
    src = Path(__file__).resolve().parents[1] / "viewer"

    def text(name):
        return (src / name).read_text()

    def code(buf):
        return base64.b64encode(buf).decode("ascii")

    payload = gzip.compress(
        json.dumps(records, allow_nan=False, separators=(",", ":")).encode(), mtime=0
    )
    font = code((src / "PublicSans.ttf").read_bytes())
    page = text("screen.html").replace(
        "__STYLE__", text("style.css").replace("__FONT__", font)
    )
    page = (
        page.replace("__OFL__", text("OFL.txt"))
        .replace("__BUNDLE__", code(payload))
        .replace("__SCRIPT__", text("app.js"))
    )
    output.write_text(page)
    print(
        output.name,
        output.stat().st_size,
        "bytes",
        sum(len(x["windows"]) for x in records.values()),
        "timelines",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("replay.html"))
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    build(
        [args.input] if args.trial else [args.input / key for key in SOURCES],
        args.output,
        "trial" if args.trial else "study",
    )
