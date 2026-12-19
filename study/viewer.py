"""Build a single offline document from verified aggregate summaries."""

import argparse
import base64
import gzip
import json
from pathlib import Path

from .analyze import SOURCES
from .evidence import verify
from .recordings import MANIFEST, files, session


def timing(root):
    """Use published screen names while retaining each receipt's original row key."""
    from .analyze import audit_row, require
    from .dose import ARMS, MODELS
    from .evidence import read, verify_windows
    from .ledger import records as source
    from .paired_analysis import inputs
    from .probe import groups

    receipt, blobs = inputs(root / "dose")
    reports = json.loads(blobs["report.json"])
    traces = json.loads(blobs["windows.json"])
    result = {}
    for k in ("m2", "m1a", "m1b", *sorted(groups())):
        directory = root / k if k in SOURCES else root / "reaching" / k
        _, d = source(directory)
        rows = []
        windows = {}
        expected = {
            (x["run"], family, policy)
            for x in d["test"]
            for family in MODELS
            for policy in ARMS
        }
        for family in MODELS:
            for v in reports[k]["results"][family]:
                identity = (v["run"], family, v["policy"])
                require(identity in expected and v["cohort"] == k, "timing coverage")
                expected.remove(identity)
                audit_row(v)
                tag = ("startup_" if family == "startup" else "") + v["policy"]
                key = f"{k}/{family}/{v['run']}/natural/{v['policy']}"
                if v["policy"] in ("relay", "delayed"):
                    windows[v["run"] + "/natural/" + tag] = traces.pop(key)
                rows.append({**v, "source_key": key, "policy": tag})
        require(not expected, "incomplete matched replay")
        d.update(stage="dose", results=rows)
        verify_windows(
            {
                **d,
                "results": [
                    v for v in rows if v["policy"].endswith(("relay", "delayed"))
                ],
            },
            windows,
        )
        result[k] = dict(
            receipt=receipt,
            checkpoint=read(directory / "receipt.json"),
            report=d,
            windows=windows,
        )
    require(not traces, "unexpected timing trace")
    return result


def build(dirs, output, stage="study"):
    if stage == "feedback":
        from .feedback_analysis import bundles

        records = bundles(dirs[0])
    elif stage == "handoff":
        from .handoff_analysis import bundles

        records = bundles(dirs[0])
    elif stage == "dose":
        records = timing(dirs[0])
    elif stage == "paired":
        from .followup import bundles
        from .paired_analysis import package

        records = package(dirs[0])
        for k, item in bundles(dirs[0], "stress").items():
            records[k]["injections"] = item["receipt"]
            records[k]["windows"].update(item["windows"])
            records[k]["report"]["results"].extend(item["report"]["results"])
    elif stage == "transfer":
        from .followup import bundles

        records = bundles(dirs[0], "transfer")
    elif stage == "guard":
        from .guard_analysis import bundles

        records = bundles(dirs[0])
    else:
        records = {}
        for d in dirs:
            item = verify(d, stage=stage)
            key = item["report"]["cohort"]
            records[key] = item
    for key, item in records.items():
        if key not in SOURCES:
            from .probe import ARCHIVE, groups, parts

            item["source"] = ARCHIVE["dandiset"]
            item["assets"] = {parts(v)[1]: v for v in groups()[key]}
        else:
            item["source"] = MANIFEST[key]["dandiset"]
            item["assets"] = {session(v["path"]): v for v in files(key)}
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
    parser.add_argument("--output", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--trial", action="store_true")
    choice.add_argument("--paired", action="store_true")
    choice.add_argument("--reaching", action="store_true")
    choice.add_argument("--transfer", action="store_true")
    choice.add_argument("--guard", action="store_true")
    choice.add_argument("--dose", action="store_true")
    choice.add_argument("--handoff", action="store_true")
    choice.add_argument("--feedback", action="store_true")
    args = parser.parse_args()
    if args.reaching:
        from .probe import groups

        build(
            [args.input / "reaching" / key for key in sorted(groups())],
            args.output or Path("reaching.html"),
            "reaching",
        )
    elif args.feedback:
        build([args.input], args.output or Path("feedback.html"), "feedback")
    elif args.handoff:
        build([args.input], args.output or Path("handoff.html"), "handoff")
    elif args.dose:
        build([args.input], args.output or Path("timing.html"), "dose")
    elif args.transfer:
        build([args.input], args.output or Path("transfer.html"), "transfer")
    elif args.guard:
        build([args.input], args.output or Path("packets.html"), "guard")
    elif args.paired:
        build([args.input], args.output or Path("startup.html"), "paired")
    else:
        build(
            [args.input] if args.trial else [args.input / key for key in SOURCES],
            args.output or Path("replay.html"),
            "trial" if args.trial else "study",
        )
