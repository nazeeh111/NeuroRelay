"""Cross-check the distribution and each exported timeline against its receipt."""

import base64
import gzip
import json
import subprocess
from pathlib import Path

from .analyze import SOURCES, require
from .evidence import digest, read, weights
from .ledger import records
from .probe import groups

PAGES = {
    "replay": ("study", 580),
    "startup": ("paired", 480),
    "packets": ("guard", 352),
    "timing": ("dose", 468),
    "reaching": ("reaching", 679),
    "transfer": ("transfer", 388),
    "handoff": ("handoff", 618),
    "feedback": ("feedback", 819),
}
FORBIDDEN = {
    ".h5",
    ".nwb",
    ".npy",
    ".hdf5",
    ".pkl",
    ".pickle",
    ".mat",
    ".csv",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".log",
    ".whl",
    ".parquet",
    ".pem",
    ".key",
    ".pyc",
}


def check_tree(root):
    files = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    models = set()
    paths = set()
    for k in (*SOURCES, *sorted(groups())):
        path = root / k if k in SOURCES else root / "reaching" / k
        md = read(path / "decoder.json")
        require(md["cohort"] == k, "mismatched checkpoint metadata")
        weights(path, md)
        models.update(
            str(path / name)
            for name in ("decoder.npz", "kalman.npz", "mlp.npz", "spint.npz")
        )
    for name in files:
        if not name:
            continue
        p = Path(name)
        require(
            not any(
                q.lower().startswith(".env")
                or q in ("private", "work", "runs", "data", "__pycache__")
                for q in p.parts
            ),
            "private path",
        )
        require(
            p.suffix.lower() not in FORBIDDEN and not p.is_symlink(),
            "unsafe member " + name,
        )
        if p.suffix.lower() == ".npz":
            paths.add(name)
        if p.suffix.lower() == ".gz":
            require(
                p.name
                in (
                    "windows.json.gz",
                    "report.json.gz",
                    "session-metrics.csv.gz",
                    "source.tar.gz",
                ),
                "unexpected compressed file",
            )
    require(models == paths, "model inventory")
    return len(models)


def read_page(name):
    html = Path(name + ".html").read_text()
    require((Path("viewer") / "app.js").read_text() in html, "viewer runtime drift")
    require((Path("viewer") / "OFL.txt").read_text() in html, "font notice missing")
    encoded = html.split('<script id="payload" type="application/octet-stream">', 1)[
        1
    ].split("</script>", 1)[0]
    return json.loads(gzip.decompress(base64.b64decode(encoded, validate=True)))


def reference(folder):
    meta = read(folder / "receipt.json")
    _, report = records(folder)
    b = gzip.decompress((folder / "windows.json.gz").read_bytes())
    require(digest(b) == meta["files"]["windows.json"], "source drift")
    return meta, report, json.loads(b)


def compare(name, root):
    stage, target = PAGES[name]
    public = read_page(name)
    count = 0
    if stage not in ("study", "reaching"):
        meta, full, blocks = reference(root / stage)
    if stage == "paired":
        more, interventions, injected = reference(root / "stress")
    for key, pack in public.items():
        d = pack["report"]
        require(d["cohort"] == key and d["stage"] == stage, "incorrect cohort label")
        base = root / key if key in SOURCES else root / "reaching" / key
        source = read(base / "receipt.json")
        require(pack.get("checkpoint", pack["receipt"]) == source, "weight reference")
        if stage in ("study", "reaching"):
            meta, original, blocks = reference(base)
            require(d == original and blocks == pack["windows"], "changed primary page")
        else:
            _, original = records(base)
            for field in (
                "train",
                "test",
                "model",
                "thresholds",
                "learning",
                "input_digest",
                "source_audit",
            ):
                require(
                    d.get(field) == original.get(field),
                    "incorrect model or data linkage",
                )
            if stage == "dose":
                expected = {}
                for family, rows in full[key]["results"].items():
                    for v in rows:
                        short = v["policy"]
                        code = ("startup_" if family == "startup" else "") + short
                        src = f"{key}/{family}/{v['run']}/natural/{short}"
                        expected[v["run"], "natural", code] = {
                            **v,
                            "policy": code,
                            "source_key": src,
                        }
            else:
                rows = full[key]
                if stage == "paired":
                    rows = rows + interventions[key]
                    require(pack["injections"] == more, "wrong stress source")
                expected = {(v["run"], v["fault"], v["policy"]): v for v in rows}
            require(len(expected) == len(d["results"]), "missing viewer outcome")
            for row in d["results"]:
                ident = (row["run"], row["fault"], row["policy"])
                require(row == expected.pop(ident), "incorrect displayed outcome")
                compact = "/".join(ident)
                if compact in pack["windows"]:
                    table = (
                        injected
                        if stage == "paired" and row["fault"] != "natural"
                        else blocks
                    )
                    source_key = row.get("source_key", key + "/" + compact)
                    require(
                        table.pop(source_key) == pack["windows"][compact],
                        "incorrect window record",
                    )
            require(not expected, "incomplete displayed results")
        require(pack["receipt"] == meta, "incorrect viewer provenance")
        count += len(pack["windows"])
    if stage not in ("study", "reaching"):
        require(not blocks, "unassigned timeline")
    if stage == "paired":
        require(not injected, "unassigned stress scenario")
    require(count == target, "timeline count mismatch")
    return count


if __name__ == "__main__":
    root = Path("results")
    print(check_tree(root), "parameter-only checkpoints", flush=True)
    for name in PAGES:
        print(name, compare(name, root), "timelines", flush=True)
