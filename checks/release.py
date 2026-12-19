"""Check links, paper bindings, totals and public delivery from the Git repository."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import re
import subprocess
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check_links(paths, before_pdf):
    internal = 0
    for source in sorted(p for p in paths if p.suffix == ".md"):
        text = source.read_text()
        for ref in re.findall(r"\]\(([^)\s]+)\)", text):
            if ref.startswith("https://"):
                continue
            target = unquote(ref.split("#", 1)[0])
            if not target:
                continue
            p = (source.parent / target).resolve()
            require(p.is_relative_to(ROOT), f"non-project reference in {source}")
            if p == ROOT / "paper/main.pdf" and before_pdf:
                continue
            require(
                p in paths or (p.is_dir() and any(x.is_relative_to(p) for x in paths)),
                f"broken {source.name} link to {target}",
            )
            internal += 1
    return internal


def manuscript(paths):
    source = ROOT / "paper/source.tar.gz"
    with tarfile.open(source, "r:gz") as archive:
        members = archive.getmembers()
        require(
            len(members) == len({p.name for p in members}), "duplicate paper member"
        )
        included = set()
        for member in members:
            path = source.parent / member.name
            require(
                member.isfile()
                and not Path(member.name).is_absolute()
                and ".." not in Path(member.name).parts,
                "unsafe member",
            )
            require(
                path in paths
                and path.suffix in (".tex", ".pdf")
                and path != ROOT / "paper/main.pdf",
                "unexpected source member",
            )
            require(
                path.read_bytes() == archive.extractfile(member).read(),
                f"stale paper file {path.name}",
            )
            included.add(member.name)
    full = (source.parent / "main.tex").read_text()
    wanted = {"main.tex"}
    for name in re.findall(r"\\input\{(.*?)\}", full):
        wanted.add(name if name.endswith(".tex") else name + ".tex")
    wanted.update(
        "figures/" + name + ".pdf" for name in re.findall(r"\\panel\{(.*?)\}", full)
    )
    require(wanted == included, "unreferenced or missing manuscript inputs")
    require(
        "NeuroRelay" not in re.sub(r"https://\S+", "", full), "project branding in body"
    )
    refs = (source.parent / "references.tex").read_text()
    keys = re.findall(r"\\bibitem\{(.*?)\}", refs)
    cited = {
        item.strip()
        for cs in re.findall(r"\\cite\{(.*?)\}", full)
        for item in cs.split(",")
    }
    require(set(keys) == cited and len(keys) == len(set(keys)), "citation inventory")
    require(
        all(r"\href{https://" in item for item in refs.split(r"\bibitem")[1:]),
        "missing reference URL",
    )
    return len(keys), len(wanted), hashlib.sha256(source.read_bytes()).hexdigest()


def independent_scores(rows, root):
    """Recalculate the new date estimates and four-animal bounds without study code."""
    d = json.loads((root / "feedback/summary.json").read_text())
    data = defaultdict(list)
    for r in rows:
        if r["stage"] == "feedback":
            data[r["policy"], r["series"], r["date"]].append(float(r["r2"]))
    by_day = defaultdict(list)
    for (policy, series, date), values in data.items():
        by_day[policy, series].append(fmean(values))
    require(len(by_day) == 70, "missing clipped policies or tasks")
    animals = defaultdict(list)
    for (policy, series), dates in by_day.items():
        score = fmean(dates)
        ref = d["groups"][series]["totals"][policy]["r2"]["mean"]
        require(math.isclose(score, ref, abs_tol=1e-10), "date mean")
        if "-" in series:
            animals[policy, series[0]].append(score)

    def bounds(x):
        require(len(x) == 4, "missing cursor animal")
        exact = sorted(fmean(v) for v in itertools.product(x, repeat=4))

        def percentile(q):
            r = q * (len(exact) - 1)
            lo = math.floor(r)
            return exact[lo] + (r - lo) * (exact[lo + 1] - exact[lo])

        return (percentile(0.025), percentile(0.975))

    def check(x, ref):
        require(math.isclose(fmean(x), ref["mean"], abs_tol=1e-10), "animal mean")
        require(
            all(
                abs(a - b) < 1e-10
                for a, b in zip(bounds(x), ref["interval"], strict=True)
            ),
            "animal bounds",
        )

    require(len(animals) == 28, "animal-policy coverage")
    means = {
        policy: [fmean(animals[policy, k]) for k in "CJMT"]
        for policy in d["animal_quality"]
    }
    for policy, values in means.items():
        check(values, d["animal_quality"][policy])
        if policy != "no_request":
            delta = [n - v for n, v in zip(means["no_request"], values)]
            check(delta, d["cursor"]["no_request_minus_" + policy]["effects"]["r2"])
    print("Independently reproduced 70 series means and 13 exact four-animal intervals")


def accounting():
    root = ROOT / "results"
    d = json.loads((root / "accounting.json").read_text())
    total = d["total"]
    with gzip.open(root / "session-metrics.csv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    checks = json.loads((root / "verify.json").read_text())
    require(
        len(rows) == total["comparisons"] == checks["session_rows"], "outcome count"
    )
    require(
        len({(r["series"], r["recording"]) for r in rows}) == total["recordings"],
        "test identity",
    )
    for k in (
        "requests",
        "calibration_s",
        "occupied_s",
        "unfilled_s",
        "abstentions",
        "deadline_misses",
        "missing",
        "downtime_s",
        "labels",
        "updates",
        "unknown",
        "harmful",
    ):
        for stage, table in [("", total), *d["stages"].items()]:
            s = sum(float(v[k]) for v in rows if not stage or v["stage"] == stage)
            require(
                abs(s - table[k]) < 1e-6, "different " + k + " in " + (stage or "all")
            )
    for r in rows:
        require(
            abs(
                int(r["requests"]) * 20
                - float(r["occupied_s"])
                - float(r["unfilled_s"])
            )
            < 1e-6,
            "unreconciled row",
        )
    for file in ("README.md", "results/README.md", "paper/main.tex"):
        text = (ROOT / file).read_text()
        require(format(len(rows), ",") in text, f"stale denominator in {file}")
    independent_scores(rows, root)
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--before-pdf",
        action="store_true",
        help="allow the paper PDF to be absent while typesetting",
    )
    args = p.parse_args()
    files = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        .decode()
        .split("\0")
    )
    paths = {ROOT / name for name in files if name}
    require(
        all(f.is_file() and not f.is_symlink() for f in paths), "missing or linked file"
    )
    print(check_links(paths, args.before_pdf), "local links checked")
    keys, members, checksum = manuscript(paths)
    print(keys, "cited references,", members, "archived inputs, SHA-256", checksum)
    print(accounting(), "session rows checked independently against all stage totals")
    if not args.before_pdf:
        source = ROOT / "paper/main.pdf"
        require(
            source in paths and source.read_bytes().startswith(b"%PDF-"),
            "missing paper",
        )
        print("PDF SHA-256", hashlib.sha256(source.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
