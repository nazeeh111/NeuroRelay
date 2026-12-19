"""Check cross-archive identity, disjoint dates and source-level accounting."""

import json
from collections import defaultdict
from pathlib import Path

from .analyze import SOURCES, require
from .ledger import records
from .partition import split
from .probe import ARCHIVE, groups, parts
from .recordings import MANIFEST, files, session, validate_manifest


def inspect(root):
    validate_manifest()
    archives = {**MANIFEST, "cursor": ARCHIVE}
    items = [file for a in archives.values() for file in a["files"]]
    require(
        len(items) == len({v["sha256"] for v in items}) == 154,
        "duplicate source object",
    )
    require(
        all(x["license"] == "CC-BY-4.0" for x in archives.values()), "unknown terms"
    )
    used = defaultdict(set)
    result = {}
    test_files = 0
    for key in (*SOURCES, *sorted(groups())):
        external = key not in SOURCES
        directory = root / "reaching" / key if external else root / key
        run, report = records(directory)
        train, test = (groups()[key][:2], groups()[key][2:]) if external else split(key)
        subject = report["train"][0]["subject"]
        require(
            all(r["subject"] == subject for r in report["test"] + report["train"]),
            "changed subject",
        )
        train_dates = {v["run"][:8] for v in report["train"]}
        test_dates = {v["run"][:8] for v in report["test"]}
        require(
            len(train_dates) == 2 and max(train_dates) < min(test_dates),
            "unordered test dates",
        )
        require(
            not used[subject].intersection(train_dates | test_dates),
            "shared date between tasks",
        )
        used[subject].update(train_dates | test_dates)
        entry = dict(
            subject=subject,
            run=run,
            input_layout=report["model"]["order"],
            target_layout=report["model"]["targets"],
            input_digests=len(report["input_digest"]),
        )
        for stage, assets in (("train", train), ("test", test)):
            data = report[stage]
            names = [parts(v)[1] if external else session(v["path"]) for v in assets]
            require(names == [r["run"] for r in data], "unassigned recording")
            if stage == "train":
                require(names == report["model"]["dates"], "fitting provenance")
            entry[stage] = dict(
                recordings=names,
                dates=len({n[:8] for n in names}),
                bins=sum(v["bins"] for v in data),
                labels=sum(v["permitted"] for v in data),
                irregular=sum(v["interval_irregular"] for v in data),
                prefix_excluded=sum(v["prefix_bins"] for v in data),
                bytes=sum(v["bytes"] for v in assets),
            )
        entry["minival_files"] = 0 if external else len(files(key, "minival"))
        result[key] = entry
        test_files += len(test)
    require(len(used) == 7 and test_files == 117, "cohort count mismatch")
    return dict(
        manifest_objects=len(items),
        unique_hashes=len(items),
        subject_ids=len(used),
        series=result,
        total_test_files=test_files,
        test_animal_dates=sum(v["test"]["dates"] for v in result.values()),
        chronological_files=sum(
            len(v["test"]["recordings"]) + len(v["train"]["recordings"])
            for v in result.values()
        ),
        overlapping_dates_between_cursor_tasks=0,
    )


if __name__ == "__main__":
    root = Path("results")
    result = inspect(root)
    (root / "coverage.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print({k: v for k, v in result.items() if k != "series"})
