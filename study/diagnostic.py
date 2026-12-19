"""Post-hoc denominator sensitivity on untouched FALCON M1-B recordings."""

import json
from pathlib import Path

import numpy as np

from neurorelay import open_session

from .partition import prepare, split
from .replay import play


def errors(y, p, mask):
    t = y[mask]
    if not len(t):
        raise ValueError("empty evaluation interval")
    return dict(
        n=len(t),
        mse=float(np.mean((p[mask] - t) ** 2)),
        variance=float(np.mean((t - t.mean(0)) ** 2)),
    )


def main():
    rows = []
    root = Path("results/m1b")
    receipt = json.loads((root / "report.json").read_text())
    floor = receipt["thresholds"]["floor"]
    for _, asset in enumerate(split("m1b")[1]):
        run = prepare("m1b", asset)
        engine = open_session(
            root, policy="relay", cohort="m1b", channel_key=run.channel_key
        )
        out = play(run, engine)
        ref = next(
            v
            for v in receipt["results"]
            if v["policy"] == "relay"
            and v["run"] == run.key
            and v["fault"] == "natural"
        )
        np.testing.assert_allclose(
            ref["offline_r2"], out.stats["offline_r2"], atol=1e-7
        )
        if out.stats["missing"] or out.stats["labels"]:
            raise ValueError("timing or new label differences must be accounted for")

        def score(row):
            i = slice(row["start"], row["end"])
            return errors(run.y[i], out.pred[i], run.mask[i])

        for x, y in zip(out.windows, out.windows[1:]):
            if (
                x["quality"] is not None
                and y["quality"] is not None
                and x["quality"] >= floor > y["quality"]
                and max(y["raw"] + y["corrected"]) <= 1
            ):
                before = score(x)
                after = score(y)
                rows.append(
                    dict(run=run.key, start=y["start"], before=before, after=after)
                )
    result = {"floor": floor, "cases": rows}
    for n in (50, 100, 150, 200, 250):
        valid = [v for v in rows if min(v["before"]["n"], v["after"]["n"]) >= n]
        higher = [v for v in valid if v["after"]["mse"] > v["before"]["mse"]]
        result[f"at_least_{n}"] = dict(all=len(valid), mse_also_increased=len(higher))
    Path("runs").mkdir(exist_ok=True)
    Path("runs/diagnostic.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
