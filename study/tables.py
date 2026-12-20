"""Regenerate manuscript rows and reject unknown or missing series."""

import json
from pathlib import Path

ROOT = Path("results")
PAPER = Path("paper")
KEYS = ("m1a", "m1b", "m2")
LABELS = ("M1-A", "M1-B", "M2")
GROUPS = (
    (
        ("single", "Single 240 ms average"),
        ("ols", "Least squares"),
        ("retain", "Frozen ridge"),
        ("kalman", "Kalman filter"),
        ("running", "Running moments"),
        ("align", "Always align"),
    ),
    (
        ("fixed", "Fixed at entry"),
        ("periodic", "Entry and every 300 s"),
        ("half", "Even files"),
        ("odd", "Odd files"),
        ("threshold", "Raw threshold"),
        ("cusum", "Cumulative excess"),
        ("full_fit", "Fixed, full fit"),
    ),
    (
        ("relay", "Ridge controller"),
        ("no_request", "Requests disabled"),
        ("no_align", "Alignment disabled"),
        ("unguarded", "No audit veto"),
        ("blind_fixed", "Fixed, labels withheld"),
        ("blind_relay", "Controller, labels withheld"),
    ),
    (
        ("mlp", "Frozen MLP"),
        ("mlp_running", "MLP, running"),
        ("mlp_fixed", "MLP, fixed"),
        ("mlp_relay", "MLP, controller"),
        ("mlp_no_request", "MLP, requests disabled"),
        ("spint", "Reduced SPINT"),
    ),
)
CONDITIONS = (
    ("loss", "Loss"),
    ("swap", "Permutation"),
    ("burst", "Corruption"),
    ("timing", "Timing"),
)


def read(stem):
    return json.loads((ROOT / (stem + ".json")).read_text())


def val(x, digits=3):
    if x is None:
        return "---"
    if round(x, digits) == 0:
        x = 0.0
    return f"${x:.{digits}f}$"


def bound(info, digits=3):
    if not info["ci"]:
        return "---"
    a, b = [0.0 if round(t, digits) == 0 else t for t in info["ci"]]
    return f"$[{a:.{digits}f},{b:.{digits}f}]$"


def table(filename, rows):
    s = ""
    for row in rows:
        s += r"\midrule" if row is None else " & ".join(str(t) for t in row) + r"\\"
        s += "\n"
    (PAPER / (filename + ".tex")).write_text(
        "\\newcommand{\\" + filename + "Rows}{%\n" + s + "}\n"
    )


def core(s):
    expected = {k for group in GROUPS for k, _ in group}
    values = [s[k]["totals"]["natural"] for k in KEYS]
    assert all(set(v) == expected for v in values)
    rows = []
    for group in GROUPS:
        if rows:
            rows.append(None)
        for name, label in group:
            row = [label]
            for v in values:
                cur = v[name]
                assert cur["calibration_s"] == 20 * cur["requests"]
                row.extend([val(cur["r2"]["mean"]), cur["requests"]])
            rows.append(row)
    table("benchmark", rows)


def costs(s, p):
    rows = []
    for k, label in zip(KEYS, LABELS):
        if rows:
            rows.append(None)
        old = s[k]["totals"]["natural"]
        for n, v in (
            ("Controller", old["relay"]),
            ("Fixed", old["fixed"]),
            ("Running", old["running"]),
            ("SPINT", old["spint"]),
            ("Startup", p[k]["totals"]["no_request"]),
        ):
            rows.append(
                [
                    label if n == "Controller" else "",
                    n,
                    round(v["calibration_s"]),
                    f"{v['downtime_s']:.2f}",
                    v["missing"],
                    val(v["cpu_ms"]),
                    val(v["max_p99_ms"]),
                    val(v["max_ms"], 1),
                    round(v["cost_s"]),
                ]
            )
    table("costs", rows)


def startup(p):
    rows = []
    for k, label in zip(KEYS + ("m1a_fresh",), LABELS + ("A subset",)):
        t = p[k]["totals"]
        v = p[k]["no_request_minus"]
        rows.append(
            [
                label,
                *(
                    val(t[n]["r2"]["mean"])
                    for n in ("running", "fixed", "relay", "no_request")
                ),
                bound(v["fixed"]["r2"], 4),
                bound(v["running"]["r2"], 4),
            ]
        )
    table("startup", rows)


def faults(s, newer):
    rows = []
    for k, label in zip(KEYS, LABELS):
        if rows:
            rows.append(None)
        for key, name in CONDITIONS:
            v = s[k]["injected_minus_natural"][key]["relay"]
            t = s[k]["totals"][key]["relay"]
            new = newer[k][key]["no_request"]
            rows.append(
                [
                    label if key == "loss" else "",
                    name,
                    val(v["exposure_r2"]["mean"]),
                    val(v["post_exposure_r2"]["mean"]),
                    val(v["r2"]["mean"]),
                    str(t["recovered"]) + "/" + str(t["runs"]),
                    int(t["median_recovered_s"]) if t["median_recovered_s"] else "---",
                    val(new["paired_delta"]["r2"]["mean"]),
                    new["totals"]["missing"],
                ]
            )
    table("faults", rows)


def external(first, second):
    rows = []
    for k, v in sorted(first["groups"].items()):
        late = second["groups"][k]
        stats = late["totals"]
        arm = stats["no_request"]
        assert v["files"] == arm["runs"]
        active = [
            row["active_electrodes"] for row in list(v["source_audit"].values())[2:]
        ]
        rows.append(
            [
                k,
                arm["runs"],
                str(min(active))
                if min(active) == max(active)
                else str(min(active)) + "--" + str(max(active)),
                val(v["totals"]["relay"]["r2"]["mean"]),
                val(v["totals"]["spint"]["r2"]["mean"]),
                val(stats["running"]["r2"]["mean"]),
                val(stats["fixed"]["r2"]["mean"]),
                val(stats["relay"]["r2"]["mean"]),
                val(arm["r2"]["mean"]),
            ]
        )
    table("external", rows)
    rows = []
    for k, v in sorted(second["groups"].items()):
        gap = v["no_request_minus"]
        rows.append(
            [
                k,
                val(gap["fixed"]["r2"]["mean"], 4),
                bound(gap["fixed"]["r2"], 4),
                val(gap["running"]["r2"]["mean"], 4),
                bound(gap["running"]["r2"], 4),
                "Yes" if v["no_request_criteria"]["meets_all"] else "No",
            ]
        )
    table("gaps", rows)


def guard(tests):
    rows = []
    for key, name in (
        ("natural", "Unmodified"),
        ("loss", "Channel loss"),
        ("swap", "Permutation"),
        ("burst", "Count bursts"),
        ("sparse", "Sparse bursts"),
        ("mild", "Mild bursts"),
        ("timing", "Late packets"),
    ):
        row = [name]
        for k in KEYS:
            v = tests[k][key]
            row.extend(
                [val(v["unguarded"]["r2"]["mean"]), val(v["guard"]["r2"]["mean"])]
            )
        rows.append(row)
    table("guard", rows)


def handoff(report):
    """Show date-paired estimates and a task-nested, equal-animal contrast."""
    from .external_analysis import animal_summary

    rows = []
    series = report["groups"]
    for key, label in [*zip(KEYS, LABELS), ("cursor", "Cursor")]:

        def score(name):
            if key != "cursor":
                return series[key]["natural"][name]["totals"]["r2"]["mean"]
            return animal_summary(
                {
                    k: s["natural"][name]["totals"]["r2"]["mean"]
                    for k, s in series.items()
                    if k not in KEYS
                }
            )["mean"]

        row = [label, val(score("switch"), 4)]
        for arm in ("hold", "continue"):
            if key == "cursor":
                values = report["cursor_paired"][arm]["r2"]
                delta = {"mean": values["mean"], "ci": values["interval"]}
            else:
                delta = series[key]["natural"][arm]["minus_switch"]["r2"]
            assert abs(delta["mean"] - (score(arm) - score("switch"))) < 1e-9
            row.extend((val(delta["mean"], 5), bound(delta, 5)))
        rows.append(row)
    table("handoff", rows)


def feedback(report):
    rows = []
    by = report["groups"]
    arms = (
        ("no_request", "No requests"),
        ("fixed", "Entry"),
        ("delayed", "30 seconds"),
        ("relay", "Trigger"),
        ("cap_fixed", "Entry, capped"),
        ("cap_delayed", "30 seconds, capped"),
        ("cap_relay", "Trigger, capped"),
    )
    for key, label in arms:
        if key in ("fixed", "cap_fixed"):
            rows.append(None)
        totals = [g["totals"][key] for g in by.values()]
        assert sum(t["runs"] for t in totals) == 117
        rows.append(
            [
                label,
                *(val(by[k]["totals"][key]["r2"]["mean"], 4) for k in KEYS),
                val(report["animal_quality"][key]["mean"], 4),
                format(int(sum(t["calibration_s"] for t in totals)), ","),
                format(sum(t["labels"] for t in totals), ","),
            ]
        )
    table("feedback", rows)


def main():
    s = read("summary")
    p = read("paired/summary")
    guard(read("guard/summary"))
    handoff(read("handoff/summary"))
    feedback(read("feedback/summary"))
    core(s)
    costs(s, p)
    startup(p)
    if (ROOT / "stress/summary.json").exists():
        faults(s, read("stress/summary"))
    if (ROOT / "transfer/summary.json").exists():
        external(read("reaching/summary"), read("transfer/summary"))


if __name__ == "__main__":
    main()
