from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from study.analyze import audit_row, date_means, summarize_days
from study.dose_analysis import complete
from study.evidence import read
from study.external_analysis import animal_summary
from study.ledger import by_series, flatten, recovery_bounds


def records():
    d = read(Path("results/m2/report.json"))
    return [
        r for r in d["results"] if r["policy"] == "relay" and r["fault"] == "natural"
    ]


def test_truncation_does_not_refund_a_request():
    rows = records()
    last = rows[-1]
    assert (
        last["calibration_s"] == 20
        and last["occupied_s"] == 17
        and last["unfilled_s"] == 3
    )
    bad = deepcopy(last)
    bad["unfilled_s"] = 0
    with pytest.raises(ValueError, match="truncated"):
        audit_row(bad)
    assert not complete(last)
    exact = deepcopy(rows[0])
    exact.update(requests=1, occupied_s=20)
    exact["ledger"][0].update(fit_labels=50, audit_labels=25)
    assert complete(exact)


def test_flat_summary_weights_runs_within_dates_and_preserves_censoring():
    rows = [flatten("study", "example", "m2", "ridge", v) for v in records()]
    out = by_series(rows)
    assert out["dates"] == 6 and out["totals"]["comparisons"] == 9
    original = summarize_days(date_means(records(), "r2"))
    assert out["date_means"]["r2"] == pytest.approx(original["mean"])
    np.testing.assert_allclose(out["paired_date_intervals"]["r2"], original["ci"])
    assert out["recovery_s"]["censored"] == 5 and out["recovery_s"]["unbounded"]
    for v in rows:
        if v["cost_low_s"] is not None:
            assert v["cost_low_s"] <= v["cost_high_s"]


def test_incomplete_recovery_bounds_and_no_event():
    def row(seconds, ok):
        return dict(recovery_or_followup_s=seconds, recovered=ok)

    assert recovery_bounds([row(None, None)])["median_lower"] is None
    two = recovery_bounds([row(40, True), row(20, False)])
    assert (
        two["median_lower"] == 30 and two["median_upper"] is None and two["unbounded"]
    )
    three = recovery_bounds([row(40, True), row(20, False), row(60, True)])
    assert three["median_lower"] == 40 and three["median_upper"] == 60


def test_task_counts_do_not_inflate_the_number_of_animals():
    r = animal_summary({"C-CO": 0.0, "C-RT": 1.0, "J-CO": 1.0, "T-CO": 0.0})
    assert r["subjects"] == {"C": 0.5, "J": 1.0, "T": 0.0}
    assert r["mean"] == 0.5
    assert animal_summary({"C-CO": 1, "C-RT": 0, "J-CO": 1})["interval"] is None


def test_date_change_statement_totals_and_failure_statuses():
    from study.recheck import statement

    result = read(Path("results/change.json"))
    output = statement(result)
    assert "60.00 billed = 51.28 occupied + 8.72 unfilled" in output
    assert "1,800 released labels" in output
    assert output.count("truncated") == 2 and "reverted" in output
    assert output.count("no request") == 3
    result["checks"][0]["results"][0]["unfilled_s"] = 20
    with pytest.raises(ValueError, match="unreconciled"):
        statement(result)


def test_distinct_first_boundary_comparators_are_tagged():
    from study.ledger import harm_basis

    assert harm_basis("handoff", "startup", "switch") == "effective_startup"
    assert harm_basis("feedback", "clipped", "relay") == "effective_startup"
    assert harm_basis("reaching", "mlp", "mlp_startup") == "static_startup_head"
    assert harm_basis("refit", "startup", "mlp") == "static_startup_head"
    assert harm_basis("guard", "startup", "no_guard") == "static_startup_head"
    assert (
        harm_basis("paired", "startup", "startup_no_request") == "static_startup_head"
    )
    assert harm_basis("study", "ridge", "relay") == "previous_mapping"
    assert harm_basis("refit", "spint", "spint") == "previous_context"
