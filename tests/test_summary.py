from study.analyze import date_means, paired, summarize_days


def test_uneven_dates_and_diagnostic_weights():
    rows = [
        dict(run="20111201Run1", r2=-0.05),
        dict(run="20111201Run2", r2=0.02),
        dict(run="20111202Run1", r2=0.1),
        dict(run="20111203Run1", r2=0.2),
    ]
    scores = date_means(rows, "r2")
    assert abs(scores["20111201"] - (-0.015)) < 1e-10
    summary = summarize_days(scores)
    assert abs(summary["mean"] - 0.095) < 1e-10
    assert len(summary["ci"]) == 2 and len(summary["adjacent"]) == 2
    assert paired(rows, rows, "r2")["ci"] == [0.0, 0.0]
    assert summarize_days(date_means(rows[:2], "r2"))["ci"] is None
    assert paired(rows, rows + [dict(run="20111203Run2", r2=None)], "r2")["ci"] is None
