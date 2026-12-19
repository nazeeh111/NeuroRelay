# Evidence index

These summaries and numerical parameters derive from public macaque
recordings. [Attribution and input terms](../docs/data.md) apply. The
study binned the spikes, fitted regression and neural network parameters
and computed replay metrics. The numerical derivative artifacts are
available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
This does not change the terms on the source archives or vendor code.
The [SPINT code notice](../docs/SPINT-LICENSE.txt) accompanies its fitted
parameters. The extractor and original analysis code are MIT licensed.

| Task | Corrected execution | First measurement | Files tested |
| --- | --- | --- | ---: |
| M1-A | [50513843837](https://github.com/nazeeh111/NeuroRelay/actions/runs/50513843837) | [50512855621](https://github.com/nazeeh111/NeuroRelay/actions/runs/50512855621) | 5 |
| M1-B | [50513847359](https://github.com/nazeeh111/NeuroRelay/actions/runs/50513847359) | [50512901144](https://github.com/nazeeh111/NeuroRelay/actions/runs/50512901144) | 6 |
| M2 | [50513851079](https://github.com/nazeeh111/NeuroRelay/actions/runs/50513851079) | [50512954562](https://github.com/nazeeh111/NeuroRelay/actions/runs/50512954562) | 9 |

The [measurement correction](../docs/amendment.md) preceded inspection of
the held-out results. [repeat.json](repeat.json) compares 820 matched
conditions across the two executions. The public
[evidence branch](https://github.com/nazeeh111/NeuroRelay/tree/evidence)
keeps upstream run receipts separate from this curated checkout.

Each task directory contains an input-independent hash receipt, an audit and
all session results in `report.json`, plus ten-second summaries for traced
arms in `windows.json.gz`. The corresponding digest covers the decompressed
JSON. Four numeric archives contain only the named model arrays. There are
no example observations, model caches, individual targets, per-bin prediction
traces, pickled models or test-fitted states. Numeric electrode identity
does not establish a stable biological neuron.

[summary.json](summary.json) contains equal-date metrics, paired bootstrap
intervals, missingness, cost sensitivities, stress effects and the locked
decision criteria. The `m1a_fresh` row excludes two entire dates used in
the native interface control. `pilot.json`, `tune.json`, `native.json`,
`within.json`, `audit.json` and `smoke.json` are separate development and
interface records. The M2 row in `audit.json` is a small public shape probe.
The full M2 audit lives in [m2/report.json](m2/report.json).
