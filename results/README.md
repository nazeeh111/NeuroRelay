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

## Execution map

The [coverage report](coverage.json) reconciles 154 unique source files,
including 15 overlapping minival excerpts. The 139 chronological files
comprise 22 training and 117 test files on 114 test animal-dates. The
[three-file check](change.json) and [extended restoration](restore.json)
are new evaluations of published weights. These do not enlarge the study
population. Source identifiers in the tables refer only to the open
nonhuman archives in the [data audit](../docs/data.md).

| Frozen or exploratory stage | Hosted execution | Readback |
| --- | --- | --- |
| Pilot and checksum repeat | [Initial](https://github.com/nazeeh111/NeuroRelay/actions/runs/50508105000), [repeat](https://github.com/nazeeh111/NeuroRelay/actions/runs/50508592215) | [Thresholds](pilot.json) |
| Native first-date and positive control | [Ridge](https://github.com/nazeeh111/NeuroRelay/actions/runs/50508110699), [within](https://github.com/nazeeh111/NeuroRelay/actions/runs/50508600912) | [First fit](native.json), [within date](within.json) |
| Development grid | [Selection](https://github.com/nazeeh111/NeuroRelay/actions/runs/50509288080) | [All scores](tune.json) |
| Native MLP, prefix audit and both regression interfaces | [Minival](https://github.com/nazeeh111/NeuroRelay/actions/runs/50520880802) | [Native and independent scores](minival.json) |
| Unlabeled first-block change | [Startup](https://github.com/nazeeh111/NeuroRelay/actions/runs/50518740771) | [Before and after](startup.json) |
| Unnoticed quality drops | [Denominator audit](https://github.com/nazeeh111/NeuroRelay/actions/runs/50519033281) | [M1-B events](diagnostic.json) |
| Identical startup weights | [First](https://github.com/nazeeh111/NeuroRelay/actions/runs/50519582143), [extended](https://github.com/nazeeh111/NeuroRelay/actions/runs/50520887336) | [Comparisons](paired/summary.json), [repeat](paired/repeat.json) |
| Startup injections | [Stress](https://github.com/nazeeh111/NeuroRelay/actions/runs/50522424899) | [Paired effects](stress/summary.json) |
| Input guard and previous-bin timing | [Guard](https://github.com/nazeeh111/NeuroRelay/actions/runs/50525283398) | [Natural and injected results](guard/summary.json) |
| Cursor inventory | [Full census](https://github.com/nazeeh111/NeuroRelay/actions/runs/50516901099) | [Recording inventory](inventory.json) |
| Cursor startup comparison | [11 policies](https://github.com/nazeeh111/NeuroRelay/actions/runs/50526713957) | [Series and animals](transfer/summary.json) |
| Pilot-sized feedback and a delayed control | [Capped comparison](https://github.com/nazeeh111/NeuroRelay/actions/runs/50527869688) | [Matched and full groups](dose/summary.json) |
| First-boundary harm | [Effective mapping](https://github.com/nazeeh111/NeuroRelay/actions/runs/50536371264) | [All 117 files](transition.json) |
| First effective map and extended clipping | [618 comparisons](https://github.com/nazeeh111/NeuroRelay/actions/runs/50538781633) | [Handoff results](handoff/summary.json) |
| Matched clipped feedback | [Seven schedules](https://github.com/nazeeh111/NeuroRelay/actions/runs/50548252449) | [Feedback results](feedback/summary.json) |
| Recorded same-start check | [Prefix equality](https://github.com/nazeeh111/NeuroRelay/actions/runs/50550299262) | [Releases](identity.json), [reconciliation](replication.json) |
| Expanded release restoration | [Five M2 policies](https://github.com/nazeeh111/NeuroRelay/actions/runs/50554905959), [14 files](https://github.com/nazeeh111/NeuroRelay/actions/runs/50554911732), [complete notice readback](https://github.com/nazeeh111/NeuroRelay/actions/runs/50557081394) | [Change](release-change.json), [196 checks](release-restore.json) |
| Numerical and viewer acceptance | [Independent rebuild](https://github.com/nazeeh111/NeuroRelay/actions/runs/50556234448), [browser and screenshots](https://github.com/nazeeh111/NeuroRelay/actions/runs/50557087222) | [Field counts](verify.json), [standalone screens](https://github.com/nazeeh111/NeuroRelay/tree/evidence/50557087222) |
| Weight restoration | [Seven FALCON files](https://github.com/nazeeh111/NeuroRelay/actions/runs/50516879849), [date change](https://github.com/nazeeh111/NeuroRelay/actions/runs/50527877031), [all series](https://github.com/nazeeh111/NeuroRelay/actions/runs/50532591218) | [First restoration](recheck.json), [all series](restore.json) |

### Independent reaching archive

The seven checks below ran with
[the frozen external protocol](https://github.com/nazeeh111/NeuroRelay/tree/68e1c1c23fb4c1b62a449e4c523313254b545621).
Compare the [original 26 arms](reaching/summary.json) with the
[retrospective quality-floor sensitivity](reaching/sensitivity.json).
No programmatic intervention has been added to the natural cursor inputs.

| Series | Test files | Source and parameter receipt | Execution |
| --- | ---: | --- | --- |
| C center-out | 51 | [C-CO](reaching/C-CO/receipt.json) | [50518761912](https://github.com/nazeeh111/NeuroRelay/actions/runs/50518761912) |
| C random target | 13 | [C-RT](reaching/C-RT/receipt.json) | [50518770409](https://github.com/nazeeh111/NeuroRelay/actions/runs/50518770409) |
| J center-out | 1 | [J-CO](reaching/J-CO/receipt.json) | [50518735946](https://github.com/nazeeh111/NeuroRelay/actions/runs/50518735946) |
| M center-out | 20 | [M-CO](reaching/M-CO/receipt.json) | [50518766183](https://github.com/nazeeh111/NeuroRelay/actions/runs/50518766183) |
| M random target | 4 | [M-RT](reaching/M-RT/receipt.json) | [50518993399](https://github.com/nazeeh111/NeuroRelay/actions/runs/50518993399) |
| T center-out | 4 | [T-CO](reaching/T-CO/receipt.json) | [50518997399](https://github.com/nazeeh111/NeuroRelay/actions/runs/50518997399) |
| T random target | 4 | [T-RT](reaching/T-RT/receipt.json) | [50518988685](https://github.com/nazeeh111/NeuroRelay/actions/runs/50518988685) |

The earlier [probe](https://github.com/nazeeh111/NeuroRelay/actions/runs/50515943783)
examined header structures. The [clock check](https://github.com/nazeeh111/NeuroRelay/actions/runs/50517808898)
isolated two irregular files before performance evaluation. In
`inventory.json` each row holds the acquisition day, source sample count,
irregular increments, velocity shape after the time dimension, unit,
nonfinite sample count, trial count, unit count, single-electrode mapping
flag and one array audit per region. Region entries contain name, electrode
count, mapped units, distinct bank and pin pairs, distinct labels and a
short digest of ordered identifiers.

### Why a score can be missing

The primary unit is a complete file. A window needs all 500 input ticks,
at least 50 permitted targets and nonzero total target variance. An
unavailable pairwise service intersection gives a null. A missing
diagnostic score never grants extra available time or a calibration refund.
Windows do not enter the controller as performance feedback.

The timing unit is the single-bin application call. It includes synchronous
feature computation, supervised updates and mapping changes. Reported CPU
also covers the feeder's bookkeeping. Offline scoring, host provisioning,
network transfers and initial preprocessing are excluded. Model training
and loading are separate. Exact wall-clock numbers vary across workers.
The M2 adapter has an additional 20 ms acquisition convention explained
in the [source audit](../docs/data.md).

## Full accounting

[Download the compressed recording table](session-metrics.csv.gz) or
inspect the [stage and series summary](accounting.json). One row is an
evaluation of one recording under one model, policy and condition. Replays
of the same recording are not independent subjects. A score is not a sample
prediction. The case identifiers and execution numbers are public provenance.

| Stage | Rows | Requests | Reserved s | Occupied s | Labels | Abstentions | Deadline misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original FALCON, including four injection conditions | 820 | 388 | 7,760 | 7,558.88 | 200,514 | 4,800 | 33 |
| Independent cursor | 2,522 | 1,656 | 33,120 | 32,820.02 | 1,053,718 | 0 | 17 |
| Three-seed refits | 120 | 0 | 0 | 0 | 0 | 0 | 0 |
| Matched FALCON startup | 160 | 70 | 1,400 | 1,316.84 | 36,468 | 0 | 0 |
| Startup stress | 320 | 141 | 2,820 | 2,766.12 | 82,152 | 4,800 | 1 |
| Packet guard and M2 endpoint | 352 | 36 | 720 | 664.56 | 28,782 | 2,472 | 0 |
| Matched cursor startup | 1,067 | 655 | 13,100 | 13,100.00 | 390,096 | 0 | 3 |
| Capped feedback | 936 | 670 | 13,400 | 13,327.12 | 47,432 | 0 | 3 |
| Extended startup and stress checks | 618 | 0 | 0 | 0.00 | 0 | 3,627 | 10 |
| Matched clipped feedback | 819 | 668 | 13,360 | 13,325.12 | 262,009 | 0 | 10 |
| **Across evaluated alternatives** | **7,734** | **4,284** | **85,680** | **84,878.66** | **2,101,171** | **15,699** | **77** |

The 801.34 s of unfilled reservations remain charged. The total is an
inventory of alternative replays. No animal spent that time interacting
with a decoder. The 87 truncated requests belong to the accounting.
Abstentions are 15,600 imposed losses and 99 initial M2 endpoint checks.
Missing outputs are the union of abstentions and deadline misses. Downtime
is the union of those misses with occupied calibration bins. Recorded
downtime summed over these alternatives was 85,169.26 s.

Separate development rehearsals, native evaluation, duplicate execution
checks, and data or checkpoint audits do not enter this inventory. The
development grid used 2,280 s of shared prospective acquisition.
The 22 original fit files contributed 29,890.18 s of training recordings
and 910,204 permitted labels. Initial acquisition is required even for
policies that never recalibrate. The original recorded input total is not
an estimate of the time a user would need to train a future device.

### Repeated checks carry a separate bill

The [same-start audit](identity.json) repeats four policies on each
natural file through 80 seconds or its end. For both release budgets
the clipped trigger requested at 30 seconds on 100 files and skipped 17.
All 782,806 pre-deadline prediction vectors on equal-start prefixes
matched exactly, as did all selected label indices and dispositions.
No individual indices or predictions were saved. The 468 repeat checks
incurred 434 reservations, 8,680 seconds charged, 8,645.12 occupied,
34.88 unfilled, eight truncations and 186,322 released vectors. They
do not add to the independent performance sample.

[Reconciliation](replication.json) compares these prefix decisions and
releases with the separately timed replay. Shortened exposure is never
refunded. The [original date-change check](change.json) and
[original restoration](restore.json) are preserved alongside the
[release date-change check](release-change.json) and
[expanded restoration](release-restore.json). The first expanded run
passed but its notice copy exceeded the available count. A clean repeat
compressed that copy and verified the complete file by SHA-256. Each release receipt
includes a separate inventory over all its repeat executions. The
15 checks billed 180 s, with 162.56 occupied and 17.44 unfilled. The
196 checks billed 1,640 s, with 1,596.40 occupied and 43.60 unfilled.
The smaller set overlaps the larger one. Both had zero deadline misses
on these executions. Repeated tests of the same file do not represent
additional animal time.

### Reading a row

- `stage`, `series`, `recording`, `model`, `policy` and `condition` identify
  the comparison. `execution` links to the immutable code revision via the
  corresponding receipt. `recording` contains a public acquisition date
  and, on M2, a run. Repeated identifiers on different stages are expected.
- `r2` uses all permitted bins including calibration and the intercept for
  missing outputs. `offline_r2` omits the wall-clock penalty. `service_r2`
  uses only that policy's actual service. `common_r2` uses the intersection
  within the comparison as defined by each script. First-block metrics
  are absent on the original FALCON stage. Empty cells are unavailable.
- `r2_low` and `r2_high` are within-file 20-second block resampling limits.
  They exist for 6,288 rows. Tails remain in point estimates. `cost_low_s`
  and `cost_high_s` vary the score while holding the invoice and measured
  CPU time fixed. File-level intervals do not support participant inference.
- `labels` counts released target vectors. `audit_or_second_labels` includes
  all second-half labels, including those in an unguarded or full fit.
  `reverted` is an audit veto. `insufficient_audit` can also cause rollback.
  `truncated` and `interrupted` preserve the full bill.
- `harm_basis` distinguishes the original static startup head, the
  effective startup transformation, a prior context and a prior mapping.
  See `by_harm_basis` in the accounting file. Summing events across these
  definitions gives an inventory only. No combined harm rate is defined.
- `updates`, `harmful` and `unknown` refer to changed mappings at block
  boundaries, including SPINT context refreshes. `committed`,
  `commit_harm` and `commit_unknown` isolate supervised corrections.
  Original startup outcomes compare the first boundary against the static
  unscaled network. The [transition audit](transition.json) and handoff
  stage freeze the last scaling and clipping actually in use. Keep these
  definitions separate, including when reading totals across stages.
  True harm fractions can range from known harm over all changes to
  known harm plus unknowns over all changes.
- `recovery_or_followup_s` is elapsed time from the indicated origin.
  A false `recovered` means right censoring. An empty field means there
  was no first measurable loss. The series summary also gives lower and
  upper median bounds allowing any longer follow-up for censored files.
- `call_p99_ms` and `call_p999_ms` describe synchronous calls.
  `queued_p99_ms` includes backlog. `compute_ok` checks CPU, p99,
  training and parameter limits. A pass is compatible with a rare
  deadline miss, recorded separately.
- `cost_s` sums reservation seconds, downtime, stream CPU and duration
  times one minus R². It uses assumed prices. Calibration is not refunded
  when another term accounts for service loss. `setup_cpu_s` is separate.
  For startup follow-ups this includes loading from disk and verifying
  hashes. Absolute costs from unrelated tasks should not be pooled as a
  performance claim.
- The summary keys are `stage/series/condition/model/policy`. Intervals
  resample dates, pairing the date indices across metrics. Formal policy
  differences are in the per-experiment summaries. J has no date interval.

### Package and numerical checks

The [wheel build](https://github.com/nazeeh111/NeuroRelay/actions/runs/50548255946)
matched the package sources member by member. Installation outside the
checkout exercised 80 load paths across ten animal-task directories.
The 40 parameter archives remain separate. Wheel SHA-256 is
`d7a6c38b205b854da8f5de74e95a9a9c7ac778222a272b709e4fc2d846a27992`.
The [numerical readback](verify.json) matched 303,845 fields across 14
summaries and all 7,734 recording rows. It uses the shipped receipts and
does not depend on loading any source sample. The standalone checks
in `checks/release.py` recompute 70 series means and 13 exact four-animal
intervals from the CSV using only the Python standard library.

### Retraining and independent readback

The [refit summary](refit/summary.json) covers 120 later-file outcomes
across three seeds. The first seed was trained twice on each worker to
compare parameter hashes. Results for each distinct seed use the first fit.
See [M1-A](https://github.com/nazeeh111/NeuroRelay/actions/runs/50531480646),
[M1-B](https://github.com/nazeeh111/NeuroRelay/actions/runs/50531485925)
and [M2](https://github.com/nazeeh111/NeuroRelay/actions/runs/50531468868).
Every same-worker repeat agreed on parameters. One of six worker-to-release
comparisons differed, the reduced SPINT fit on M1-B. Its largest pre-deadline
file gap was 0.03034. We retained the original weights. No seed was
selected using the sensitivity outcomes.

The date-change and model-restoration checks independently load the supplied
parameters from disk. Their success does not require a new optimization
to converge to identical weights. The browser check verifies all eight
standalone viewers, including a one-file series and the optional nonnegative
quality-floor display. A separate byte and field comparison checks every
embedded result and all 4,384 timelines against their source receipts.
