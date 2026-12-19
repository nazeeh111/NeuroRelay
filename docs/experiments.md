# Reproduce the study

All commands run from the repository root. The primary deployment
comparison is the ridge controller in the [protocol](lock.md).
Keep public native scores, chronological outcomes, fault injections,
exploratory checks and retraining sensitivity separate. A new action run
is a replication. It does not automatically supersede the released result.

## 1. Check the distributed evidence with no recording downloads

Use Python 3.11 or newer, NumPy and pytest. The numerical analyses do not
require PyTorch or DANDI. Start with a fresh checkout.

```sh
python -m pip install . pytest
python -m pytest -q -p no:cacheprovider
python -m neurorelay demo
python -m study.verify --out runs/verified
```

The verifier copies only allowlisted outputs into the new directory. It
checks receipts, model shapes, evaluation coverage, interfaces between the
controller and scorer, interval accounting and sensitivity analyses. It
recomputes the result summaries and flat recording table and compares them
to the shipped values. The tolerance on regenerated numbers is 1e-9
absolute or relative. Counts, strings and categorical decisions must
agree. Select a different `--out` on repetition. The raw recordings and
the original run environments cannot be authenticated by numeric
readback alone.

## 2. Recheck real transitions with no refitting

Use a fresh Python 3.11 Linux environment for the source readers. Prepare a
disposable local cache with enough space for the archives in use. The
pinned manifests describe approximately 297 MiB for M1-A, 223 MiB for
M1-B, 15,179 MiB for M2 and 12,569 MiB for reaching, including all available
splits in the manifests. The short M2 check reads about 877 MiB. New M2
calibration and cursor downloads used in replay are released after parsing.
Different checks can therefore need new downloads.

```sh
sh study/install.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
python -m study.recheck --change
sh study/spint.sh
python -m study.recheck --all
```

The change check reproduces three consecutive M2 files under five policies
using ridge, the startup network and the continued clipping rule.
`--all` restores 14 combinations on each of seven later FALCON files and one file in each of the seven
cursor series. For every restoration it checks pre-deadline R² within
0.00002, interval timing, labels and dispositions. The new worker
remeasures wall and CPU time. A delayed request can change eligibility,
in which case a difference fails the test instead of being ignored.

`NEURORELAY_DATA` overrides the default `private/` recording cache. Never
point this at a public source directory. The downloader checks the first
response, NWB signature, exact size and SHA-256 and refuses to overwrite
an invalid cached object. No login, private labels or challenge submission
are involved.

## 3. Reproduce the native benchmark and selection

```sh
python -m study.native
python -m study.within
python -m study.minival
python -m study.pilot
python -m study.tune
python -m study.inventory
```

`native` fits a first-date ridge pipeline on M1-A. `within` is a deliberately
time-reversed positive control. `minival` is the later MLP check for both
M1-A and M2 and audits overlap in all three sources. It uses the native
FALCON local evaluator. The public excerpts overlap calibration. None of
these commands measures private test performance.

For the exact sequence and saved settings see the [pilot plan](design.md),
[selection rule](development.md), [evaluation lock](lock.md), [measurement
amendment](amendment.md) and [source audit](data.md). The 114 prospective
development opportunities shared by the four residual penalties cost
2,280 s. These development costs are outside the per-deployment estimates.

## 4. Train and replay from the source archives

The native reader and optional upstream model must be installed as above.
The suites below are CPU intensive. They fit all models afresh without
publishing any files. Use a separate empty `RUN_ROOT` per replication.

```sh
export RUN_ROOT=runs/reproduction-1
for key in m1a m1b m2; do
    STAGE=study COHORT="$key" python -m study.suite
done
for series in C-CO C-RT J-CO M-CO M-RT T-CO T-RT; do
    STAGE=reaching COHORT="$series" python -m study.suite
done
python -m study.evidence --results "$RUN_ROOT/study"
python -m study.analyze --input "$RUN_ROOT/study" --output "$RUN_ROOT/study/summary.json"
python -m study.external_analysis --results "$RUN_ROOT/reaching" --replication
```

The learned alternatives train on identical target indices and the same
two passes. SPINT uses the [authors' checksum-pinned implementation](https://github.com/shlizee/SPINT/tree/c1784d0f770e6df672af3cfa7391423b5e5884be).
Each inference call sees 50 previous-or-current bins and the preceding
completed 500-bin context. The study limits width to 64, four heads, one
transformer layer and two identity layers. It tests the constrained
architecture. The paper's full training regime and reported score are
outside this comparison.

Check `report.json` for environment, dataset hashes, training times,
parameters, results and the charged ledger. `windows.json` contains
aggregate ten-second records for the traced arms. The pinned execution
IDs protect the published external analysis. The `--replication` flag
accepts new execution IDs while retaining all dataset, coverage, model
and temporal checks. Published summaries always use the pinned IDs.

## 5. Repeat the secondary analyses

The following experiments explicitly load the **published checkpoints**
from `results/` to isolate the treatment. They do not use new fits from
the preceding command. Set a new output root if those folders already
exist. The sensitivity refit stage constructs fresh models from the
original training dates. The only shared starting information is the
frozen procedure and the recorded split.

```sh
export RUN_ROOT=runs/reproduction-2
python -m study.startup
python -m study.diagnostic
python -m study.transition
python -m study.identity
COHORT=all python -m study.handoff
COHORT=all python -m study.feedback
for stage in paired stress transfer; do
    STAGE="$stage" COHORT=all python -m study.paired
done
COHORT=all python -m study.guard
COHORT=all python -m study.dose
for key in m1a m1b m2; do
    COHORT="$key" python -m study.refit
done
```

`startup`, `diagnostic`, `identity` and `transition` write JSON records to `runs/`.
The [first-boundary comparison](handoff-plan.md) checks the last active
scaling against the static network head. `handoff` uses the published
transition table for verification after the replay has finished. The
[feedback comparison](feedback-plan.md) replays seven schedules under the
same continuous clipping rule and checks that the unpaid path reproduces
Continue. It requires the published handoff results. The
[decision amendment](feedback-amendment.md) requires an actual difference
in request times and all four cursor animals for a timing claim.
`identity` separately repeats ordinary and capped pairs on the first 80 s
or the available prefix. It compares all acquired indices and individual
predictions for equal starts in process and saves aggregate counts only.
For complete definitions see the [startup plans](startup-plan.md),
[external test](external-plan.md), [network follow-up](transfer-plan.md),
[packet checks](packet-plan.md), [supervision comparison](dose-plan.md)
and [seed sensitivity](replication-plan.md). Their intervals are descriptive.

## 6. Build the viewer and manuscript

```sh
python -m study.viewer
python -m study.viewer --paired
python -m study.viewer --reaching
python -m study.viewer --transfer
python -m study.viewer --guard
python -m study.viewer --dose
python -m study.viewer --handoff
python -m study.viewer --feedback
python -m study.publication
python -m study.tables
python -m study.figures
python paper/bundle.py
python paper/bundle.py --check
python checks/release.py
```

The viewers embed the trace summaries, Public Sans and its license. Open
the resulting HTML directly in a current browser with `DecompressionStream`.
No server or network is needed. The hash selects a recording, condition,
policy, zero-based window index and view. Try
`#m1b/20121210/natural/relay/143/trace` in `replay.html`. A negative pilot
floor on the cursor archive exposes a zero-floor display option. Original
actions and the authoritative file metrics are never rewritten.

Plot regeneration uses Matplotlib (3.11.1 for these vector figures).
The submission archive includes all panels and tables. It compiles
without Python, model files or recordings. See [the typesetting
instructions](../paper/README.md). No arXiv submission is made.

## Manual hosted checks and privacy

All workflows are dispatch-only. There is no push trigger, timer, paid
runner configuration or live deployment. The recording job is read-only.
The optional `record` switch adds a separate write job on main, admitting
only specific aggregate reports, receipts and parameter archives to the
evidence branch. Leave it off for ordinary replications. Browser tests
run in a temporary directory using a fresh browser context with external
requests blocked. The paper and wheel checks have separate allowlists.

For example, a repository operator can reproduce a small recording check
with `gh workflow run reproduce.yml --ref main -f stage=change -f cohort=m2`.
Never commit the source cache, sample-level outputs, private artifacts,
tokens or external model files to a fork or the evidence branch.
