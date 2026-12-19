# Prospective replay decisions

This dated analysis plan is a versioned development record. It is not a
clinical specification or an external preregistration.

## Before tuning

[First-date pilot](https://github.com/nazeeh111/NeuroRelay/actions/runs/50508105000)
at `6c880a5` fitted the first 65% of the first M1-A training file, restarted
history, then measured non-overlapping windows in the remainder. No replay
policies were fitted. The check's JSON preview was clipped after 4096 bytes.
It covered all rows used here. The full report digest was
`cf07af102d43a9f50571ebb6e58d0e4cda95d4f9d9e1815c7abb59ea8bd0ac07`.

- Choose **10 seconds** of evidence. In 127 windows the median permitted count
  was 143 of 500 and the first quartile 99.5. The four- and six-second
  windows had zero at the first quartile. Require at least 50 scored points
  and nonzero total variance for a window quality judgement.
- Use a **20 second** prospective calibration reservation. Even the tenth
  percentile of usable count was 94.6. Require at least 50 training observations
  and, for the guarded update, a later 25 audit observations. Charge a full
  reservation on request including failed, refused and truncated attempts.
  Also report actual recorded occupancy, absent labels, discarded proposals
  and time beyond the end of the recording. Do not fill any missing target.
- Three standardized neural diagnostics are the RMS feature-mean displacement,
  RMS spread displacement and relative Frobenius covariance change of the
  first three-bin average. Their respective 95th percentiles were
  **0.290968, 0.569064, 1.933727**. Use their maximum ratio as evidence.
  Call all three normal at ratios at most one. A below-tenth-percentile
  window (M1-A pilot **0.373470** variance-weighted R²) is degraded. These
  cutoffs are descriptive. For the other animals recompute the same percentiles
  only on the first recording's 65/35 split, before looking at later dates.
  Report absolute failures below zero separately.
- Use **0.02 R²** both as the noninferiority tolerance and as meaningful
  one-window update harm. This is smaller than one eighth of the pilot's
  0.171 interquartile range. Measure harm against keeping the pre-update
  mapping on exactly the next window. An unevaluable comparison stays
  unknown. Recovery needs two consecutive qualifying full 10 s windows.
  Give non-recoveries and follow-up time, including short files.
- Aim to save at least **one whole reservation per two files**, both
  scheduled and occupied time, versus one fixed 20 s request per file.
  A saving that depends on a bad comparator is insufficient. Require
  noninferiority against causal running normalization too. Both the
  equal-date point estimate and the paired 95% bootstrap lower bound must
  exceed −0.02 for each comparison in each cohort. Report the gap against
  the best resource-eligible comparator as well. Calibration is costly
  even when predictions continue in shadow mode. Score predictions at
  every permitted bin including calibration. Use the training intercept
  on abstentions. Also compare on identical service bins and report
  availability over **all** bins. Allow at most 0.1 percentage points of
  additional missing outputs. Require at least the scheduled baseline's
  usable service availability within that tolerance.
- The 20 ms clock gives every method the same single CPU thread,
  batch-one prediction, 2 ms p99 (10% of the period), 1 ms mean CPU/bin,
  and 20 ms deadline. Limit fitted parameters to 32 MiB and training to
  900 CPU seconds per model per animal. Report deviations rather than
  removing misses. These are common ceilings, not proof of cost equality.
  Report actual CPU, reservation time, downtime and quality separately.
  For one scalar sensitivity use seconds of lost utility at
  1 s per unavailable second plus 1 s per reserved calibration second
  plus 1 s per CPU second plus 1 s per recorded second of normalized
  squared error. Show alternatives because these prices are assumptions.

## Separation and comparisons

The native check is isolated. The first model learned on date one after
excising minival and a two-second guard. A second check may fit each date
from that same date's disjoint later calibration material, strictly for
interface validation. The latter has access to future data and is excluded
from replay. The native excerpts revealed poor cross-date transfer.
For chronological tests remove those known M1-A excerpts plus two seconds
before resetting any state. Audit their length separately.

Develop on the first two M1-A dates only. Freeze a decoder, update rules and
policy before evaluating later dates or either validation animal. Fit all
eligible decoders from scratch on the same first two dates of their own
animal. Use all later public calibration recordings exactly once per policy
in chronological order. New files start fresh from that fitted checkpoint.
Within-date runs are replicates, never extra independent days. Use all public
calibration dates including short held-out calibration snippets. Private
EvalAI scores are out of scope. No neural traces, targets or sample predictions
are published.

Include fixed and multi-lag classical models, running moments, covariance
alignment, fixed and evidence-based requests, a learned alternative, and
matched controller ablations. A controller receives only current or older
neural samples, clock/packet validity and labels for the paid interval after
prediction. Unsupervised adaptation operates during ordinary service. Report
labeled and unlabeled arms distinctly. No future-defined task mask is a
controller feature. Bootstrap paired dates within animal. Avoid bin-level
pseudoreplication. Separate injected loss, corruption and delay tests from
the natural date comparisons. Log the rule, trigger, accepted evidence,
unusable time, response and counterfactual for inspection.
