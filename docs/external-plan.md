# Independent cursor-velocity test

This extension follows inspection of the FALCON outcomes. It has separate
endpoints. The fixed primary controller, dose, cadence, model settings,
threshold recipe and statistical tests remain unchanged. There is no reuse
of FALCON weights, public minival labels or reconstruction targets. No
external decoder performance has been inspected at this point.

## Population

Include all 111 files of the published 000688 release, with their metadata
and clocks inventoried before scoring. Four animals have center-out data.
Three of them also have a continuous random-target task. Treat repeated
tasks on the same animal as dependent. Train from scratch on the first
two complete recording dates of each animal and task, then evaluate every
later date. This leaves 97 test files. The smallest series has only one
test file and cannot support a within-series date interval. Keep it in
session counts, descriptive animal averages and a sensitivity analysis
excluding that series. No labels or state cross animal, task or date.
Report the count of missing or unevaluable recordings in every arm.

Use the ordered 96-electrode M1 array on every date. The electrode layout
is stable in the release, but sorted units and active channels vary. Sum
spikes within each physical electrode, keeping zero-count electrodes,
without matching cell identities. Exclude PMd for comparability because it
is absent in some files. Use the cursor velocity already recorded in cm/s,
sampled at the right edge of each 20 ms neural interval. Restrict training,
calibration and scoring labels to the union of recorded trial intervals,
without excluding failed trials. Use all binned inputs for availability
and cost. No interpolation of missing labels. No inferred trial outcomes
or cue information enters a decoder. The prior release-time caveat applies.

## Comparisons and costs

Compare frozen ridge, causal running standardization, covariance transport,
fixed 20 s, periodic, threshold, cumulative excess, both half-frequency schedules,
the controller and its request-disabled, unguarded, blind and alignment
ablations. Include Kalman, the matched MLP with fixed or adaptive updates,
the MLP with no new labels, and a reduced SPINT model trained on the same
label rows. Keep the full 25-arm comparison where feasible. No injected
faults on this archive. Report the natural task separately from FALCON.

The notably poor first-window transfer on short FALCON files motivates
one additional **exploratory** MLP variant. During the first 500 bins,
standardize features with preceding observations and a prior of ten zero-mean
unit-variance observations, limiting each feature to ±4. At ten seconds
transition to the same running normalization as the MLP baseline. The
early filter never requests a label. There is no change to weights, the
rollout length or later decisions. Test the entire recording, the first
10 s, and the remainder. The latter must agree with the comparison
arm before deadline losses. A separate repeat on FALCON is post hoc.
No raw observations, predictions or saved temporal contexts may leave the
worker.

Within an animal-task group, weight test dates equally. For the aggregate
first average task means within each animal and then give each animal
equal weight. Compute the paired resampling distribution over all 4^4
ordered bootstrap samples of animals. This is descriptive with just four
animals. Also show each animal, each task, and paired date intervals.
Do not count two tasks from one animal as separate individuals. Report
absolute quality alongside savings and distinguish success against fixed
schedules from improvement over unsupervised normalization.

### Clock handling before external scoring

The metadata pass found 109 regularly sampled files. C-CO on 2016-09-23
and 2016-10-11 contains tied 10 ms cursor timestamps and jumps of 20 ms.
None of those cursor gaps exceeds a neural bin. Emit a prediction on each
20 ms interval of the neural clock. Permit only one-to-one exact timestamp
matches at its right edge, excluding both tied and missing target times.
Count those bins and retain both files. Never stretch a target, interpolate,
carry it forward, or classify these source irregularities as injections.
The clock audit covers all 111 files in [inventory.json](../results/inventory.json).
