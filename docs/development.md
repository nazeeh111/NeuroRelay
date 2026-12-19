# Decoder selection and independent sensitivity

After the pilot and before running the development grid, fix the following
small search on the first two M1-A dates. Use no other animal or replay
date to select settings. Remove the native prefixes and two-second guards.
Choose the ridge penalty and lag partition maximizing variance-weighted
R² for full running standardization on date two. Report every alternative
including partial normalization and covariance transport. Use the
covariance mixture with the better development score of 0.3 and 0.7 for
alignment arms. Use the residual penalty with lowest median subsequent
MSE ratio on the development blocks, counting one 20 s acquisition shared
by all candidates per block. This is a development cost, unavailable
to the test controller.

The same-date native control used 48,973 and 54,521 supervised rows
from the two M1-A dates 20120927 and 20120928 respectively. It reported
only their prefix quality. No parameters from those fits enter a replay
or its selection. Include both dates in all-date accounting, exclude
their previously scored prefixes and guards, and repeat the comparisons
on **only the three untouched subsequent dates**. The other animals have
no such native exposure. Present each separately.

The pilot preview used compact JSON separators and no indentation.
The full indented rerun at 6b87694 was read and checked before this grid.
It has the exact original checksum. The same-date control is also from
6b87694. The original first-date native record predates the additional
training-count fields and per-date audit dictionary.

## Paired reporting, frozen before tuning

Average runs within date with equal weights, then average dates equally
within each animal. Missing or undefined whole-run quality precludes
declaring success for that cohort. Require at least three paired dates,
and compute percentile intervals from 20,000 paired date resamples with
replacement (seed 4207). Report the date differences, leave-one-date-out
range and an overlapping circular two-date block bootstrap sensitivity.
The latter is descriptive with so few independent units. Do not infer
between-participant uncertainty from a single animal per task.

Compare to the unchanged controller with requests disabled, and to an
otherwise identical fixed schedule reserving every second file starting
with the second. Half the files is the design spending target. Include a
first-file phase sensitivity. Neither frequency is fit to test outcomes.
When actual counts differ, report this difference and withhold any
equal-spend timing advantage. For updates count known harm and unknowns
separately and bound the fraction of harmful updates with unknowns set to
neither or all harmful. Interrupt continuity at a recording gap. Pending
reservations remain charged.
