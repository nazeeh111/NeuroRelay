# Learned-model reproducibility check

The two original executions agreed on requests and dispositions. Repeated
training with seed 2803 nevertheless yielded different SPINT scores, with
a maximum pre-deadline difference of 0.0634 on a recording. This motivates
an independent check of training variation. The evidence does not yet
identify the cause. Do not change the upstream architecture or replace a
published checkpoint after seeing test outcomes.

Rebuild both learned models from scratch on their original data, in the
same one-thread process per animal, using the existing 2803 seed twice.
Compare hashes of numerical parameter arrays in a canonical order,
independent of ZIP timestamps. Also use two prespecified sensitivity seeds,
18209 and 7331. Use two passes and the same per-fit ceilings. Do not search
for or select a winning seed. The repeated 2803 fit checks parameters only.

Score each of the three distinct seeds on every FALCON test file for
reduced SPINT and for the startup MLP with requests disabled. These
120 descriptive replays use no additional test labels or reservations.
Report per-file quality and deadlines, paired dates, per-seed means and
the range of the latter. Describe beginning-to-end variability separately
from restoring the released weights. Neither a matching local rerun nor
three seed choices can prove deterministic retraining across hosts.
