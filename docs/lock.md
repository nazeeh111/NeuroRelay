# Evaluation lock

The primary comparison remains the ridge controller in [the pilot plan](design.md).
Apply [the development decisions](development.md) with the selected lags
0, 3, 8, 16, 30 and 50 bins, normalized ridge penalty 1, alignment mixture
0.3 and residual penalty 64. The short development rehearsal at
[28df5ff](https://github.com/nazeeh111/NeuroRelay/tree/28df5ff)
ranked the running MLP highly. Add the same fixed, no-request and controller
policies to that network as secondary checks. Do not switch the primary
decoder on the basis of later performance.

## Frozen stream

1. Start from a participant-specific, two-date checkpoint on every test
   file. Exclude known M1-A prefixes and 100-bin guards from fitting and
   replay. Derive diagnostic scales from the first-date pilot only. M1-B
   and M2 repeat the pilot calculation on their first file only. Keep
   history across trials and reset at recording boundaries or clock gaps.
2. Ingest 500 bins at 50 Hz. Inspect three drift ratios from the 60 ms band
   before and after correction by **prior** running moments. After observing
   a window, update the exponential mean and second moments with gain
   1 / (min(window count, 12) + 0.25). In the controller retain the initial
   mapping while all raw ratios are at most 0.65. Otherwise normalize and
   add covariance transport when the raw covariance ratio exceeds one.
   Skip moment updates below 90% packet availability.
3. Request the next 1,000 bins once if raw and corrected maxima both exceed
   one for two consecutive windows after the initial window, by 60 seconds.
   Charge all 20 s immediately. Fixed policies request at file entry.
   Periodic repeats at 300 s intervals. A reactive threshold requests on the
   first raw exceedance. A CUSUM requests if the reflected running sum of
   corrected maximum minus 0.9 exceeds 0.65. Both can request once.
4. Process each paid half **after** its final prediction. Allow only valid
   packets and released, recorded, evaluation-permitted target rows. Withhold
   the final second of each half. Require 50 labels in the first half for a
   provisional residual correction and at least 25 in the second for audit.
   Revert unless the paired second-half squared error decreases by more
   than 2%. The active mapping stays fixed through the audit. The full-fit
   comparison instead fits one residual with both halves after 20 s. The
   unguarded comparison retains the same provisional correction without veto.
   An omitted release never becomes an imputed label.
5. Compare natural replays first. Separately affect only [10,30) s of each
   recording, using fixed seed 882 for a 25% channel loss, a channel
   permutation, or every-fifth-bin replacement by 12 on 1/8 of channels.
   A fourth scenario discards six 120 ms late packets every 2 s in that
   interval. Score these unavailable bins at the intercept. Inspect the
   exposure itself, the aftermath, and the entire run. For injected cases
   recovery starts at the end of exposure. A gap, partial block, service
   interruption or insufficient data breaks the two-window recovery streak.

## Interpretive constraints

The archive provides processed labels, **not** a measured availability
clock. The conditional paid replay assumes a label service supplying the
archived rows at each boundary. M1 preprocessing includes segment quantiles
and zero-phase filtering. M2 uses smoothing, resampling and gradients.
A one-second withholding period does not make either raw process causal.
The blind fixed and blind controller checks charge identical requests but
return no test labels. Only the variants without delivered labels support
a strictly neural-only deployment argument. No branch simulates feedback
from predictions to a person or animal.

Use the primary all-permitted R² including calibration and the training
intercept on missing or late bins. Include software-only scores before
deadline losses. Report pairwise intersections of actual service bins and
the intersection across policies, including when unavailable. Use an
exploratory within-run percentile bootstrap (1,000 draws of 20 s contiguous
blocks, at least five blocks with scored labels and 950 finite draws).
No replicate count can compensate for having few animals and dates.

Time the sequential, one-bin call including features, decisions, feedback
and synchronous updates. Report one-thread process time, tail wall time,
queue-induced misses, setup and training separately. No inference batches
span time. The full power of unthrottled CPUs and GPUs is not a target.
Evaluate each model's resource ceiling on every recorded run. Do not
claim matched realized time simply from having a common budget.
