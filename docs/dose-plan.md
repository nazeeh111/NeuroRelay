# Supervision and time sensitivity

In the original 97 cursor tests, entry calibration used 56,417 labeled
vectors and the controller used 73,615 despite spending 120 fewer seconds.
No file had both a full delivered reservation and equal positive fit and
audit counts. Six of nine finger-velocity recordings did. A timing
advantage cannot be identified from these totals.

This exploratory comparison follows the original results. It never changes
the primary endpoint. Freeze both fitted decoders (ridge and startup MLP)
and their neural adjustment rules. Include all 117 test files and the
original series boundaries. Present the controller and three controls.

- Request at entry.
- Request at the first complete boundary at or after 30 seconds, without
  inspecting drift. This is the earliest possible controller request.
- Never request, retaining identical unlabeled changes.

Restrict each release to 50 fit or 25 audit rows, the original eligibility
minima. A label service uses uniformly spaced eligible **indices** from
the completed paid half before retrieving target values, including both end
indices when there are enough. It supplies all available rows if fewer.
The controller sees no other positions or values. No additional target
vectors may be looked up. Apply the original embargo, service accounting,
provisional correction and acceptance criterion. Every request still costs
20 seconds even with no feedback. No charging per target or refunds.

Report full series means, paired date and animal intervals and every
shortfall. Also describe exact matches in which both paid arms have one
complete request and exactly 50 plus 25 vectors. Do not generalize these
selected comparisons to all recordings. Compare against scheduled entry
and delayed calibration, including how often the controller itself starts
at 30 seconds. Use the original deadlines and compute ceiling.

## Quality-floor audit

Five of seven cursor pilots produced negative tenth percentiles, including
an extreme value on C-RT. Recompute those seven pilot distributions from
their first dates and record the number of near-constant windows (mean
target variance below 0.000001 square cm per square second). No threshold
in the controller is altered. As a retrospective sensitivity, count
loss and recovery using a floor of at least zero, corresponding to the
absolute failure criterion of the original plan. Show the original measure
too. The default pilot floor belongs to the scorer only.
