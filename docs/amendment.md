# Measurement corrections after code review

The comparative settings, thresholds, sample partitions, trained models,
decision rules and natural test dates remain those of
[06b5a70](https://github.com/nazeeh111/NeuroRelay/tree/06b5a70).
The first three full runs were still in progress when the independent
review returned. No test-set performance was consulted for the changes
below. The corrected runs supply the primary measurements. Retain the
earlier receipts for a check on repeatability.

1. In the full-window supervised comparator separate the residual change
   from simultaneous normalization. For every mapping change still evaluate
   the combined transition. For committed corrections also compare with
   the same normalization and no new correction on the next full window.
2. Compute the serial queue using actual recorded clock increments. Drain
   work during gaps. Charge a late request in full but bar any label whose
   bin had arrived before the request completed. Count such bins. Advance
   a periodic request at the first complete boundary at or after 300 s of
   recorded samples, including after a discontinuity.
3. Keep every bin in the point estimate. For within-file uncertainty omit
   incomplete 20 s tails and report their size. Require five complete blocks
   with labels. Add the MLP-specific shared-bin comparison.
4. Name entry-to-two-good-windows time separately from recovery. Report
   follow-up since the end of the first degraded block as well. Runs
   without a measurable loss do not enter that recovery denominator.
5. Include all actual calibration asset digests, pilot cut and first-run
   identity in the report. The earlier M2 shape probe used minival only.
