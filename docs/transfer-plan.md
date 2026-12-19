# Follow-up on the label-free policy

This secondary analysis follows the FALCON startup comparisons. It cannot
replace the original controller test. The candidate uses the startup MLP
with `policy="no_request"`. It can retain its starting map, normalize and
align. It has no label client. On FALCON the three paired lower bounds
relative to the same MLP with scheduled recalibration exceeded −0.02, and
so did the lower bounds relative to an identical MLP with simple running
moments. This motivated the choice. The FALCON comparison is exploratory.

Before this decision the first startup-running results on J-CO, T-CO, T-RT
and M-RT were inspected, including the limited active electrode counts for
animal T. No comparative results have been inspected for C-CO, C-RT or
M-CO. Preserve all seven series, retain the original external test as its
own analysis and report the latter three series separately. These series
are not three new animals. No outcome is a prospective or live test.

## Fixed checks

1. Repeat all 97 test files on their own stored MLP weights using identical
   first-window processing. Test running moments, requests disabled, the
   controller, fixed at entry, even and odd schedules, the unguarded and
   blind controller, the full 20 s fit, always aligning and suppressing
   alignment in the controller. In the last arm requests remain enabled.
   Every series uses the original pilot limits. Keep all trials, costs and
   dates. Require the same pre-deadline R² as the first external startup
   replay to within 0.00002 on the running arm.
2. Use the original evaluation margins on the label-free candidate against
   fixed and running separately, including lower paired 95% bounds, compute,
   availability, occupied and reserved seconds. No series with fewer than
   three independent dates can pass. Also compare the controller with the
   no-request variant and both with the full fit. Show both all-bin and
   pairwise shared-service gaps. Average within task, within animal and
   then across animals. Report the four-animal bootstrap with all animals
   resampled as clusters. No participant claim from the uninspected
   subset alone. Keep poor decoders visible even if they pass relative
   comparisons.
3. On FALCON test robustness of the selected MLP under the original four
   injected faults. Freeze the same running, fixed, controller and
   request-disabled policies for these checks. Do not pool injections with
   session changes or use this test to choose settings.
4. Use the same 20 ms single-thread budget, no refitting or test-time
   selection among these arms, same paired-date bootstrap and same
   retrospective scoring definitions. Report all exceptions. Do not claim
   matched realized CPU, calibration timing superiority under unequal
   spending or clinical usefulness.
