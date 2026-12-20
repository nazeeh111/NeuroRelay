# Choosing a checkpoint for replay

Use the appropriate animal and task directory, and choose a policy
**before** looking at the recording to be replayed. For the main
label-free comparison use `decoder="startup", policy="no_request"`.
For the matched feedback experiment change only `policy` to `"relay"`
or `"fixed"`. All three load the same MLP. Every `results/` checkpoint
uses a cohort-specific prior trained on two earlier dates.

The default low-burden research example has no paid interruptions. It
retains an initial mapping, normalizes and can align. The conditional
paid alternative can also recalibrate and roll back. Choose
`decoder="ridge", policy="relay"` to reproduce the originally locked
controller. The choice of model is fixed for a replay. There is no
oracle that switches after seeing its error.

## What was strongest

| Comparison | Leading point estimate | Implication |
| --- | --- | --- |
| Original M1-A | Reduced SPINT, R² 0.387 | Seven missed outputs. The later startup network improved short-file scores. |
| Original M1-B | Reduced SPINT, 0.552 | Same supervision as the running MLP but far more stream CPU. |
| Original M2 | MLP controller, 0.26414 | The running MLP scored 0.26396 with zero reservations and zero misses. |
| Startup M1-A | Even-file schedule, 0.51245 | No requests scored 0.51243, saving all 40 reserved seconds. |
| Startup M1-B | Several tied policies, 0.56665 | There was no controller request. These data give no advantage to its trigger. |
| Startup M2 | No veto, 0.29302 | Cost 180 s. Running moments alone scored 0.29227 and requests disabled scored 0.29066. |
| Original cursor, equal animals | MLP controller, 0.23495 | Startup with running moments scored 0.23085 without feedback. |
| Startup cursor, equal animals | Paid controller, 0.24327 | Cost 1,820 s. Requests disabled scored 0.23495. The best differences depended on animal and movement. |

These are descriptive ranks within separate experiments with common
resource ceilings. The highest point estimate is selected on the evaluation
data. It is not an unbiased estimate of the best method for a new animal.
The first-date pilot and frozen controller were prespecified in the
repository. Startup, packet protection and capped supervision were
subsequent analyses.

- [Original outcome and eligibility tables](../results/summary.json)
- [Paired startup comparisons](../results/paired/summary.json)
- [Cursor validation](../results/reaching/summary.json)
- [Cursor startup comparisons](../results/transfer/summary.json)

### Failure at the first change

When both arms served ordinary output, the M1-A startup advantage over
entry calibration was 0.0013 R² with a 95% date interval of −0.0089 to
0.0129. The all-bin difference was 0.0310. On the subset excluding two
dates used for the native control the service difference was −0.0049.

The original startup log measured harm against the underlying unscaled
head at the first boundary. [Reconstructing the last effective mapping](../results/transition.json)
found 52 losses greater than 0.02 R² on 113 evaluable second windows.
Four had insufficient labels. The [first-transition experiment](handoff-plan.md) specified what would
justify changing that procedure before testing the whole-file alternatives.

### Best exploratory results without feedback

[Continued clipping](../results/handoff/summary.json) obtained R² of 0.533,
0.574 and 0.298 on the three natural FALCON series (0.293 for M2 with the
preceding bin). Equal-animal cursor R² was 0.238. The largest observed
p99 call time on any natural file was 0.039 ms. There were no missed
outputs or reservations on natural inputs. At the first boundary, known
harm fell to 1 of 113 against the final startup scale. On the second
boundary, a ten-second hold had 38 harmful changes in 115 evaluable cases,
compared with 18 in 113 for the original policy.

Use `decoder="clipped", policy="no_request"` to run this alternative.
It improved the paired FALCON mean by 0.0210, 0.0071 and 0.0075, respectively.
The M1-A interval includes zero. The animal-weighted cursor difference
was +0.0030 (95% interval −0.0102 to +0.0169). Both series for animal M
declined. The rule for replacing the earlier baseline was not met.
This policy combines a new prior weight, persistent clipping and removal
of covariance alignment. The study cannot attribute its effect to one
component.

### When feedback is available

The [matched feedback experiment](../results/feedback/summary.json)
compared seven policies on the clipped decoder without differences in
neural normalization. The no-request path saved every reservation. It
had no missed outputs, no downtime and a worst file p99 of 0.0509 ms in
this execution. Against entry, its equal-date R² differences were
+0.0382 on M1-A, −0.0059 on M1-B and −0.0022 on M2. Restricting to
shared service gave +0.0108, −0.0003 and −0.0041.

| Policy | M1-A | M1-B | M2 | Cursor, equal animals | Billed | Downtime | Known harmful commits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No requests | 0.5334 | 0.5737 | 0.2981 | 0.2379 | 0 s | 0 s | 0 of 0 |
| Entry | 0.4952 | 0.5796 | 0.3003 | 0.2435 | 2,340 s | 2,340.04 s | 7 of 36 |
| 30 seconds | 0.5293 | 0.5724 | 0.3006 | 0.2484 | 2,340 s | 2,331.36 s | 12 of 51, 2 unknown |
| Trigger | 0.5334 | 0.5737 | 0.3006 | 0.2484 | 2,000 s | 1,991.28 s | 9 of 45 |

This table uses ordinary release rules. With capped entry, the M1-B
point estimate was 0.5804. A paid arm can be competitive, but these
results give no evidence of an ability to choose a better time. The
trigger matched a 30-second start in every file where it asked. All 91
capped cursor pairs with the same complete dose at that time scored
identically. The 73 complete-dose comparisons against entry exclude
one task. The mean cursor difference in that subset was −0.0028
(95% animal interval −0.0071 to +0.0003).

The measured total cost in seconds under the study's unit weights was
133,746 without requests, 136,605 for entry, 136,118 for delayed and
135,234 for the trigger. These are descriptive sums over all 117
recordings at each policy. Quality estimates use equal dates and
animals. The additional label-free savings came with a 0.0056
equal-animal loss versus entry and a 0.0105 loss versus the trigger.
A time price or error preference could change the choice.

## What would change the recommendation

The request-disabled model passed the relative criteria on the three
FALCON series only in the post-hoc comparison. Among seven cursor series,
four passed, two failed and one had only a single test date. The candidate
was sometimes worse than a constant mean. Neither relative accuracy nor
a normal drift ratio guarantees useful control. A simple fixed delay
reproduced the pre-deadline scores on all 91 matched cursor requests
under the capped supervision protocol.

Prioritize a new, chronologically independent cohort with measured
feedback timing and an absolute quality floor. A credible reason to adopt
the paid trigger would be a reproducible advantage over scheduled delay
and disabled requests at comparable exposure, service and compute, with
all interruptions accounted for. A live claim would additionally require
closed-loop evidence.
