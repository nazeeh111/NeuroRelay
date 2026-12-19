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
