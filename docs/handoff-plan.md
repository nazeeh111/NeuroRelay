# Sensitivity to the first change in normalization

This analysis is exploratory. An independent review identified a difference
between the active network object and the transformation used at the last
tick of startup. The [first-transition audit](../results/transition.json)
was already inspected. On 113 scorable second blocks, keeping the last
effective rule would have avoided 52 losses greater than 0.02 R² compared
with switching to the original block policy. This includes one exit from
startup with no change in the underlying network object. Four more blocks
were unscorable. Whole-file and subsequent effects of changing this
procedure have not been measured. No new model fit or threshold search.

## Fixed comparisons before measuring whole recordings

Keep the fitted weights, labels disabled, first ten seconds, recording
clock, masking, costs, fallback, recovery, eligibility and compute limits
from the [paired comparison](startup-plan.md). Run three variants together.

- **Switch** reproduces the original request-disabled decoder. Measure
  first-boundary harm against continuing the final effective normalization
  and clipping. The last estimate precedes the last valid startup input.
- **Hold** carries that exact transformation for one more ten-second block.
  Update the original running estimates and alignment decisions in the
  background. Resume the original mapping after this single block. Test
  identity of pre-deadline predictions before and after the intervention.
  This tests whether delaying the change just moves a harmful transition.
- **Continue** initializes the first block moments with the ten-observation
  startup prior and all valid startup inputs. Keep clipping at four
  standard deviations, use the usual gain on subsequent complete blocks
  and normalize without alignment. This is a combined alternative. It
  cannot isolate clipping, prior weight and alignment from each other.

No label service, reservation, possible feedback or learned switch between
variants is involved. The two fixed alternatives use only earlier counts.
Harm covers transitions between blocks. Reusing exactly the last mapping
is a hold and causes no change on the first boundary. Report unscorable
comparisons. Count any first change that ends the startup transformation
even where the underlying network object is unchanged.

## Coverage and interpretation

Replay all 117 natural test files, all four original injections separately
on 20 FALCON files, and the previous-bin timing sensitivity on nine M2
files. These give 618 analytic outcomes and no new independent recordings.
Compare whole-file scores, errors at the second and third ten-second blocks,
harm, costs, recovery, service and timing. Keep each condition separate.
Use the original paired-date and equal-animal procedures with task nesting.
Measure each controller's resource use on the new worker. Check natural
switch scores against the published pre-deadline reference and check the
second-block counterfactual against the separate transition audit.

Report every arm regardless of result. Improvement of an isolated block
does not establish a whole-file or across-animal advantage. An alternative
must improve whole-file quality with a positive paired lower bound on each
FALCON series and the equal-animal cursor comparison, without worsening
availability or failing the original compute gates, to warrant replacing
the current low-burden research baseline here. Any positive result still
requires new data for confirmation. Nothing in this comparison can change
the original ridge test or establish live benefit.
