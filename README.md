# NeuroRelay

**Stream movement estimates every 20 ms and audit the cost of changing the decoder.**
Replay a recording boundary, see why a controller kept or changed its mapping,
and account for every request for new labels.

[Study (PDF)](paper/main.pdf) · [LaTeX source](paper/source.tar.gz) ·
[Recorded results](results/README.md) · [Reproduction](docs/experiments.md) ·
[Python API](docs/api.md) · [Checkpoint guide](docs/selection.md) · [Data and licenses](docs/data.md)

[![Recorded replay showing a low decoding score despite normal corrected drift, with decision evidence and timing](docs/replay.png)](replay.html)

## What worked

The most useful FALCON starting point was the **startup MLP with requests disabled**.
It normalizes from preceding samples during the first ten seconds. After that
it can retain its map, normalize or align channel covariance. This exploratory
variant needed no new labels. The fitted weights still require two earlier
training dates for the same animal and task.

| Later FALCON recordings | Files | Dates | Fixed 20 s | Triggered | No requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1-A · reach EMG | 5 | 5 | 0.481 | 0.510 | 0.512 |
| M1-B · reach EMG | 6 | 6 | 0.561 | 0.567 | 0.567 |
| M2 · finger velocity | 9 | 6 | 0.291 | 0.293 | 0.291 |
| **Total calibration charged** | **20** | **17** | **400 s** | **200 s** | **0 s** |

Each score is whole-recording variance-weighted R² averaged within date,
then across dates. All three columns use [identical startup weights and
preprocessing](results/paired/summary.json). The no-request arm had zero
abstentions, zero deadline misses and a worst recording p99 below 0.041 ms
on the measured workers. M2 adds a 20 ms acquisition delay relative to the
target. The [prior-bin sensitivity](results/guard/summary.json) scored 0.287
and counted nine first-tick abstentions. On M1-A, comparing only bins
where both arms provided ordinary service reduced the gap from fixed
calibration from +0.0310 to +0.0013 (95% date interval −0.0089 to +0.0129).

An additional [clipped model](results/handoff/summary.json) produced the
highest FALCON point estimates in our label-free comparisons. It scored
**0.533, 0.574 and 0.298** and used 179.25 CPU seconds on 117 natural files
versus 173.78 for the original startup rule. It missed no natural outputs.
Its gains remain uncertain on M1-A and across the four cursor animals.
Use `decoder="clipped", policy="no_request"` to try it. The
[selection guide](docs/selection.md) explains why both are retained.

**The original controller missed its joint target.** Its ridge decoder
failed the paired accuracy margin on M1-B and saved no reservations on M2.
It met the relative criteria on M1-A with negative mean R². On the
[separate cursor archive](results/reaching/summary.json), it requested
1,820 s versus 1,940 s for fixed calibration and obtained more labels.
All 91 external requests began at 30 seconds. With 50 fit and 25 audit
labels, a [fixed 30-second delay](results/dose/summary.json) reproduced
the triggered pre-deadline scores on every one of those recordings.

On the [same startup weights in the cursor task](results/transfer/summary.json),
equal-animal R² was **0.235** without requests, **0.238** with fixed
calibration and **0.243** with triggered calibration. The no-request policy
met all criteria in four series. Two failed the quality bound and one had
only a single test day. It avoided all 1,940 seconds of scheduled calibration
and had no missing predictions, yet some whole-series scores were negative.
The study does not establish a general benefit from detecting drift.

This is recorded replay on seven macaques, covering 117 evaluation files.
There is no human, clinical or live closed-loop result. Paid experiments
assume an archive label service. The recorded targets include offline
processing. Neural statistics can look normal while decoding degrades.

**A normal drift reading can miss a large error.** In 48 M1-B transitions
the ridge controller fell below its pilot floor with every raw and
corrected drift ratio in range. Absolute squared error rose in 28.
Separately, the [first transition after startup](results/transition.json)
lost more than 0.02 R² against keeping the last effective scale and
clipping in 52 of 113 scorable recordings. Four more lacked enough
permitted labels. The earlier network-object comparison understated harm.

In the [final feedback comparison](results/feedback/summary.json) every
schedule used the same clipped normalization. The trigger charged 2,000 s
versus 2,340 s at entry and received **80,815 versus 67,996** labels.
Equal-animal cursor R² was 0.2484 for the trigger and 0.2484 for a
30-second delay. Clipping without new labels scored 0.2379. On C
center-out the no-request deficit from entry was 0.0253, exceeding the
0.02 tolerance. No configuration established matched performance across
all series.

In the [deterministic check](results/identity.json) the clipped trigger
requested at 30 seconds on 100 of the 117 files and skipped the other 17.
At equal starts the scheduled control reproduced all 782,806 predictions
and the same paid label indices across two feedback budgets.

## Inspect a recording without installing anything

Save a complete HTML file from this checkout and open it in a current browser.
Everything needed to inspect a replay is embedded. Select a recording and policy,
step through the window log, inspect the calibration ledger or export the
selected aggregate trace. Source links identify the input digest, weights,
code and execution. No sample predictions or raw signals are bundled. The
[recording table](results/session-metrics.csv.gz) covers all 7,734
analytic outcomes, including policies without window traces.

| Viewer | What to look for |
| --- | --- |
| [Original FALCON replay](replay.html) | M1-B, 2012-12-10, 23 min 50 s. Both drift indicators were in range while squared error rose. |
| [Feedback with clipped inputs](feedback.html) | Compare seven feedback schedules without changing the neural normalization. |
| [First change after startup](handoff.html) | Compare switching immediately, holding the final scale for one block and keeping clipped normalization. |
| [Startup network](startup.html) | Hold the readout fixed and toggle label requests, or try an injected fault. |
| [Cursor validation](reaching.html) | Compare 26 policies on 97 recordings, including sessions with few active electrodes. |
| [Startup network on cursor recordings](transfer.html) | Compare the label-free policy with its supervised controls. |
| [Request timing](timing.html) | Compare capped feedback at entry, at 30 seconds and on a drift trigger. |
| [Packet and timing checks](packets.html) | Inspect the M2 target clock and an optional filter that also modifies clean inputs. |

## Try the stream

Python 3.11 or newer and NumPy suffice for the demo and the stored linear,
Kalman and MLP models. The [verified Python wheel](https://github.com/nazeeh111/NeuroRelay/blob/2c986323e2393bb3bf09b0aa418f575561bb8f7b/50548255946/neurorelay-0.1.0-py3-none-any.whl)
contains the API. The checkout adds the checkpoints, study and viewers.

```sh
git clone https://github.com/nazeeh111/NeuroRelay.git
cd NeuroRelay
python -m pip install .
python -m neurorelay demo
```

The demo uses two artificial sessions. One scheduled request costs 20 s.
It releases 385 fit and 386 audit labels. For a one-bin API check use
the model in this checkout with a synthetic, all-zero packet.

```python
import numpy as np
from neurorelay import open_session

stream = open_session(
    "results/m2", cohort="m2", decoder="startup", policy="no_request"
)
step = stream.push(np.zeros(96, dtype=np.uint8))
assert step.available and step.prediction.shape == (2,)
stream.close()
assert stream.charged_seconds == 0
```

## Reproduce a real date change

In a fresh Linux Python 3.11 environment, run the following from the checkout.
This downloads verified public files and installs the pinned evaluation stack.
Keep the local recording cache private.

```sh
sh study/install.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m study.recheck --change
```

The [recorded result](results/change.json) covers November 19 and 24, 2020.
The ridge controller reserved 60 s, occupied 51.28 s and left 8.72 s unfilled.
The latter time is still charged. One proposal was reverted and two requests
were truncated. The check also restores the fixed and label-free controls. The
[initial restoration](results/restore.json) verified 140 combinations on
14 files. The [release check](results/release-restore.json) also restores
the clipped variants. The [five-policy receipt](results/release-change.json)
separates each invoice from the 60 s ridge-controller subtotal.

See the [study guide](docs/experiments.md) for native FALCON evaluation,
SPINT, the full replay, uncertainty estimates, counterfactual checks and
the [independent review record](docs/review.md). Reproduce any change
against its source receipts before interpreting an apparent improvement.

Original code is [MIT licensed](LICENSE). Numerical derivatives use
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Source credits and restrictions](docs/data.md) apply separately.
The viewer uses [Public Sans](viewer/OFL.txt).
