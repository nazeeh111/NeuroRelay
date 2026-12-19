# Streaming API

The installed package contains the decoder and controller. The checkout
also contains the study, trusted receipts and numeric parameters. The
decoder opens parameter archives with NumPy pickle loading disabled.
Each call to `open_session` creates fresh state. Never share an instance
between files, animals or tasks.

## A single packet

```python
import numpy as np
from neurorelay import open_session

decoder = open_session(
    "results/m2",
    cohort="m2",
    decoder="startup",
    policy="no_request",
    channel_key="73e26993a55121dededc9dcbb852b0d8fda9df54319622e1971b6998c8c5abe6",
)
frame = decoder.push(np.zeros(96, dtype=np.uint8))  # software check
assert frame.prediction.shape == (2,)
assert frame.available and not frame.calibrating
decoder.close()
```

Supply the ordered input digest from the source adapter in real replay.
The literal digest above describes the M2 source layout only. Verify the
recording's identity and layout independently of its checkpoint. A digest
in a writable directory detects mixed artifacts. It cannot detect
replacement of the whole directory. Use a trusted revision. Checkpoint verification
alone cannot prove neuron identity.

| Parameter | Meaning |
| --- | --- |
| `directory` | Folder containing the trusted receipt and model parameters |
| `decoder` | `ridge` (default), `mlp`, `startup`, `clipped`, `kalman` or `spint` |
| `policy` | Defaults to `relay` for ridge, `no_request` for `clipped`, and `running` for the other networks. Kalman and SPINT have no separate policy. |
| `cohort` | Source key. Use `m1a`, `m1b`, `m2` or an archive key such as `C-CO`. Reject a mismatch. |
| `channel_key` | SHA-256 of the input order as computed by the corresponding reader |
| `handoff` | Optional `switch`, `hold` or `continue` for the startup MLP without requests. The default keeps the original event definitions. |
| `ordinal` | One-based test file number for alternate-file schedules |
| `spint_source` | Local checksum-pinned upstream Python source, obtained with `sh study/spint.sh` |

The cohorts M1-A and M1-B use 64 channels for 16 electromyographic outputs.
M2 uses 96 channels for two finger velocities. Cursor series have 96 M1
electrodes and two cursor velocities in cm/s. Use `results/reaching/C-CO`
for the C center-out task, for example. Models across these folders are
not interchangeable. Counts are unsigned 8-bit vectors every 20 ms.
Check range before casting. A missing packet is `None`. Do not convert
missing packets into valid silent observations.

## Output, time and boundaries

Each `Step` contains a prediction, a packet-availability flag, a calibration
flag for **this** packet and an optional event about what comes next.
An event at the end of a block never changes the predictions just emitted.
For ordinary service require an available step outside calibration and an
on-time response. The decoder does not measure the caller's transport or
queue latency. The [feeder](../study/replay.py) measures service, queues
serial work and substitutes the training fallback on missed deadlines.

Use `interrupt()` on a declared discontinuity. This discards transient
filter history and an unfinished proposal, retaining the existing invoice.
Use `close()` at end of file. It finalizes truncated requests. A new file
requires a new session. Recorded M2 packets end 20 ms after their target
timestamps under FALCON binning. The stricter endpoint sensitivity uses
the preceding completed packet and first-tick abstention.

## Policy choices

| Family | Policy keys |
| --- | --- |
| No extra labels | `retain`, `running`, `align`, `no_request` |
| Ordinary schedules | `fixed`, `periodic`, `half` (even), `odd`, `delayed` (first boundary at or after 30 s) |
| Evidence-based requests | `threshold`, `cusum`, `relay` |
| Ablations | `no_align`, `unguarded`, `full_fit` |

The study's blind controls run a normal request policy with an empty label
provider. The test labels belong to the scorer. The only route to an online
decoder is the optional feedback callback. For the no-request candidate
use `decoder="startup", policy="no_request"` explicitly. There is no
automatic switching to a different model after seeing a session's score.

### The end of startup

Set `handoff="switch"` with `decoder="startup", policy="no_request"` to
reproduce its predictions and count exiting the last scaling and clipping
rule in a boundary audit. The original event log compared network objects
at that boundary. A change in the effective rule could go unrecorded.
The [counterfactual check](../results/transition.json) reproduces both.

`handoff="hold"` freezes the last effective transformation for ten more
seconds, then resumes the normal controller. `handoff="continue"` carries
the startup moments into subsequent block normalization, clips each
feature and omits covariance alignment. The [comparison](handoff-plan.md)
fixes these rules in advance of the extended replay. The three modes
reject any request policy. To reproduce the original paid comparisons
leave `handoff` unset.

### Matched feedback with the clipped model

```python
from neurorelay import open_session

baseline = open_session("results/m2", decoder="clipped", policy="no_request")
paid = open_session("results/m2", decoder="clipped", policy="relay")
assert not baseline.calibrating and not paid.calibrating
baseline.close()
paid.close()
```

The clipped model supports `no_request`, `fixed`, `delayed` and `relay`.
Its no-request predictions match the `continue` variant. The other
three schedules use identical normalization with an optional additive
correction. A completed audit also refreshes the underlying mapping,
whether or not the correction passes. The event field `audit_refresh`
identifies that step. The [matched study](feedback-plan.md) also repeats
the paid policies with capped releases from the label provider. Capping
is a restriction on the provider, outside the decoder. No test label is
needed by the no-request path.

## Feedback contract

A request reserves the next 1,000 bins. Every paid 500-bin half can release
the first 450 rows, indexed in the current file, after its last prediction.
`feedback(start, stop)` receives half-open absolute boundaries. Return
strictly increasing integer indices within those boundaries and one finite
target vector per index. Supply only authorized, recorded targets for
valid packets that have already been acquired. A caller must enforce that
right in its data provider. Do not pass the scoring mask to the decoder.
If feedback is unavailable, omit the callback. The charge remains.

```python
from neurorelay import open_session
import numpy as np

model = open_session("results/m2", cohort="m2", policy="fixed")
for _ in range(714):
    model.push(np.zeros(96, dtype=np.uint8))
model.close()
assert model.requests[0]["status"] == "truncated"
assert model.labels == 0
assert model.charged_seconds == 20
assert model.occupied == 714  # 14.28 s observed, 5.72 s unfilled
```

Inspect `requests` for reason, interval, fit and audit counts, disposition
and error ratio when available. `charged_seconds` is a reservation total.
The separate downtime measure is the union of occupied bins with absent
or late outputs. See [the recorded three-file example](../results/change.json).

## Optional packet check

Construct `PacketGuard(model.model)` for a ridge or MLP session, then pass
each packet through it before `push`. Check `packets` and `channels` for
the number of affected packets and replaced channel values. The optional
filter can also erase genuine events. It is disabled by default. The
[probe](packet-plan.md) and [results](../results/guard/summary.json)
include both unmodified and injected sessions.

## Fit new data locally

`fit([(x, y, mask), ...], lags=(0,3,8,16,30,50), penalty=1.0)` returns a
ridge model for uninterrupted training segments. Each `x` is time by
channel, `y` is time by output and `mask` is one Boolean per time step.
Use only separately authorized training data. Keep arrays and derived
files outside public version control. Use `Controller(model, policy,
limits=...)` with pilot thresholds derived from training dates. The default
`Limits` are specific to M1-A. The published study never pools animals.
