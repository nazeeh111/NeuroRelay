# Data lineage, permissions and exclusions

Only open macaque recordings enter the study. The project distributes
metadata, summary statistics, fitted parameters and original software.
It excludes human data, individual spike counts, movements, labels,
trial records, sample predictions, optimizer buffers, rolling context and
private credentials. The research is an offline secondary analysis.

## Source inventory

| Source | Creators | Archive units | Role |
| --- | --- | --- | --- |
| [FALCON M1-A](https://dandiarchive.org/dandiset/000941/draft) | Adam G. Rouse and Marc H. Schieber, 2024 | L, 7 calibration files and 4 minival snippets | 64 inputs, 16 EMG outputs |
| [FALCON M1-B](https://dandiarchive.org/dandiset/001209/draft) | Adam G. Rouse and Marc H. Schieber, 2024 | X, 8 calibration files and 4 minival snippets | Additional reach-to-grasp series |
| [FALCON M2](https://dandiarchive.org/dandiset/000953/draft) | Samuel R. Nason-Tomaszewski, Matthew J. Mender and Cynthia Chestek, 2024 | N, 13 calibration files and 7 minival snippets | 96 inputs, two finger velocities |
| [Long-term recordings of motor and premotor cortical spiking activity during reaching in monkeys](https://doi.org/10.48324/dandi.000688/0.250122.1735) | Matthew G. Perich, Lee E. Miller, Mehdi Azabou and Eva L. Dyer, 2025 | C, J, M, T, 111 files | 96 M1 electrodes and two cursor velocities |

All four DANDI sources specify [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
The [FALCON manifest](../study/assets.json) pins draft snapshots by mirror
revision, identifiers, sizes and SHA-256. The [cursor manifest](../study/reaching.json)
pins the [published 000688 release](https://github.com/dandisets/000688/tree/0.250122.1735)
at version 0.250122.1735. Its text mentions both three and four subjects.
The draft metadata also contains a stale count and placeholder DOI. We used
the released tree, confirmed the 111 distinct NWB objects against their
hashes, and checked each file's subject, date and electrode layout.

The [joint inventory](../results/coverage.json) verifies 154 distinct file
hashes across all four sources. No cursor subject has a date assigned to
both tasks. This does not turn repeated tasks into independent subjects.

The analysis bins counts, aligns clocks, masks labels, standardizes
features, fits models and aggregates evaluation metrics. The numeric
derivatives, including model weights, figures and trace summaries, are
available under CC BY 4.0. Credit the corresponding creators above,
cite the archive, link the license and identify changes on reuse.
No endorsement by the archive owners is implied.

## What the data can support

1. **Separate the animals.** Each FALCON archive covers one animal. Split
   suffixes are administrative. Cursor task names are not new animals.
   Repeated tasks on the same cursor subject remain dependent. Never use
   the same checkpoint on another animal, even if its electrode digest is
   identical. Archive identifiers and study provenance support separation.
   They cannot establish identity beyond those sources.
2. **Keep acquisition order.** The first two dates of each animal and
   task supply all training rows. Within-date runs stay on the same side.
   No replay state crosses a file. No gap can join neural history, label
   acquisitions or recovery streaks. All 28 chronological FALCON files
   were continuous. Cursor clock checks are in the [inventory](../results/inventory.json).
3. **Check native overlap.** The [public minival audit](../results/minival.json)
   matched 3,223/3,224 neural rows on M1-A, 2,476/2,476 on M1-B and
   1,006/1,011 on M2 to calibration prefixes. Masks matched throughout.
   Processed targets can differ. The public scorer is an interface check.
   There was no EvalAI submission or private label access.
4. **Disclose prior exposure.** The initial first-day pilot included the
   first M1-A training prefix. The native positive control fitted later
   portions of each of four dates, including two chronological test dates.
   None of its parameters were reused. Replay omits all four known M1-A
   prefixes plus two seconds. The `m1a_fresh` results also remove September
   27 and 28 entirely. The original M2 probe inspected one minival file's
   shape. The later M2 native rerun fitted its own prefix-excised weights.
   Its scores were collected after the original replay. The M1-B snippets
   were used for overlap checks only.
5. **Train from scratch.** No public pretrained weights, pseudo-labels or
   trial outcomes enter these fits. Both networks see the same rows, seed
   and number of passes. The first M1-A dates determined the settings.
   The startup rule was added after observing early errors and is tracked
   separately. The learned SPINT representation is model state. The
   temporal context is rebuilt from current-session counts and is never
   saved with a checkpoint.

## Clocks and labels

The FALCON adapter uses the [pinned upstream loader](https://github.com/snel-repo/falcon-challenge/blob/770c9b9597b8f58bf67b5a9ec6401ef705a2cb0f/falcon_challenge/dataloaders.py).
M1 bins end at the target timestamp. M2 uses that timestamp as a bin
start. Its corresponding prediction cannot be emitted until 20 ms later.
The [endpoint check](../results/guard/summary.json) abstains at the first
tick and uses the preceding complete input thereafter.

The cursor adapter maps each sorted unit to one electrode, sums units per
physical M1 electrode and retains empty positions. PMd is absent on some
dates and is excluded throughout. Spikes in `(t−20 ms, t]` are matched to
the unique velocity endpoint in cm/s. Only timestamps in the union of
recorded half-open trial intervals qualify, regardless of trial success.
On C-CO, 2016-09-23 and 2016-10-11, 7,823 and 4,678 in-trial endpoints
respectively had tied or missing velocity times. Neither the files nor
the neural ticks were discarded. No ambiguous label was interpolated.
Numeric electrode order does not prove biological stability of individual
units over time.

The controller never receives the scorer mask. Only the paid feedback
provider may read permitted targets in an already completed interval.
The [M1 preprocessing](https://github.com/snel-repo/falcon-challenge/blob/770c9b9597b8f58bf67b5a9ec6401ef705a2cb0f/preproc/m1_reachgrasp_preprocv2.py)
uses segment quantiles and [zero-phase filtering](https://github.com/snel-repo/falcon-challenge/blob/770c9b9597b8f58bf67b5a9ec6401ef705a2cb0f/preproc/filtering.py).
M2 includes smoothing, resampling and differentiation. Cursor velocity is
also a processed signal. The one-second embargo is a simulated delay.
Actual live target availability is unknown. Blind and request-disabled
experiments quantify dependence on a label service.

## Software and redistribution

| Artifact | Terms and check |
| --- | --- |
| Original Python, analysis and viewer code | [MIT](../LICENSE). The installable wheel is checked against every source member. No fitted weights or third-party libraries are embedded. |
| FALCON evaluator | [MIT, Neural Latents](https://github.com/snel-repo/falcon-challenge/blob/770c9b9597b8f58bf67b5a9ec6401ef705a2cb0f/LICENSE). The installed 1.0.2 distribution omits a license classifier. Its license file matches the source digest `c7e65defeceb6fe50d698299831394a783f507519bd8d209978cf3e2c8eed59b`. |
| SPINT | [University of Washington BSD 3-clause](https://github.com/shlizee/SPINT/blob/c1784d0f770e6df672af3cfa7391423b5e5884be/LICENSE). The upstream module is installed separately by hash. The [terms](SPINT-LICENSE.txt) accompany fitted parameters. |
| Public Sans | [SIL Open Font License 1.1](../viewer/OFL.txt). Unmodified font in the viewer, with the notice embedded. Font digest `d75a7dc1a27eb9e336d5b33f55489d2ecb5621bf694d5c43b2415bce2ca830a8`. |
| Scientific libraries and development dependencies | The [environment audit](../results/licenses.json) captures 14 direct distributions, versions, declarations and available license hashes. BSD-family declarations cover NumPy, SciPy, pandas, scikit-learn, h5py, PyNWB, HDMF, PyTorch and threadpoolctl. Hydra and pytest declare MIT. edit-distance declares Apache and tqdm lists MPL-2.0 and MIT. |

The [transition audit](../results/transition.json) and
[extended check](handoff-plan.md) use the same 117 later recordings and
unchanged MLP weights. The scorer accesses recorded, permitted targets
after prediction only. The alternative mappings run without feedback.
For the transition audit, three cursor windows had zero permitted rows
and one had 40. All four remain unscored under the 50-row rule.

The [direct dependency audit](https://github.com/nazeeh111/NeuroRelay/actions/runs/50530005807)
does not resolve all transitive, system or optional component terms. No
third-party dependency binary is relicensed here. Keep downloaded records
and runtime caches outside Git. Independent executions use a read-only
runner and an optional second job that admits only named numerical and
summary files to the evidence branch.
