# Manual reproduction

All study runs use standard Linux CPU workers. The workflow is dispatch-only.
There is no timer, remote submission, automatic publication on a push or label
download from a private evaluation server. The first job can read the repository
and has no write token. It verifies SHA-256 before opening each NWB file.

The optional **record** switch runs a second, isolated job on main. It copies
eight named files to a new run-ID directory on the evidence branch. Those
files are the aggregate outcomes, ten-second diagnostic summaries, analytic
coefficients, parameter tensors and integrity records. Raw neural counts,
trajectories, target vectors, sample predictions and optimizer states are
excluded. Leave the switch off for ordinary reproduction. Local outputs
stay in `runs/`. Always use a new output directory for independent replications.

The SPINT source is fetched independently by `sh study/spint.sh`. It is
[University of Washington code under the BSD 3-clause terms](https://github.com/shlizee/SPINT/blob/c1784d0f770e6df672af3cfa7391423b5e5884be/LICENSE).
The trainer uses the pinned upstream model without changes, with a smaller
64-wide configuration, four heads, two identity layers and a lagged
unlabeled context of five 2 s pieces. It never uses a future cue or a
pretrained representation. The original published model is substantially
larger. This is a constrained comparison, not a reproduction of its paper
score. Data attribution is in [the data audit](data.md).
