# NeuroRelay

NeuroRelay streams movement predictions from 20 ms neural count packets. It
provides a causal filter bank, linear and nonlinear readouts, rolling
normalization, covariance alignment and an auditable calibration controller.
Each calibration request costs 20 seconds, even when labels are unavailable
or a recording ends early.

Run `neurorelay demo` for a two-session software check with synthetic inputs.
The package requires Python 3.11 or newer and NumPy. The optional SPINT
adapter requires the pinned upstream module and PyTorch.

[Get the checkpoints, API examples, offline viewers and study](https://github.com/nazeeh111/NeuroRelay).
The Python distribution includes no recorded inputs, outputs or fitted weights.
The empirical study used recorded macaque data. Its findings do not establish
safety or benefit in a live interface.
