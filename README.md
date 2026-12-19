# NeuroRelay

Decode movement from binned neural counts, one 20 ms step at a time. Each
recording starts with a fresh filter. A synthetic example makes the cost of a
five-second calibration visible, including time spent waiting for labels.

```sh
# Python 3.11+ and NumPy
python -m pip install .
python -m neurorelay demo
```

The example uses two simulated sessions. It should charge 5 seconds and
use 214 target vectors. It is a software check. Recorded performance and
the case for a calibration controller require separate experiments.

## Reproduction

In a new Python 3.11 Linux environment, run `sh study/install.sh` and
`python -m pytest -q`. Run `python -m study.pilot` for the first-date M1-A
pilot or `python -m study.native` for the FALCON public minival runner.
The latter uses a ridge readout trained after excising the overlapping
prefix of the first calibration date. Public minival uses two trial excerpts
and provides no hidden evaluation score. Keep the disposable `private/`
directory and your own recordings out of Git.

[Input manifest](study/assets.json) · [Sources and terms](docs/data.md) ·
[MIT code license](LICENSE)
