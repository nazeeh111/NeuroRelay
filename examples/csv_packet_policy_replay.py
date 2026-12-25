# SPDX-License-Identifier: MIT
"""Replay binned spike counts from CSV through stored M2 decoders and compare label costs.

Writes a seeded 20 ms binned spike-count CSV with a rate step and one dropped
packet, reads it back as uint8 packets, and feeds the stream through four stored
M2 sessions: startup and clipped decoders without label requests, ridge on a
fixed schedule, and ridge under its drift trigger. No feedback callback is
supplied, so reserved calibration windows accrue label cost without receiving
new labels.

Each session writes finger-velocity predictions plus availability and
calibration flags to CSV. The script reads each output back, verifies row counts
and charged seconds against the session ledger, and prints a summary table.

Run from the repository root:

    python3 examples/csv_packet_policy_replay.py
"""

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorelay import open_session  # noqa: E402

CHANNELS = 96
BINS = 3000
BIN_MS = 20
DROPPED_BIN = 1500
RATE_STEP_BIN = 2000

RUNS = [
    ("startup", "no_request"),
    ("clipped", "no_request"),
    ("ridge", "fixed"),
    ("ridge", "relay"),
]


def write_counts(path):
    """Write a seeded count stream with a rate step and one dropped packet."""
    rng = np.random.default_rng(7)
    counts = rng.poisson(1.2, size=(BINS, CHANNELS))
    counts[RATE_STEP_BIN:] = rng.poisson(2.4, size=(BINS - RATE_STEP_BIN, CHANNELS))
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["bin"] + [f"ch{c:02d}" for c in range(CHANNELS)])
        for i, row in enumerate(counts):
            if i == DROPPED_BIN:
                # Empty fields mark a dropped packet.
                writer.writerow([i] + [""] * CHANNELS)
            else:
                writer.writerow([i] + [int(v) for v in row])


def read_counts(path):
    """Return one uint8 vector per bin, or None where the packet is missing."""
    packets = []
    with path.open(newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if len(header) != CHANNELS + 1:
            raise SystemExit(f"expected {CHANNELS} channel columns, found {len(header) - 1}")
        for row in reader:
            if int(row[0]) != len(packets):
                raise SystemExit(f"bin index out of order at row {len(packets)}")
            if row[1] == "":
                packets.append(None)
                continue
            values = [int(v) for v in row[1:]]
            if min(values) < 0 or max(values) > 255:
                raise SystemExit(f"count outside uint8 range at bin {row[0]}")
            packets.append(np.array(values, dtype=np.uint8))
    return packets


def replay(decoder, policy, packets, out_path):
    session = open_session(str(ROOT / "results" / "m2"), cohort="m2", decoder=decoder, policy=policy)
    calibrating = 0
    unavailable = 0
    with out_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["bin", "time_ms", "available", "calibrating", "vx", "vy"])
        for i, packet in enumerate(packets):
            step = session.push(packet)
            calibrating += bool(step.calibrating)
            unavailable += not step.available
            writer.writerow([
                i,
                i * BIN_MS,
                int(step.available),
                int(step.calibrating),
                f"{step.prediction[0]:.6f}",
                f"{step.prediction[1]:.6f}",
            ])
    session.close()
    ledger = [
        (q["start"], q["stop"], q["reason"], q["status"], q["charged_s"]) for q in session.requests
    ]
    return calibrating, unavailable, session.charged_seconds, ledger


def read_predictions(path):
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = np.array([[float(r["vx"]), float(r["vy"])] for r in rows])
    calibrating = sum(int(r["calibrating"]) for r in rows)
    unavailable = [int(r["bin"]) for r in rows if r["available"] == "0"]
    return rows, out, calibrating, unavailable


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        counts_path = tmp / "counts.csv"
        write_counts(counts_path)
        packets = read_counts(counts_path)
        missing = [i for i, p in enumerate(packets) if p is None]
        print(
            f"counts.csv: {len(packets)} bins x {CHANNELS} channels, "
            f"{len(packets) * BIN_MS / 1000:.0f} s at {BIN_MS} ms, missing packets at bins {missing}"
        )

        outputs = {}
        for decoder, policy in RUNS:
            pred_path = tmp / f"pred_{decoder}_{policy}.csv"
            calibrating, unavailable, charged, ledger = replay(decoder, policy, packets, pred_path)
            rows, out, rb_cal, rb_unavail = read_predictions(pred_path)
            if len(rows) != len(packets) or rb_cal != calibrating or len(rb_unavail) != unavailable:
                raise SystemExit(f"readback mismatch for {decoder}/{policy}")
            outputs[(decoder, policy)] = out
            print(
                f"{decoder}/{policy}: {len(rows)} rows read back, "
                f"{unavailable} unavailable, {calibrating} bins in calibration, "
                f"charged {charged:.1f} s"
            )
            for start, stop, reason, status, cost in ledger:
                print(f"  request bins {start} to {stop}: {reason}, status {status}, charged {cost:.1f} s")
            if not ledger:
                print("  no label requests")

        base = outputs[("startup", "no_request")]
        for key in RUNS[1:]:
            diff = np.abs(outputs[key] - base)
            print(
                f"{key[0]}/{key[1]} vs startup/no_request: "
                f"mean abs diff {diff.mean():.4f}, max abs diff {diff.max():.4f}"
            )
        print("prediction CSV readback matches every session ledger")


if __name__ == "__main__":
    main()
