"""Preflight the on-disk identity, axes and clock. Never emit sample values."""

import hashlib
import json
from pathlib import Path

from .recordings import MANIFEST, files, load, validate_manifest


def main():
    out = {}
    validate_manifest()
    for cohort in MANIFEST:
        # Small shape probes include the first M2 minival. No test scores.
        subset = files(cohort) if cohort != "m2" else files(cohort, "minival")[:1]
        out[cohort] = []
        for asset in subset:
            r = load(cohort, asset)
            out[cohort].append(r.audit())
    out["manifest"] = hashlib.sha256(
        Path(__file__).with_name("assets.json").read_bytes()
    ).hexdigest()
    Path("runs").mkdir(exist_ok=True)
    Path("runs/audit.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
