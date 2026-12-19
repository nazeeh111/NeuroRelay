"""Identify direct dependency metadata without exporting host paths or software inventories."""

import hashlib
import json
from importlib.metadata import distribution
from pathlib import Path


def audit(name):
    dist = distribution(name)
    md = dist.metadata
    classifiers = [
        item.removeprefix("License :: ")
        for item in md.get_all("Classifier", [])
        if item.startswith("License :: ")
    ]
    declarations = {
        "license_expression": md.get("License-Expression"),
        "classifier": classifiers,
    }
    text = md.get("License", "").strip()
    if text:
        declarations["license_header"] = text.splitlines()[0][:95]
    docs = {}
    for f in dist.files or []:
        # Restrict to this dependency's license and notice material.
        if any(
            part.endswith(".dist-info") for part in f.parts
        ) and f.name.upper().split(".")[0] in (
            "LICENSE",
            "LICENCE",
            "COPYING",
            "NOTICE",
            "COPYRIGHT",
        ):
            key = "/".join(f.parts[1:])
            docs[key] = hashlib.sha256(dist.locate_file(f).read_bytes()).hexdigest()
    return dict(version=dist.version, declarations=declarations, license_digests=docs)


if __name__ == "__main__":
    reqs = Path("study/requirements.txt").read_text().splitlines()
    names = [
        line.split("==")[0]
        for line in reqs
        if line.strip() and not line.startswith("#")
    ]
    output = {n: audit(n) for n in names + ["falcon-challenge", "torch"]}
    for line in reqs:
        if "==" in line:
            key, version = line.split("==")
            if version != output[key]["version"]:
                raise ValueError("wrong dependency version")
    Path("runs").mkdir(exist_ok=True)
    Path("runs/licenses.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
