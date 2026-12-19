"""Make small aggregate summaries readable from the GitHub check itself."""

import hashlib
import json
import os
from pathlib import Path


def notice(title, text):
    safe = str(text).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::notice title={title}::{safe}", flush=True)


if __name__ == "__main__":
    stage = os.environ["STAGE"]
    if stage in (
        "native",
        "pilot",
        "within",
        "minival",
        "tune",
        "audit",
        "smoke",
        "transition",
        "identity",
        "verify",
        "licenses",
        "recheck",
        "change",
        "probe",
        "inventory",
        "clocks",
        "startup",
        "diagnostic",
    ):
        payload = Path(f"runs/{stage}.json").read_bytes()
        doc = json.loads(payload)
        notice(f"{stage} sha256", hashlib.sha256(payload).hexdigest())
        message = json.dumps(doc, separators=(",", ":"))
        for i in range(0, len(message), 3400):
            notice(f"{stage} part {i // 3400:03d}", message[i : i + 3400])
