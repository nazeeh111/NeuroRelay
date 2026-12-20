"""Make small aggregate summaries readable from the GitHub check itself."""

import base64
import hashlib
import json
import os
import zlib
from pathlib import Path


def notice(title, text):
    safe = str(text).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::notice title={title}::{safe}", flush=True)


def parts(payload):
    """Reserve one notice for the checksum. Keep byte-exact long summaries."""
    compact = json.dumps(json.loads(payload), separators=(",", ":"))
    if len(compact) > 8 * 3400:
        compact = "zlib64:" + base64.b64encode(zlib.compress(payload, 9)).decode(
            "ascii"
        )
    if len(compact) > 9 * 3400:
        raise ValueError("aggregate exceeds the notice budget")
    return [compact[i : i + 3400] for i in range(0, len(compact), 3400)]


def recover(rows, stage):
    """Recover, checksum and parse a selected public result from check notices."""
    messages = {
        r["title"]: r["message"]
        for r in rows
        if (r.get("title") or "").startswith(stage + " ")
    }
    sequence = "".join(
        messages[n] for n in sorted(messages) if n.startswith(stage + " part ")
    )
    if sequence.startswith("zlib64:"):
        data = zlib.decompress(base64.b64decode(sequence[7:], validate=True))
    else:
        data = (json.dumps(json.loads(sequence), indent=2) + "\n").encode()
    if hashlib.sha256(data).hexdigest() != messages.get(stage + " sha256"):
        raise ValueError("summary digest mismatch")
    json.loads(data)
    return data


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
        notice(f"{stage} sha256", hashlib.sha256(payload).hexdigest())
        for i, text in enumerate(parts(payload)):
            notice(f"{stage} part {i:03d}", text)
