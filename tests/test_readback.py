import hashlib
import json
from pathlib import Path

import pytest

from study.check_report import parts, recover


@pytest.mark.parametrize("name,repeat", [("change", 1), ("restore", 4)])
def test_large_summaries_fit_and_recover_exactly(name, repeat):
    doc = json.loads(Path("results", name + ".json").read_text())
    payload = (json.dumps([doc] * repeat, indent=2) + "\n").encode()
    sequence = parts(payload)
    assert 0 < len(sequence) <= 9
    assert sequence[0].startswith("zlib64:") == (repeat > 1)
    rows = [dict(title="check sha256", message=hashlib.sha256(payload).hexdigest())]
    for i, t in enumerate(sequence):
        rows.append(dict(title=f"check part {i:03d}", message=t))
    assert recover(reversed(rows), "check") == payload
    rows[0]["message"] = "0" * 64
    with pytest.raises(ValueError, match="digest"):
        recover(rows, "check")
