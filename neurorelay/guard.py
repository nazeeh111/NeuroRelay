"""Optional simultaneous-count check for research on corrupted streams."""

import numpy as np


class PacketGuard:
    """Replace simultaneous large outliers using training statistics only.

    Call on each packet just before pushing it into the decoder. Recreate
    for each recording. Inputs are neither modified nor retained. A missing
    packet remains missing. The counters are cumulative for the recording.
    """

    def __init__(self, model):
        c = model.channels
        n = model.lags[1]
        ceiling = model.mean[:c] + 6.0 * np.sqrt(n) * model.scale[:c]
        self.ceiling = np.maximum(np.ceil(ceiling), 1)
        self.center = np.rint(model.mean[:c]).clip(0, 255).astype(np.uint8)
        self.minimum = int(np.ceil(c * 0.05))
        self.packets = 0
        self.channels = 0

    def __call__(self, counts):
        if counts is None:
            return None
        x = np.asarray(counts)
        if x.shape != self.center.shape or x.dtype != np.uint8:
            raise ValueError("expected one unsigned 8-bit count per channel")
        high = x > self.ceiling
        n = int(np.count_nonzero(high))
        if n < self.minimum:
            return x
        self.packets += 1
        self.channels += n
        return np.where(high, self.center, x)
