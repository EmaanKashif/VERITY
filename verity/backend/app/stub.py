"""
DEV-ONLY stand-in detector (VERITY_DEV_STUB=1). It is NOT a forensic model: it maps
mean brightness to a fake logit so the UI and API can be exercised without PyTorch.
The API marks every response made with it (dev_stub = true) and the UI shows a banner.
"""
import numpy as np


class StubDetector:
    name = "DEV STUB (not a real detector)"
    device = "stub"

    def logits(self, images):
        out = []
        for im in images:
            g = np.asarray(im.convert("L").resize((64, 64)), float) / 255.0
            out.append((g.mean() - 0.5) * 12.0)
        return np.array(out)
