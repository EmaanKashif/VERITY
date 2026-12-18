"""
Day 1 gate: does the detector load, run, and run fast enough on THIS machine?
  python -m ml.day1_check --fake-dir Community-Forensics/test_images --real-dir path/to/your/photos
(5 DALL-E 2 images ship in the authors' repo under test_images/ : git clone --depth 1 https://github.com/JeongsooP/Community-Forensics)
"""
import argparse
import statistics
import time
from pathlib import Path

import psutil
from PIL import Image

from app import canon
from app.probability import sigmoid

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake-dir")
    ap.add_argument("--real-dir")
    ap.add_argument("--max-per-class", type=int, default=10)
    a = ap.parse_args()
    from app.detector import Detector
    t = time.time()
    det = Detector()
    print(f"[1] loaded on {det.device} in {time.time() - t:.1f}s")
    items = []
    for lab, d in (("fake", a.fake_dir), ("real", a.real_dir)):
        if d:
            for p in sorted(Path(d).iterdir())[: a.max_per_class * 3]:
                if p.suffix.lower() in EXT and sum(1 for i in items if i[0] == lab) < a.max_per_class:
                    items.append((lab, p.name, canon.canonicalize(Image.open(p))))
    if not items:
        raise SystemExit("no images found")
    det.logits([items[0][2]])
    times, sc = [], {"fake": [], "real": []}
    for lab, name, im in items:
        t = time.time()
        z = float(det.logits([im])[0])
        times.append(time.time() - t)
        sc[lab].append(z)
        print(f"{lab:<5} {name[:30]:<30} logit {z:8.2f}  sigmoid {sigmoid(z):.3f}  {times[-1]:.2f}s")
    rss = psutil.Process().memory_info().rss / 1e9
    med = statistics.median(times)
    print(f"[2] median {med:.2f}s/image, memory {rss:.2f} GB, est. 4,000 passes: {4000 * med / 60:.0f} min")
    print(f"[3] latency <3s: {'PASS' if med < 3 else 'FAIL -> score in Colab'}; memory <4GB: {'PASS' if rss < 4 else 'CHECK'}")
    if sc["fake"] and sc["real"]:
        ok = statistics.mean(sc["fake"]) > statistics.mean(sc["real"])
        print(f"    ordering (fakes score higher than reals): {'PASS' if ok else 'FAIL - tell me'}")


if __name__ == "__main__":
    main()
