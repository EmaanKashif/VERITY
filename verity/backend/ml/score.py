"""
Score every sampled image with the detector and store RAW logits.
  python -m ml.score                 # all splits (resumable)
  python -m ml.score --splits dev    # one split
Dev also gets logits for two perturbed copies (JPEG q75, 0.75x resize) for the stability check.
"""
import argparse
import csv
import time
from pathlib import Path

from PIL import Image

from app import canon
from ml import config as C


def read_manifest(data, split):
    with open(data / f"manifest_{split}.csv") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=C.SPLITS)
    ap.add_argument("--data", type=Path, default=C.DATA)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    from app.detector import Detector  # imported late so other scripts work without torch
    det = Detector()
    print(f"detector on {det.device}")

    for split in a.splits:
        rows = read_manifest(a.data, split)
        perturb = split == "dev"
        out_path = a.data / f"scores_{split}.csv"
        cols = ["file", "label", "model", "logit"] + (["logit_jpeg75", "logit_resize075"] if perturb else [])
        done = set()
        if out_path.exists():
            with open(out_path) as f:
                done = {r["file"] for r in csv.DictReader(f)}
        todo = [r for r in rows if r["file"] not in done]
        print(f"== {split}: {len(todo)} to score ({len(done)} already done)")
        new = not out_path.exists()
        t0 = time.time()
        with open(out_path, "a", newline="") as f:
            w = csv.DictWriter(f, cols)
            if new:
                w.writeheader()
            for i in range(0, len(todo), a.batch):
                chunk = todo[i:i + a.batch]
                imgs = []
                for r in chunk:
                    im = Image.open(a.data / "images" / split / r["file"])
                    im.load()
                    imgs.append(im)
                z = det.logits(imgs)
                if perturb:
                    ps = [canon.perturbations(im) for im in imgs]
                    zj = det.logits([p["jpeg75"] for p in ps])
                    zr = det.logits([p["resize075"] for p in ps])
                for j, r in enumerate(chunk):
                    row = {"file": r["file"], "label": r["label"], "model": r["model"], "logit": f"{z[j]:.6f}"}
                    if perturb:
                        row["logit_jpeg75"] = f"{zj[j]:.6f}"
                        row["logit_resize075"] = f"{zr[j]:.6f}"
                    w.writerow(row)
                f.flush()
                n = i + len(chunk)
                el = time.time() - t0
                print(f"  {n}/{len(todo)}  {el:.0f}s elapsed, ~{el / n * (len(todo) - n):.0f}s left", flush=True)
    print("done. Next: python -m ml.calibrate")


if __name__ == "__main__":
    main()
