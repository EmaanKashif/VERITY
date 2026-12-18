"""
Sample a class-balanced subset of OpenFake v2.0 and store canonical JPEGs.

Memory-safe and resumable: data files (parquet shards, ~100-150 MB each) are downloaded ONE AT A TIME
with retries, read in small batches, and deleted after use. No streaming/prefetching (that is what ran
out of memory before).

  python -m ml.sample --scale 0.1     # ~300 images, smoke test
  python -m ml.sample                 # full plan (~3,000 images, if the dataset has that many)

Splits: calibration + dev (disjoint, from core/validation), testA (core/test), testB (reddit/test).
If a split holds fewer images than planned, the script keeps what exists and says so.
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTP downloads: lower memory, fewer dropped connections

import argparse
import csv
import hashlib
import io
import math
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from app import canon
from ml import config as C

Image.MAX_IMAGE_PIXELS = 100_000_000
FIELDS = ["split", "file", "label", "model", "row_id", "image_sha256", "orig_w", "orig_h", "orig_format"]


def list_shards(config, split):
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(C.REPO, repo_type="dataset", revision=C.REVISION)
    shards = sorted(f for f in files if f.startswith(f"{config}/{split}-") and f.endswith(".parquet"))
    if not shards:
        prefixes = sorted({f.rsplit("-", 2)[0] for f in files if f.endswith(".parquet")})[:20]
        raise SystemExit(f"No parquet files for {config}/{split}. Available prefixes: {prefixes}")
    return shards


def fetch(shard, dest, tries=8):
    from huggingface_hub import hf_hub_download
    for attempt in range(1, tries + 1):
        try:
            return hf_hub_download(C.REPO, shard, repo_type="dataset", revision=C.REVISION, local_dir=str(dest))
        except Exception as e:  # network drops: wait and resume
            wait = min(60, 5 * attempt)
            print(f"  download problem ({type(e).__name__}); retry {attempt}/{tries} in {wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit(f"Could not download {shard}. Check your connection and run the same command again.")


def pick_rows(meta, need, shard_cap, model_cap, per_model, rng):
    """Choose row indices of one shard: random, per-class quota, cap per generator."""
    idx = {"real": [], "fake": []}
    for i, (lab, _m) in enumerate(meta):
        if lab in idx:
            idx[lab].append(i)
    chosen = set()
    for lab in ("real", "fake"):
        rng.shuffle(idx[lab])
        take, got = min(shard_cap, need[lab]), 0
        for i in idx[lab]:
            if got >= take:
                break
            m = meta[i][1]
            if lab == "fake" and per_model[m] >= model_cap:
                continue
            chosen.add(i)
            got += 1
            if lab == "fake":
                per_model[m] += 1
    return chosen


def sample_split(config, split, n_per_class, out_dir, shard_dir, rng, cap_models=True):
    shards = list_shards(config, split)
    rng.shuffle(shards)
    model_cap = max(5, math.ceil(0.12 * n_per_class)) if cap_models else 10 ** 9
    shard_cap = math.ceil(n_per_class / 3)
    counts, per_model, seen, rows = Counter(), Counter(), set(), []
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  {len(shards)} data files available; reading them one at a time")
    for k, shard in enumerate(shards, 1):
        need = {lab: n_per_class - counts[lab] for lab in ("real", "fake")}
        if max(need.values()) <= 0:
            break
        print(f"  file {k}/{len(shards)}: {shard}", flush=True)
        path = fetch(shard, shard_dir)
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        meta_cols = [c for c in ("label", "model") if c in names]
        mt = pf.read(columns=meta_cols).to_pydict()
        meta = list(zip(mt["label"], mt.get("model", [""] * len(mt["label"]))))
        chosen = pick_rows(meta, need, shard_cap, model_cap, per_model, rng)
        cols = [c for c in ("image", "label", "model", "row_id", "image_sha256") if c in names]
        pos = 0
        for batch in pf.iter_batches(batch_size=8, columns=cols):
            for j in range(batch.num_rows):
                if pos + j not in chosen:
                    continue
                get = lambda c: batch.column(c)[j].as_py() if c in cols else None  # noqa: E731
                lab, model = get("label"), get("model") or ""
                if counts[lab] >= n_per_class:
                    continue
                try:
                    raw = get("image")["bytes"]
                    img = Image.open(io.BytesIO(raw))
                    fmt, size = img.format, img.size
                    img.load()
                    jpg = canon.canonical_jpeg_bytes(img)
                except Exception:
                    continue
                rid = get("row_id") or hashlib.sha256(raw).hexdigest()[:24]
                rid = re.sub(r"[^A-Za-z0-9_-]", "_", str(rid))
                if rid in seen:
                    continue
                seen.add(rid)
                name = f"{lab}_{rid}.jpg"
                (out_dir / name).write_bytes(jpg)
                counts[lab] += 1
                rows.append({"file": name, "label": lab, "model": model, "row_id": rid,
                             "image_sha256": get("image_sha256") or "", "orig_w": size[0],
                             "orig_h": size[1], "orig_format": fmt})
            pos += batch.num_rows
        del pf
        try:
            os.remove(path)
        except OSError:
            pass
        print(f"    so far: {dict(counts)}", flush=True)
    for lab in ("real", "fake"):
        if counts[lab] < n_per_class:
            print(f"  WARNING: {config}/{split} has only {counts[lab]} usable '{lab}' images "
                  f"(wanted {n_per_class}). Continuing with what exists.")
    return rows


def write_manifest(split, rows, data):
    with open(data / f"manifest_{split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({"split": split, **r})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--data", type=Path, default=C.DATA)
    ap.add_argument("--buffer", type=int, default=0, help=argparse.SUPPRESS)  # old option, ignored
    a = ap.parse_args()
    img_root, shard_dir = a.data / "images", a.data / "_shards"
    rng = random.Random(C.SEED)

    for key, (config, split, base) in C.PLAN.items():
        n = max(10, round(base * a.scale))
        print(f"== {key}: {config}/{split}, up to {n} per class")
        tmp = img_root / key
        if tmp.exists():
            shutil.rmtree(tmp)
        rows = sample_split(config, split, n, tmp, shard_dir, rng, cap_models=(config != "reddit"))
        if key != "validation":
            write_manifest(key, rows, a.data)
            continue
        cal_rows, dev_rows = [], []  # deterministic disjoint 2:1 split of the validation pool, per class
        for lab in ("real", "fake"):
            sub = sorted((r for r in rows if r["label"] == lab),
                         key=lambda r: hashlib.sha256(r["row_id"].encode()).hexdigest())
            k = round(len(sub) * 2 / 3)
            cal_rows += sub[:k]
            dev_rows += sub[k:]
        for name, part in (("calibration", cal_rows), ("dev", dev_rows)):
            d = img_root / name
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
            for r in part:
                shutil.move(str(tmp / r["file"]), d / r["file"])
            write_manifest(name, part, a.data)
        shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(shard_dir, ignore_errors=True)

    ids = {}  # hard leakage check
    for s in C.SPLITS:
        with open(a.data / f"manifest_{s}.csv") as f:
            for r in csv.DictReader(f):
                if r["row_id"] in ids:
                    raise SystemExit(f"LEAK: {r['row_id']} in {ids[r['row_id']]} and {s}")
                ids[r["row_id"]] = s
    sizes = {s: sum(1 for v in ids.values() if v == s) for s in C.SPLITS}
    print(f"done. Images per split: {sizes}. No row_id overlap between splits. Next: python -m ml.score")


if __name__ == "__main__":
    main()