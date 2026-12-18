"""Stream a few OpenFake rows per split and print label/generator/format mix. python -m ml.peek_openfake"""
import io
from collections import Counter

from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image

from ml import config as C

N = 80
for config, split in [("core", "validation"), ("core", "test"), ("reddit", "test")]:
    print(f"\n=== {config}/{split} ===")
    ds = load_dataset(C.REPO, config, split=split, streaming=True, revision=C.REVISION)
    ds = ds.cast_column("image", HFImage(decode=False)).shuffle(seed=0, buffer_size=N)
    labels, models, fmt = Counter(), Counter(), Counter()
    for i, r in enumerate(ds):
        if i >= N:
            break
        im = Image.open(io.BytesIO(r["image"]["bytes"]))
        labels[r["label"]] += 1
        models[(r["label"], r["model"])] += 1
        fmt[(r["label"], im.format)] += 1
    print("labels:", dict(labels))
    print("top (label, model):", models.most_common(10))
    print("file format by label:", dict(fmt))
