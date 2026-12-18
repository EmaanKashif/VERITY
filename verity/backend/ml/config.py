from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
REPO = "ComplexDataLab/OpenFake"
REVISION = "v2.0"          # the version the paper's benchmark is reported on
SEED = 0

# images per CLASS at --scale 1  (total = 2 x sum = 3,000 images)
# calibration + dev come from core/validation (disjoint); tests come from untouched official test splits
POOL_VALIDATION = 750      # split 2:1 into calibration (500) and dev (250)
PLAN = {
    "validation": ("core", "validation", POOL_VALIDATION),
    "testA": ("core", "test", 500),      # unseen generators + unseen real sources (DOCCI, ImageNet)
    "testB": ("reddit", "test", 250),    # in-the-wild
}
SPLITS = ["calibration", "dev", "testA", "testB"]
