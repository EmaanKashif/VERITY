# VERITY: probabilistic image forensics

React + FastAPI web app that estimates whether an image is AI-generated and reports a **calibrated probability with an
uncertainty interval**, abstaining when the evidence is weak. Images only.

```
image -> canonicalise -> detector (Community Forensics ViT-S/16) -> raw logit
      -> calibration (Platt / isotonic) -> Bayes prior shift -> posterior + bootstrap interval
      -> decide / abstain (expected-cost thresholds, stability check)
```

## What is in the box

| Part | Where |
|---|---|
| Probability engine (calibration, Bayes, metrics, abstention) | `backend/app/probability.py` |
| Detector wrapper (raw logits, pinned revision) | `backend/app/detector.py` |
| API (`/api/analyze`, `/api/metrics`, `/api/health`) | `backend/app/main.py` |
| Data sampling, scoring, calibration + evaluation | `backend/ml/` |
| Tests (16) | `backend/tests/` |
| UI: Analyze, Performance, Methodology | `frontend/src/` |

**Nothing in the Performance page is typed in.** `backend/artifacts/` ships empty. Until you run the pipeline the app shows
the raw detector score only and says so. All accuracy, Brier, ECE and AUROC figures come from `python -m ml.calibrate`.

## Setup (Windows PowerShell; on macOS/Linux use `source .venv/bin/activate`)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q                 # 16 tests; no GPU or download needed
```

On Linux without a GPU install torch first: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

## 1. Day-1 gate: does the model run on your laptop?

```powershell
git clone --depth 1 https://github.com/JeongsooP/Community-Forensics
python -m ml.day1_check --fake-dir Community-Forensics/test_images --real-dir C:\path\to\some\phone\photos
python -m ml.peek_openfake          # optional: see what OpenFake contains
```

Needs: latency under about 3 s per image and fakes scoring higher than reals. If it is too slow, score on Colab (copy `backend/` and run step 3 there).

## 2. Sample data (about 3,000 images)

```powershell
python -m ml.sample --scale 0.1     # 300-image smoke test first
python -m ml.sample                 # full sample (resets and overwrites data/images)
```

Splits: calibration 1,000 and development 500 (disjoint, from `core/validation`), Test A 1,000 (`core/test`, unseen generators and real sources),
Test B 500 (`reddit/test`, in the wild). Larger sample: `--scale 2`. The script aborts if any row appears in two splits.

## 3. Score, then calibrate and evaluate

```powershell
python -m ml.score                  # resumable; about 4,000 forward passes in total
python -m ml.calibrate              # writes artifacts/calibrator.json and artifacts/metrics.json
```

If you used `--scale` other than 1, run `python -m ml.calibrate --scale <value>` so the value is recorded in the metrics file.

## 4. Run the app

```powershell
# terminal 1 (backend/)
uvicorn app.main:app --port 8000
# terminal 2
cd ..\frontend
npm install
npm run dev                         # http://localhost:5173
```

Single-process demo: `npm run build` in `frontend/`, then the backend serves the UI at http://localhost:8000.

`VERITY_DEV_STUB=1` starts the API with a placeholder detector so you can click through the UI without PyTorch. It prints a red banner everywhere. Never use it for the demo or the report.

## Honest caveats for your report

- The detector is a pretrained third-party model; accuracy on new generators is unknown until you measure it, and may be poor. Report what `metrics.json` says, including bad numbers.
- Test splits have hundreds of images, so quote the bootstrap intervals shown in the app.
- The Bayes prior shift assumes P(score | class) transfers; the shift table on the Performance page tests this.
- The detector's own training data may overlap with web sources in OpenFake. Test A uses held-out generators and different real sources, which reduces but does not eliminate this.
- Licences: OpenFake is CC-BY-NC-4.0 (non-commercial); the Community Forensics code and weights are MIT.
