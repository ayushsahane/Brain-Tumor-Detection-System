# 🧠 Brain Tumor Detector v2 · MLOps edition

v2 turns my published brain-tumor CNN ([IRJET paper](https://www.irjet.net/archives/V12/i3/IRJET-V12I3146.pdf))
from a research notebook into a **production-style ML service**: honest evaluation,
experiment tracking, a model API with explanations, Docker, cloud deployment, CI and
drift monitoring.

**Stack:** TensorFlow/Keras · MLflow · FastAPI · Grad-CAM · Docker · Google Cloud Run ·
Prometheus metrics · GitHub Actions · pytest

![Demo](docs/demo.png)

> ⚠️ Research and education project. Not a medical device; never use it for diagnosis.

---

## What changed from v1, and why it matters

Auditing v1 before building on it surfaced two serious problems:

### 1. Data leakage made v1 look perfect
The public brain-MRI datasets contain the **same scans saved many times** (renamed,
brightened). Perceptual hashing found that **1,939 of 2,307 images are near-duplicates**,
leaving only **841 genuinely different scans**. v1 shuffled images randomly before every
split, so copies of a scan landed in both training and testing. Its 100% accuracy
measured memory, not skill.

v2 groups near-duplicates (perceptual hash + union-find) and keeps each group entirely
in train, validation **or** test. Proof of the leak: the v1 model scores a "perfect"
**100% on v2's test set**, because it had already seen those scans.

### 2. Training/serving skew
v1 trained on pixels scaled to 0–1 but its app fed the model raw 0–255 pixels. That
alone changes v1's accuracy from 100% to 96% on the same images. v2 has **one shared
preprocessing module** (`brainmri/preprocess.py`) used by training, evaluation and the
API, and tests that check it.

## Honest results (347 held-out scans, never seen in training)

| Model | Accuracy | Sensitivity | Specificity | ROC AUC | Missed tumors | False alarms |
|---|---|---|---|---|---|---|
| v1 architecture, leak-free split | 89.3% | **93.3%** | 85.8% | 0.958 | 11 | 26 |
| **v2 augmented (served)** | **91.6%** | 87.2% | **95.6%** | **0.967** | 21 | **8** |

- The decision threshold is chosen on the **validation** set (target sensitivity 90%),
  then frozen and reported on the untouched test set. The test set never influences a decision.
- **Trade-off:** augmentation gives the better model overall (AUC, accuracy, far fewer
  false alarms), but misses more tumors. For real screening, sensitivity would come first;
  serving the baseline instead is one command (`python scripts/train.py --arch baseline --promote`).

<p align="center">
  <img src="docs/confusion_matrix_test.png" width="320" alt="Confusion matrix">
</p>

## Explainability: Grad-CAM

Every prediction can return a heatmap of the regions that drove the decision.

![Grad-CAM examples](docs/gradcam_examples.png)

*Held-out test scans, including the model's mistakes (3rd: missed tumor; 5th: false alarm).*
Grad-CAM uses the **logit** rather than the probability. With the probability, confident
predictions (p ≈ 1.0) have vanishing gradients and give blank heatmaps.

## Architecture

```mermaid
flowchart LR
    A[model/cropped<br/>2,307 MRI images] --> B[prepare_data.py<br/>perceptual hash +<br/>group-aware split]
    B --> C[train.py<br/>TensorFlow CNN]
    C -->|params, metrics,<br/>plots, model| D[(MLflow tracking<br/>+ model registry)]
    C -->|--promote| E[artifacts/<br/>model + model card]
    E --> F[FastAPI service<br/>/predict + Grad-CAM]
    F --> G[Docker image]
    G --> H[Google Cloud Run]
    F -->|JSON prediction logs<br/>+ /metrics| I[drift_report.py<br/>PSI vs training data]
    J[GitHub Actions] -->|tests + docker build| G
```

## MLOps components

| Component | Where | What it does |
|---|---|---|
| Leak-free split | `brainmri/data.py`, `scripts/prepare_data.py` | Groups near-duplicate scans, stratified group split, saved to `data/splits.csv` |
| Experiment tracking | `scripts/train.py` + MLflow | Logs params, per-epoch metrics, test metrics, confusion matrices, Grad-CAM plots, the model and its signature; registers promoted models |
| Model card | `artifacts/model_card.json` | Version, MLflow run, threshold rule, honest test metrics, intended use |
| Model API | `api/main.py` | `/predict` (+ Grad-CAM), `/health`, `/model-info`, `/metrics`, demo page, OpenAPI docs at `/docs` |
| Container | `Dockerfile` | Slim CPU image, non-root user, health check, honours Cloud Run's `$PORT` |
| Monitoring | `/metrics`, `monitoring/drift_report.py` | Prometheus counters/latency; JSON prediction logs; PSI drift on input brightness and predicted probabilities |
| CI | `.github/workflows/v2-ci.yml` | Rebuilds the split, runs 15 tests, builds the image and smoke-tests `/health` |

### Drift monitoring demo
Simulated traffic from held-out scans stays **🟢 stable** (PSI 0.05). Darkening the scans
by 50%, as a scanner or preprocessing change might, triggers **🔴 significant shift**
(PSI 4.7). It also exposes a silent failure: the model's share of "tumor" predictions
drops from 44% to 33%, even though the true mix hasn't changed.

## Run it

Step-by-step instructions for a Mac: **[SETUP_MAC.md](SETUP_MAC.md)**. Deployment: **[DEPLOY.md](DEPLOY.md)**.

```bash
cd v2
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/prepare_data.py                      # leak-free split
python scripts/train.py --arch baseline             # experiment 1
python scripts/train.py --arch augmented --promote  # experiment 2 -> served model
mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare runs at http://localhost:5000
uvicorn api.main:app --port 8000                    # API + demo at http://localhost:8000
pytest                                              # 15 tests
```

## Project layout

```
v2/
├── brainmri/            shared library: config, preprocessing, data split, model, Grad-CAM, metrics
├── scripts/             prepare_data · train · evaluate_v1 · simulate_traffic
├── api/                 FastAPI app + demo page (static/)
├── monitoring/          drift_report.py
├── artifacts/           served model, model card, reference stats for drift
├── data/splits.csv      which image is in train / val / test
├── tests/               15 tests: preprocessing, split integrity, Grad-CAM, API
├── params.yaml          all settings in one place
├── Dockerfile · requirements.txt · requirements-serve.txt
```

## Limitations
- A small CNN on 50×50 images of 841 unique scans from public datasets of unknown
  provenance. Results won't transfer to real clinical images without far more data,
  external validation and regulatory work.
- Grad-CAM shows what influenced the model, not where a tumor is.

---
**Ayush Sahane** · [Portfolio](https://ayushsahane.vercel.app) · [LinkedIn](https://www.linkedin.com/in/ayush-sahane/)
