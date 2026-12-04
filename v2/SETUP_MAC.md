# Setup guide for Mac (beginner-friendly)

Everything happens in **VS Code** and its terminal. First-time setup takes about 20 minutes.

---

## Step 1: Install Python 3.13

TensorFlow does **not** support Python 3.15 yet (your Mac's default), so this project
uses Python 3.13. It installs alongside 3.15 without affecting it.

1. Go to **https://www.python.org/downloads/macos/**
2. Find the latest **Python 3.13.x** release and download the **macOS 64-bit universal2 installer**.
3. Open it and click **Continue → Agree → Install**.

Check in the terminal:
```bash
python3.13 --version
```
You should see `Python 3.13.x`. ✅

## Step 2: Add the v2 files to your project

1. Unzip the download. It contains a **`v2`** folder, a **`.github`** folder and a **`README.md`**.
2. Copy all three into your `Brain-Tumor-Detection-System` folder (replace `README.md` when asked).

   > `.github` is hidden in Finder. Press **Cmd + Shift + .** to show hidden files.
3. In VS Code: **File → Open Folder…** → choose `Brain-Tumor-Detection-System`.
4. Open a terminal (**Terminal → New Terminal**) and go into v2:
   ```bash
   cd v2
   ```

## Step 3: Create the environment and install packages

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
You'll see `(.venv)` at the start of the line. Installing takes 3–5 minutes (TensorFlow is big).

Then in VS Code: `Cmd + Shift + P` → **Python: Select Interpreter** → choose the one in **`v2/.venv`**.

## Step 4: Check everything works

```bash
pytest
```
You should see **15 passed**. ✅ (This uses the trained model that's already included.)

## Step 5: Create the leak-free split

```bash
python scripts/prepare_data.py
```
It prints how many duplicates it found (1,939 of 2,307 images) and the train/val/test sizes.

## Step 6: Train and track experiments with MLflow

Run two experiments (about 2–4 minutes each on an M-series Mac):
```bash
python scripts/train.py --arch baseline
python scripts/train.py --arch augmented --promote
```
`--promote` makes that model the one the API serves (it updates `artifacts/`).

Now look at the experiments:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open **http://localhost:5000** → experiment **brain-tumor-detector-v2**:
- Tick both runs → **Compare** to see the metrics side by side.
- Click a run → **Artifacts → plots** for the confusion matrix and Grad-CAM examples.
- **Models** tab: the registered `brain-tumor-cnn` model.

Stop MLflow with **Ctrl + C**.

Optional, to see v1's problems with numbers:
```bash
python scripts/evaluate_v1.py
```

## Step 7: Run the API and demo page

```bash
uvicorn api.main:app --port 8000
```
- **http://localhost:8000**: demo page (click a sample scan, or upload one)
- **http://localhost:8000/docs**: interactive API docs (try `POST /predict` there)
- **http://localhost:8000/metrics**: Prometheus metrics

Keep it running for Step 8. (Stop it later with **Ctrl + C**.)

## Step 8: Monitoring demo

Open a **second terminal** (click **+** in the terminal panel), then:
```bash
cd v2
source .venv/bin/activate
python scripts/simulate_traffic.py
python monitoring/drift_report.py
```
Everything should be 🟢 **stable**. Now simulate a scanner change (darker images):
```bash
python scripts/simulate_traffic.py --darken 0.5
python monitoring/drift_report.py
```
It now shows 🔴 **significant shift**. The report is saved to `monitoring/drift_report.md`.

> To start fresh later, delete `logs/predictions.jsonl`.

## Step 9: Docker (optional, needed for deployment)

1. Install **Docker Desktop for Mac (Apple chip)** from https://www.docker.com/products/docker-desktop/, open it, and wait until it says *running*.
2. Build and run (from the `v2` folder):
   ```bash
   docker build -t brain-tumor-api .
   docker run -p 8000:8080 brain-tumor-api
   ```
3. Open **http://localhost:8000**. The same app, now running inside a container. **Ctrl + C** stops it.

## Step 10: Push to GitHub

From the main project folder:
```bash
cd ..
git add .
git commit -m "Add v2: MLOps pipeline, FastAPI, Grad-CAM, Docker, monitoring"
git push origin main
```
On GitHub, the **Actions** tab will show the `v2-ci` workflow running the tests and Docker build.

Then deploy: see **[DEPLOY.md](DEPLOY.md)**.

---

## Every time you come back

```bash
cd v2
source .venv/bin/activate
uvicorn api.main:app --port 8000
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `command not found: python3.13` | Install Python 3.13 (Step 1), then open a new terminal. |
| `No matching distribution found for tensorflow` | The environment uses Python 3.15. Delete `.venv` and redo Step 3 with `python3.13`. |
| `ModuleNotFoundError` | Activate the environment: `source .venv/bin/activate` |
| `Address already in use` | Something is already on that port: stop it with Ctrl + C, or use `--port 8001`. |
| `No data/splits.csv yet` | Run `python scripts/prepare_data.py` first. |
| Docker: `Cannot connect to the Docker daemon` | Open Docker Desktop and wait until it's running. |
| Lots of TensorFlow "I0000" log lines | Harmless info messages. |
