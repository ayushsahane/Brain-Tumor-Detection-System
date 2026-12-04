# Deploying the API

Two options. Both serve the same Docker image, with the demo page at `/` and the API at `/predict`.

| | Google Cloud Run | Hugging Face Spaces |
|---|---|---|
| Cost | Free tier (millions of requests/month), but **needs a billing card** | Free, **no card** |
| Resume value | "Deployed on Google Cloud Run" | "Deployed on Hugging Face" |
| Sleeps when idle | Scales to zero, wakes in ~10–20 s | Sleeps after ~48 h idle |

---

## Option A: Google Cloud Run

### A1. One-time setup
1. Create a Google Cloud account at https://console.cloud.google.com (new accounts get free credit).
2. Create a project (top bar → project picker → **New project**), e.g. `brain-tumor-v2`, and note its **Project ID**.
3. **Billing → Link a billing account** (required even for the free tier).
   Then **Billing → Budgets & alerts → Create budget** of e.g. $5 so you're emailed before any charge.
4. Install the Google Cloud CLI on your Mac:
   ```bash
   curl https://sdk.cloud.google.com | bash
   ```
   Press Enter to accept the defaults, then **close and reopen the terminal**.
5. Log in and choose the project:
   ```bash
   gcloud init
   ```
6. Enable the services Cloud Run needs (replace `YOUR_PROJECT_ID`):
   ```bash
   gcloud config set project YOUR_PROJECT_ID
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
   ```

### A2. Deploy (from the `v2` folder)
```bash
gcloud run deploy brain-tumor-api \
  --source . \
  --region australia-southeast1 \
  --allow-unauthenticated \
  --memory 2Gi --cpu 1 \
  --min-instances 0 --max-instances 2
```
- `--source .` uploads the folder; Google Cloud Build builds the Dockerfile for you (no local Docker needed).
- If asked to create an Artifact Registry repository, answer **Y**.
- `--min-instances 0` scales to zero when idle (free). `--max-instances 2` caps cost.

After 3–6 minutes it prints a **Service URL** like `https://brain-tumor-api-xxxx.australia-southeast1.run.app`.
Open it to see the demo page. Redeploy after changes with the same command.

### A3. Monitoring on Cloud Run
- **Cloud Console → Cloud Run → brain-tumor-api → Metrics**: request count, latency, errors, instances.
- **Logs** tab: each prediction appears as a JSON entry (`jsonPayload.event = "prediction"`).
- Drift report from cloud traffic:
  ```bash
  python scripts/simulate_traffic.py --url https://YOUR-SERVICE-URL     # optional: send test traffic
  gcloud logging read 'resource.type="cloud_run_revision" AND jsonPayload.event="prediction"' \
    --limit 1000 --format=json > cloud_logs.json
  python monitoring/drift_report.py --log cloud_logs.json
  ```

### Remove it later
```bash
gcloud run services delete brain-tumor-api --region australia-southeast1
```

---

## Option B: Hugging Face Spaces (free, no card)

1. Create a free account at https://huggingface.co and click **New → Space**.
   - Name: `brain-tumor-detector-v2` · SDK: **Docker** · Template: **Blank** · Hardware: **CPU basic (free)** · Public.
2. On the Space page, open **Files → Add file → Upload files**, and upload the contents of `v2/` **except**
   `.venv`, `mlruns`, `mlflow.db`, `logs` and `data`:
   `Dockerfile`, `requirements-serve.txt`, `params.yaml`, `brainmri/`, `api/`, `artifacts/`.
   (Folders can be dragged in.)
3. Edit the Space's `README.md` (Files → README.md → Edit) so the top looks like this:
   ```yaml
   ---
   title: Brain Tumor Detector v2
   emoji: 🧠
   colorFrom: green
   colorTo: blue
   sdk: docker
   app_port: 8080
   ---
   ```
4. The Space builds automatically (**Logs** tab, 5–8 minutes), then shows the demo page.
   Your public URL: `https://huggingface.co/spaces/YOUR-USERNAME/brain-tumor-detector-v2`.

---

After deploying, add the URL to the main README, your portfolio (as a "Live Demo" button)
and your resume.
