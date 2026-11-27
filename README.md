# employee-attrition-mlops

End-to-end MLOps system that predicts whether an employee will leave the company
(**Attrition: Yes / No**) using the IBM HR Analytics dataset.

---

## Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Data | pandas, numpy |
| Modelling | scikit-learn, XGBoost, imbalanced-learn |
| Experiment tracking | MLflow |
| API | FastAPI + Uvicorn |
| Dashboard | Streamlit + Plotly |
| Containerisation | Docker |
| Orchestration | Kubernetes |
| CI/CD | GitHub Actions |
| Observability | Prometheus + Grafana |
| Testing | pytest + pytest-cov |

---

## Project Structure

```
employee-attrition-mlops/
├── data/
│   ├── raw/              # Original, immutable data (gitignored)
│   ├── processed/        # Cleaned, feature-engineered splits
│   └── drift_log.db      # SQLite prediction log for drift monitoring
├── notebooks/
│   └── EDA.ipynb         # Exploratory data analysis
├── src/
│   ├── config.py             # All paths, params, seeds — single source of truth
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── drift.py              # PSI + KS drift detection, Prometheus gauges, HTML reports
├── models/               # Serialised artefacts (gitignored)
├── reports/
│   └── drift/            # Auto-generated HTML drift reports
├── api/
│   └── main.py           # FastAPI: /predict, /predict/batch, /drift-report, /health
├── dashboard/
│   └── app.py            # Streamlit dashboard
├── tests/
│   ├── test_preprocessing.py
│   └── test_api.py
├── docker/
│   ├── Dockerfile
│   └── Dockerfile.dashboard
├── k8s/
│   ├── namespace.yaml    # attrition namespace
│   ├── configmap.yaml    # Non-sensitive runtime config
│   ├── deployment.yaml   # 2 replicas, probes, resource limits
│   ├── service.yaml      # ClusterIP + NodePort
│   └── hpa.yaml          # HPA: 2–8 pods, CPU 70% / memory 80%
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
├── .github/
│   └── workflows/
│       └── ci-cd.yml     # lint → test → docker build/push → k8s deploy
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Clone & create virtual environment
python -m venv .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place the IBM HR dataset in data/raw/
#    Download: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

# 4. Preprocess
python src/data_preprocessing.py

# 5. Train
python src/train.py

# 6. Evaluate
python src/evaluate.py

# 7. Serve the API
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 8. Launch the dashboard
streamlit run dashboard/app.py
```

---

## Dashboard

The Streamlit multi-page dashboard provides interactive visualisation of HR analytics, live risk predictions, and MLOps monitoring.

```
dashboard/
├── app.py                       # Entry point — landing page, sidebar, API status indicator
├── .streamlit/config.toml       # Theme (primary #1F6FEB, wide layout)
├── pages/
│   ├── 1_HR_Dashboard.py        # KPI cards, 6 Plotly charts, high-risk employee table
│   ├── 2_Prediction_System.py   # Tabbed input form → risk gauge + factors + history
│   └── 3_MLOps_Dashboard.py     # Model info, MLflow comparison, live metrics, drift gauge
├── components/
│   ├── api_client.py            # All FastAPI calls (Session + retries + timeouts)
│   ├── cards.py                 # KPI card, kpi_row, api_status_indicator
│   ├── charts.py                # 10 Plotly chart factory functions
│   └── footer.py                # Shared page footer
└── utils/
    ├── data_loader.py           # @st.cache_data CSV loader + filter helper
    └── theme.py                 # PALETTE, RISK_COLORS, inject_css(), risk_badge_html()
```

### Running the dashboard

```bash
# Start the FastAPI service first (required for predictions and metrics)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# In a second terminal, start the dashboard
streamlit run dashboard/app.py
# → http://localhost:8501
```

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `API_URL` | `http://localhost:8000` | FastAPI base URL |
| `MLFLOW_TRACKING_URI` | `file:./mlruns` | MLflow tracking server |
| `MLFLOW_UI_URL` | `http://localhost:5000` | MLflow UI link on MLOps page |
| `GRAFANA_URL` | `http://localhost:3000` | Grafana link on MLOps page |

```bash
# Example: custom URLs
API_URL=http://api:8000 MLFLOW_UI_URL=http://mlflow:5000 streamlit run dashboard/app.py
```

### Screenshots

> _Capture after running locally and add to `docs/screenshots/`._
> - `hr_dashboard.png` — HR Dashboard with sidebar filters
> - `prediction.png`  — Prediction System with High-risk result + gauge
> - `mlops.png`       — MLOps Dashboard with live Prometheus metrics

---

## Data Drift Monitoring

The API automatically logs every prediction to a SQLite database (`data/drift_log.db`).
Once ≥ 50 predictions have been logged, drift can be computed.

```bash
# Trigger drift check via the API (returns JSON + saves HTML report)
curl http://localhost:8000/drift-report

# Get the HTML report directly
curl "http://localhost:8000/drift-report?fmt=html" -o drift.html

# Run a drift check from the CLI
python -m src.drift

# Skip HTML report
python -m src.drift --no-html

# Use a custom window size
python -m src.drift --window 1000
```

HTML reports are saved to `reports/drift/drift_<timestamp>.html`.

PSI thresholds (configurable in `src/config.py`):

| PSI range | Status | Meaning |
|---|---|---|
| < 0.10 | OK | Stable distribution |
| 0.10 – 0.25 | Warning | Monitor closely, consider retraining |
| ≥ 0.25 | Critical | Significant shift — retrain the model |

Prometheus gauges exposed:
- `attrition_drift_psi{feature="..."}` — per-feature PSI score
- `attrition_drift_ks_statistic{feature="..."}` — KS test statistic
- `attrition_drift_overall_score` — mean PSI across all features
- `attrition_drift_drifted_feature_count` — number of features with PSI ≥ 0.10

---

## CI/CD (GitHub Actions)

The workflow at `.github/workflows/ci-cd.yml` runs on every push and pull request to `main`:

| Job | Trigger | What it does |
|---|---|---|
| lint | every push/PR | ruff + mypy (with pip cache) |
| test | after lint | pytest + coverage ≥ 80 % (with pip cache) |
| docker-build | main branch only | builds + pushes to `ghcr.io` with layer cache |
| deploy | main branch only | placeholder — uncomment kubectl steps after adding `KUBECONFIG` secret |

Required GitHub secrets for the deploy job:
- `KUBECONFIG` — base64-encoded kubeconfig: `base64 -w 0 ~/.kube/config`
- `K8S_NAMESPACE` — target namespace (default: `attrition`)

---

## MLflow UI

```bash
mlflow ui --port 5000
# → http://localhost:5000
```

---

## Running Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Docker

```bash
docker build -f docker/Dockerfile -t employee-attrition-api:latest .
docker run -p 8000:8000 employee-attrition-api:latest
```

---

## Kubernetes

### Apply all manifests

```bash
# Apply namespace first, then everything else
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/
```

### Local development with minikube

```bash
# 1. Start minikube (allocate enough memory for the ML model)
minikube start --cpus=4 --memory=4g --driver=docker

# 2. Enable the metrics-server addon (required for HPA)
minikube addons enable metrics-server

# 3. Point your shell's Docker daemon at minikube's registry
#    so the image you build is immediately visible inside the cluster
eval $(minikube docker-env)

# 4. Build the image inside minikube (no registry push needed)
docker build -f docker/Dockerfile -t employee-attrition-api:latest .

# 5. Apply the manifests
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/

# 6. Wait for pods to be ready
kubectl rollout status deployment/attrition-api -n attrition

# 7. Open the NodePort service directly in your browser
minikube service attrition-api-nodeport -n attrition --url
# → prints something like http://192.168.49.2:30080

# 8. Verify health
curl http://$(minikube ip):30080/health
```

### Local development with kind

```bash
# 1. Create a cluster with port-mapping so localhost:30080 reaches the NodePort
cat <<EOF | kind create cluster --name attrition --config=-
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    extraPortMappings:
      - containerPort: 30080
        hostPort: 30080
        protocol: TCP
EOF

# 2. Load the image into kind (no registry needed)
kind load docker-image employee-attrition-api:latest --name attrition

# 3. Install metrics-server for HPA support
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
# Patch to disable TLS verification inside kind (not needed in real clusters)
kubectl patch deployment metrics-server -n kube-system \
  --type=json \
  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'

# 4. Apply the manifests
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/

# 5. Verify
kubectl rollout status deployment/attrition-api -n attrition
curl http://localhost:30080/health

# 6. Watch the HPA scale
kubectl get hpa attrition-api-hpa -n attrition -w
```

### Useful kubectl commands

```bash
# Check pod status
kubectl get pods -n attrition

# Stream API logs
kubectl logs -f deployment/attrition-api -n attrition

# Describe a pod (shows probe failures, OOM events, etc.)
kubectl describe pod -l app=attrition-api -n attrition

# Check HPA status
kubectl get hpa -n attrition

# Apply a config change (triggers rolling update automatically)
kubectl apply -f k8s/configmap.yaml

# Delete everything in the namespace
kubectl delete namespace attrition
```

---

## Key Design Decisions

- **Class imbalance**: attrition (~16 % positive rate) is handled with SMOTE
  during training and evaluated with precision, recall, F1, and ROC-AUC rather
  than accuracy alone.
- **Config-driven**: all paths, hyper-parameters, and constants live in
  `src/config.py` — nothing is hardcoded elsewhere.
- **Reproducibility**: every random operation seeds from `config.RANDOM_SEED`.

---

## TODO

- [x] Complete EDA notebook
- [x] Implement data preprocessing pipeline
- [x] Implement training script with MLflow logging
- [x] Implement evaluation script
- [x] Implement FastAPI prediction endpoint (`/predict`, `/predict/batch`)
- [x] Build Streamlit dashboard
- [x] Add Prometheus metrics to API
- [x] Configure Grafana dashboards
- [x] Write unit tests
- [x] Data drift monitoring (`src/drift.py` — PSI + KS + HTML reports + `/drift-report` endpoint)
- [x] Finalise CI/CD pipeline (lint → test → docker push → k8s deploy placeholder)
- [x] Kubernetes manifests (namespace, ConfigMap, Deployment, Service, HPA)
- [x] Dashboard UI foundation (multi-page app, components, utils, theme)
- [x] HR Dashboard page (KPI cards, 6 charts, sidebar filters, high-risk table)
- [x] Prediction System page (form, gauge, risk factors, session history)
- [x] MLOps Dashboard page (model status, MLflow comparison, live metrics, drift gauge)
- [x] Dashboard UI polish (tooltips, footer, empty states, steering-spec colors)
- [x] Dashboard tests (`tests/test_dashboard.py` — AppTest + api_client mocking)
