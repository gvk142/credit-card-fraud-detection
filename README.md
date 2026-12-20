# Credit Card Fraud Detection

A machine-learning project that trains an XGBoost classifier for credit-card fraud detection and serves predictions through a FastAPI application. The project also includes a reference-data drift check, MLflow metric logging, a Docker image definition, and Kubernetes deployment examples.

> **Project status:** This is an educational and experimental project, not a production fraud-detection service. The API accepts the 30 numeric transaction fields described below. Review [Known limitations](#known-limitations) before using the model for real-world decisions.

## Project overview

The training notebook uses the `mlg-ulb/creditcardfraud` dataset from Kaggle. It trains an XGBoost classifier, evaluates candidate decision thresholds on a validation split, and exports an XGBoost JSON model. The API loads that JSON artifact and exposes single-transaction predictions, batch predictions, a health response, and a feature-drift check.

The serving API uses the 30 input features `Time`, `V1` through `V28`, and `Amount`. It does not accept a transaction identifier or the `Class` label.

## Repository contents

| File | Purpose |
| --- | --- |
| [`CreditCardFraudDetection.ipynb`](CreditCardFraudDetection.ipynb) | Notebook containing the training and evaluation workflow |
| [`app.py`](app.py) | FastAPI application, model loading, prediction routes, and drift monitoring |
| [`xgboost_model.json`](xgboost_model.json) | XGBoost model artifact loaded by the API |
| [`reference_data.csv`](reference_data.csv) | Baseline feature data used by the drift endpoint |
| [`payload.json`](payload.json) | Example single-transaction request body |
| [`Dockerfile`](Dockerfile) | Builds the API container image |
| [`requirements.in`](requirements.in) | Direct Python dependencies |
| [`requirements.txt`](requirements.txt) | Generated, pinned dependencies for the Linux x86_64 / Python 3.12 container |
| [`deployment.yaml`](deployment.yaml) | Kubernetes Deployment example |
| [`service.yaml`](service.yaml) | Internal Kubernetes Service example |
| [`pod.yaml`](pod.yaml) | Standalone Kubernetes Pod example |
| [`scaler.yaml`](scaler.yaml) | HPA example that scales the `ml-capstone-deployment` Deployment |

The `.pkl` and `.joblib` model files are also present, but the API loads `xgboost_model.json`. Keep only the formats needed by your workflow when preparing the repository for publication.

## API

Once the service is running, FastAPI's interactive documentation is available at [http://localhost:8000/docs](http://localhost:8000/docs).

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Reports whether the model loaded, using `status` and `model_loaded` fields |
| `POST` | `/predict` | Returns a binary prediction for one transaction |
| `POST` | `/predictbatch` | Returns binary predictions for a list of transactions |
| `POST` | `/monitor/drift` | Compares a batch of transactions with the reference feature distributions |

Each transaction must contain all 30 numeric fields: `Time`, `V1` through `V28`, and `Amount`. The application currently uses a decision threshold of `0.9587`, selected as the validation-set maximum-F1 threshold in the training workflow. A prediction of `1` represents the positive class from the training labels; confirm the dataset's `Class` encoding before using that label in any downstream process.

The prediction endpoints return class labels, not probabilities:

```json
{"prediction": 0}
```

Batch predictions return:

```json
{"predictions": [0, 1]}
```

### Drift monitoring

`POST /monitor/drift` performs a two-sample Kolmogorov-Smirnov test separately for each of the 30 features. The application marks a feature as drifted when its p-value is below `0.05`. The response includes a status, the drifted feature names, and per-feature statistics.

This is a feature-distribution check, not a measure of model accuracy, fraud rate, or concept drift. It requires a usable `reference_data.csv`; if the baseline is unavailable, the endpoint responds with HTTP `503`. The implementation checks each feature separately and does not apply a multiple-comparisons correction.

## Run locally

The following commands use Windows PowerShell. Run them from the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.in
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) to try the endpoints. The API loads the model and reference CSV from the project directory by default.

The checked-in `requirements.txt` was generated for Linux x86_64 and Python 3.12 and is used by the Docker build. The notebook may require additional notebook/training packages beyond the API dependencies; run it in its intended environment and install its dependencies there.

### Example request

The repository includes [`payload.json`](payload.json) as an example request body. In PowerShell, after starting the API:

```powershell
$body = Get-Content .\payload.json -Raw
Invoke-RestMethod `
  -Uri "http://localhost:8000/predict" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

The notebook's test rows and the example values in `payload.json` follow the API's input schema.

## Configuration and monitoring

The application supports these environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `MLFLOW_TRACKING_URI` | SQLite database at `mlflow.db` beside `app.py` | MLflow tracking backend URI |
| `MLFLOW_EXPERIMENT_NAME` | `Fraud_Detection_Monitoring` | MLflow experiment name |
| `REFERENCE_DATA_PATH` | `reference_data.csv` beside `app.py` | Path to the drift baseline CSV; relative paths are resolved from the application directory |

Prediction runs log batch size, predicted fraud count and ratio, and mean fraud probability. Drift runs log per-feature KS statistics and p-values along with aggregate drift indicators. MLflow logging failures are logged by the application and do not prevent an otherwise successful prediction response.

The default SQLite tracking database is local to the running environment. In a container it is not durable unless you configure persistent storage; with multiple replicas, a local SQLite database also does not provide a shared tracking backend. Use an appropriately managed MLflow tracking server or durable shared backend for a deployed service.

### View drift metrics in the MLflow UI

The API creates an MLflow run when `/monitor/drift` is called; starting the API alone does not create a drift run. For the default local SQLite setup, keep the API running in one PowerShell window and run the MLflow UI from the project directory in a second window:

```powershell
python -m mlflow ui --backend-store-uri "sqlite:///mlflow.db" --host 127.0.0.1 --port 5000
```

In another PowerShell window, from the project directory, submit a batch to the drift endpoint. This example wraps the single transaction in `payload.json` as a one-item batch:

```powershell
$transaction = Get-Content .\payload.json -Raw
$batch = "[$transaction]"
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/monitor/drift" `
  -Method Post `
  -ContentType "application/json" `
  -Body $batch
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), select the `Fraud_Detection_Monitoring` experiment, and open the new `feature-drift-check` run. Its metrics include `ks_stat_<feature>` and `p_value_<feature>` for each feature, plus `drift_detected`, `drifted_feature_count`, and `features_checked`. The endpoint response also returns the per-feature results directly.

The API and UI must use the same tracking store. If `MLFLOW_TRACKING_URI` is set to something other than the default SQLite database, point the UI at that same backend; when using a remote MLflow tracking server, open that server's UI instead. Drift results compare incoming transactions with the feature distributions in `reference_data.csv`.

## Run with Docker

Build and run the image from the project directory:

```powershell
docker build -t credit-card-fraud-api:local .
docker run --rm -p 8000:8000 credit-card-fraud-api:local
```

The container listens on port `8000`. Visit [http://localhost:8000/docs](http://localhost:8000/docs) to inspect the API. The Dockerfile copies `app.py`, `xgboost_model.json`, and `reference_data.csv` into the image.

## Kubernetes examples

The Deployment and Service manifests are templates, not a complete public deployment. The Deployment currently references the placeholder image `ml-capstone-docker-image:latest`; build and publish an image accessible to your cluster, then update the manifest. The Service is `ClusterIP`, so it is only reachable inside the cluster unless you add an ingress or another exposure method.

`pod.yaml` is an optional standalone Pod example. For normal use, apply the Deployment instead; both manifests use the `app: ml-capstone` label, so applying both may cause the Deployment's ReplicaSet to manage the standalone Pod as well.

The HPA in `scaler.yaml` targets `ml-capstone-deployment` and can scale it from 1 to 3 replicas when average CPU utilization reaches 50% of the requested CPU. The Deployment requests `250m` CPU per container, so this target corresponds to an average of `125m` CPU per pod. The cluster must have the Kubernetes Metrics Server available for CPU-based autoscaling.

## Training workflow

The notebook downloads the Kaggle dataset with `kagglehub`, separates the `Class` target, creates training, validation, and test splits, trains an XGBoost classifier with balanced class weights, evaluates classification metrics, and examines thresholds on the validation set. It writes `reference_data.csv` from the training features and exports the model in multiple formats.

The API uses the XGBoost JSON export. Review the notebook and dataset terms before redistributing data or generated artifacts. Training results and threshold performance can vary with data, package versions, and training choices; consult the notebook outputs rather than assuming a particular score.

## Known limitations

- **Confirm artifacts stay in sync.** The API loads the XGBoost JSON model, uses the threshold hard-coded in `app.py`, and compares incoming values with `reference_data.csv`. When retraining, regenerate the model and reference data together, verify the validation threshold, and update the API threshold if needed.
- **The decision threshold is currently a source-code constant.** It is not configured through an environment variable or model metadata.
- **Local MLflow storage is not a shared production backend.** Use durable, shared tracking storage for deployments that need persistent monitoring history.
- **Kubernetes manifests need environment-specific configuration.** In particular, the image name is a placeholder and the Service is internal-only. The HPA target matches the Deployment name.
- **This project is not a substitute for transaction controls or human review.** Validate the model, data rights, operational requirements, and applicable regulations before any real-world use.

## Data and responsible use

The notebook uses the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The included `reference_data.csv` is derived from that dataset. Review the dataset's license and usage conditions before redistributing the dataset or derived data. Do not commit credentials, private customer information, or data you do not have permission to share.

## License

No license file is currently included, so this repository does not specify permissions for reuse or redistribution. The dataset and derived reference data may have separate terms that are not overridden by a repository license.
