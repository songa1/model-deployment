# Isoko Segmentation — deployable service

A small, self-contained deployment of the Question 1 customer-segmentation model.
It packages **imputation + scaling + K-Means** into one scikit-learn `Pipeline`,
serves it with **FastAPI**, and ships as a **Docker** image.

> Full explanation of the model, every technique, accuracy, and how to defend
> decisions: see [`../MODEL_GUIDE.md`](../MODEL_GUIDE.md).

## Layout

```
deploy/
├── train.py              # fits the Pipeline, writes artifacts/
├── app.py                # FastAPI inference service
├── requirements.txt      # runtime deps (pinned)
├── requirements-dev.txt  # + pytest/httpx
├── test_inference.py     # 9 automated tests
├── Dockerfile            # self-contained image (trains at build)
├── artifacts/            # generated: model.joblib + metadata.json
└── README.md
```

## 1. Train

```bash
python deploy/train.py
```

Outputs `deploy/artifacts/model.joblib` and `deploy/artifacts/metadata.json`.
`metadata.json` is a model card: features, silhouette, ARI, PCA variance, cluster
profiles, and training ranges.

Options:

```bash
python deploy/train.py --data notebooks/isoko_customers.csv --k 4
python deploy/train.py --with-categoricals   # also use Gender + District
```

## 2. Test

```bash
python -m pytest deploy/test_inference.py -v
```

## 3. Run the API

```bash
cd deploy
uvicorn app:app --reload --port 8000
```

- Swagger UI: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>
- Model card: <http://127.0.0.1:8000/model-info>

### Predict one customer

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"Age":29,"MonthlyIncome_RWF":250000,"VisitsPerMonth":6,
       "AvgBasket_RWF":12000,"MoMoPayment_Percent":60,
       "Distance_km":2.5,"Membership_Months":10}'
```

```json
{
  "segment": 3,
  "segment_name": "Young new joiners",
  "distance_to_centroid": 1.2575,
  "confidence": "high",
  "within_expected_range": true,
  "warnings": [],
  "model_version": "1.0.0"
}
```

Missing fields are imputed; out-of-range values are still scored but flagged.

## 4. Docker (build from the project root)

```bash
docker build -f deploy/Dockerfile -t isoko-segmenter:1.0.0 .
docker run --rm -p 8000:8000 isoko-segmenter:1.0.0
curl -s http://127.0.0.1:8000/health
```

The image trains the model during the build, so it is self-contained and
reproducible (same Python + library versions + data).

## Notes

- The service loads `artifacts/` at startup. Override the location with
  `MODEL_DIR=/path/to/artifacts`.
- Every response carries `model_version` so you can trace which model answered.
- For public deployment, add authentication, request logging and drift
  monitoring before exposing it.
