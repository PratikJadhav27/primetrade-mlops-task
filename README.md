# MLOps Batch Signal Pipeline

A minimal MLOps-style batch job that demonstrates **reproducibility**, **observability**, and **deployment readiness** for a trading-signal style pipeline.

## What it does

1. Loads and validates a YAML config (`seed`, `window`, `version`)
2. Reads a 10 000-row OHLCV CSV and validates it
3. Computes a rolling mean on the `close` column
4. Generates a binary signal: `1` if `close > rolling_mean`, else `0`
5. Writes structured metrics JSON **and** a detailed log file
6. Runs identically locally and inside Docker (exit 0 on success, non-zero on failure)

---

## Project structure

```
primetrade_assignment/
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # 10 000-row OHLCV dataset
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md
```

---

## Local run

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

All four flags are **required**; no paths are hardcoded.

---

## Docker build & run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container:
- Bundles `data.csv` and `config.yaml` at build time
- Runs the pipeline on startup
- Prints the final `metrics.json` to **stdout**
- Writes `metrics.json` and `run.log` inside the container
- Exits with code **0** on success, **non-zero** on failure

> **Tip:** To retrieve output files from the container add a volume mount:
> ```bash
> docker run --rm -v "$(pwd)/output:/app" mlops-task
> ```
> Then inspect `output/metrics.json` and `output/run.log` on the host.

---

## Configuration (`config.yaml`)

| Key       | Type   | Description                              |
|-----------|--------|------------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility    |
| `window`  | int    | Rolling-mean window size (rows)          |
| `version` | string | Pipeline version tag written to metrics  |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Rolling-mean edge-case policy

The first `window - 1` rows (4 rows for `window=5`) produce a `NaN` rolling mean because there is insufficient history. These rows are **excluded** from both signal computation and the `rows_processed` count. This is the `min_periods=window` behaviour in pandas, making the choice explicit and consistent.

---

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 33.94,
  "seed": 42,
  "status": "success"
}
```

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found in 'data.csv'. Available columns: ['open', 'high', 'low', 'volume']",
  "latency_ms": 3.14
}
```

---

## Evaluation notes

| Criterion                 | How it is met |
|---------------------------|---------------|
| Determinism               | `numpy.random.seed(seed)` called before any computation; dataset generated with fixed RNG |
| Correct metrics format    | Exact keys match the spec; error path also writes JSON |
| No hardcoded paths        | All paths come from CLI flags |
| Docker one-command run    | `docker run --rm mlops-task` ← single command |
| Meaningful logs           | ISO-8601 timestamps, step-by-step INFO, DEBUG detail for rolling mean & signal |
| Input validation          | Missing file, bad CSV, empty file, missing `close`, invalid config keys all handled |
