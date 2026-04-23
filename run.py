"""
run.py — MLOps-style batch signal pipeline.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps batch job: rolling-mean signal pipeline"
    )
    parser.add_argument("--input",    required=True, help="Path to input CSV (OHLCV)")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path for log file", dest="log_file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup — must be called AFTER args are parsed so we know log_file path
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler — detailed DEBUG output
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler — INFO and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Config loading + validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as fh:
        try:
            cfg = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ValueError(f"Failed to parse YAML config: {exc}") from exc

    if not isinstance(cfg, dict):
        raise ValueError("Config file must be a YAML mapping (key: value pairs).")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Config is missing required keys: {sorted(missing)}")

    # Type validation
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"Config 'seed' must be an integer, got: {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError("Config 'version' must be a non-empty string.")

    logger.info(
        "Config loaded and validated — seed=%d, window=%d, version=%s",
        cfg["seed"], cfg["window"], cfg["version"]
    )
    return cfg


# ---------------------------------------------------------------------------
# Dataset loading + validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file '{input_path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Input file '{input_path}' is empty.")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found in '{input_path}'. "
            f"Available columns: {list(df.columns)}"
        )

    # Coerce close to numeric; rows that can't be converted become NaN
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    n_invalid = df["close"].isna().sum()
    if n_invalid > 0:
        logger.warning(
            "%d rows have non-numeric 'close' values and will be dropped.", n_invalid
        )
        df = df.dropna(subset=["close"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid numeric 'close' values remain after cleaning.")

    logger.info("Dataset loaded — %d rows, columns: %s", len(df), list(df.columns))
    return df


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    """
    Compute rolling mean of 'close' with the given window.

    Strategy for the first (window-1) rows:
        min_periods=window means those rows get NaN rolling_mean.
        They are EXCLUDED from signal computation (signal stays NaN there)
        and are NOT counted in rows_processed or signal_rate.
    """
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()
    logger.debug(
        "Rolling mean computed (window=%d). NaN rows at head: %d",
        window, df["rolling_mean"].isna().sum()
    )
    return df


def compute_signal(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    signal = 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN are excluded (signal = NaN).
    """
    df = df.copy()
    valid = df["rolling_mean"].notna()
    df.loc[valid, "signal"] = (df.loc[valid, "close"] > df.loc[valid, "rolling_mean"]).astype(int)
    logger.debug(
        "Signal generated. Valid rows: %d, signal=1: %d, signal=0: %d",
        valid.sum(),
        int(df.loc[valid, "signal"].sum()),
        int((df.loc[valid, "signal"] == 0).sum()),
    )
    return df


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def build_success_metrics(df: pd.DataFrame, version: str, seed: int, latency_ms: float) -> dict:
    valid = df["signal"].notna()
    rows_processed = int(valid.sum())
    signal_rate = round(float(df.loc[valid, "signal"].mean()), 4)

    return {
        "version": version,
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": signal_rate,
        "latency_ms": round(latency_ms, 2),
        "seed": seed,
        "status": "success",
    }


def build_error_metrics(version: str, error_message: str) -> dict:
    return {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }


def write_metrics(metrics: dict, output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace, logger: logging.Logger) -> int:
    """
    Returns exit code: 0 on success, 1 on failure.
    """
    start_ts = time.perf_counter()
    logger.info("=== Job started ===")
    logger.info(
        "Args — input=%s, config=%s, output=%s, log_file=%s",
        args.input, args.config, args.output, args.log_file,
    )

    # Default version for error metrics before config is loaded
    version = "unknown"

    try:
        # 1) Config
        logger.info("Step 1/4: Loading config from '%s'", args.config)
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        seed: int    = cfg["seed"]
        window: int  = cfg["window"]

        # Seed for reproducibility
        np.random.seed(seed)
        logger.debug("NumPy random seed set to %d", seed)

        # 2) Dataset
        logger.info("Step 2/4: Loading dataset from '%s'", args.input)
        df = load_dataset(args.input, logger)

        # 3) Rolling mean
        logger.info("Step 3/4: Computing rolling mean (window=%d)", window)
        df = compute_rolling_mean(df, window, logger)

        # 4) Signal
        logger.info("Step 4/4: Generating binary signal")
        df = compute_signal(df, logger)

        # Timing
        latency_ms = (time.perf_counter() - start_ts) * 1000

        # Metrics
        metrics = build_success_metrics(df, version, seed, latency_ms)
        write_metrics(metrics, args.output)

        logger.info(
            "Metrics — rows_processed=%d, signal_rate=%.4f, latency_ms=%.2f",
            metrics["rows_processed"], metrics["value"], metrics["latency_ms"],
        )
        logger.info("Metrics written to '%s'", args.output)
        logger.info("=== Job completed successfully ===")

        # Print final JSON to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:  # noqa: BLE001
        error_msg = str(exc)
        logger.exception("Pipeline failed: %s", error_msg)

        latency_ms = (time.perf_counter() - start_ts) * 1000
        metrics = build_error_metrics(version, error_msg)
        metrics["latency_ms"] = round(latency_ms, 2)

        try:
            write_metrics(metrics, args.output)
            logger.info("Error metrics written to '%s'", args.output)
        except Exception as write_exc:  # noqa: BLE001
            logger.error("Could not write error metrics: %s", write_exc)

        logger.info("=== Job ended with errors ===")
        print(json.dumps(metrics, indent=2))
        return 1


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _args = parse_args()
    _logger = setup_logging(_args.log_file)
    sys.exit(run_pipeline(_args, _logger))
