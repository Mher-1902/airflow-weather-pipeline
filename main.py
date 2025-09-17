import os
import time
import asyncio
from datetime import datetime
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")

import logging
import pickle

import numpy as np
import pandas as pd
from prophet import Prophet
from sqlalchemy import create_engine, text
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (BatchNormalization, Bidirectional, Dense,
                                     Dropout, LSTM)
from tensorflow.keras.models import Sequential, load_model

BASE = Path(__file__).resolve().parent
STATIC_DIR = BASE / "static"

# Read warehouse connection string from environment so secrets stay out of source control.
DB_URL = os.getenv("ANALYTICS_DB_URL")
if not DB_URL:
    raise RuntimeError(
        "ANALYTICS_DB_URL is not set. Export a connection string before running the pipeline."
    )
REGRESSORS = [
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "windspeed_10m_max",
    "windgusts_10m_max",
    "winddirection_10m_dominant",
    "shortwave_radiation_sum",
    "weathercode",
]
TARGETS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_avg",
]
TARGET_LABELS = {
    "temperature_2m_max": "max",
    "temperature_2m_min": "min",
    "temperature_avg": "avg",
}
LAG = 5
HORIZON = 5
HISTORY_TTL_SECONDS = 900
PIPELINE_REFRESH_SECONDS = 3600
HYBRID_ROLL_WINDOWS = (3, 7, 14)
MODEL_CACHE_DIR = BASE / "model_cache"
WEB_MODELS_DIR = BASE / "web_models"

engine = create_engine(DB_URL, pool_pre_ping=True)

_history_cache: Dict[str, object] = {"df": None, "loaded_at": 0.0}


def load_history() -> pd.DataFrame:
    sql = """
    select
      time::date as time,
      temperature_2m_max::float as temperature_2m_max,
      temperature_2m_min::float as temperature_2m_min,
      precipitation_sum::float as precipitation_sum,
      rain_sum::float as rain_sum,
      snowfall_sum::float as snowfall_sum,
      windspeed_10m_max::float as windspeed_10m_max,
      windgusts_10m_max::float as windgusts_10m_max,
      winddirection_10m_dominant::float as winddirection_10m_dominant,
      shortwave_radiation_sum::float as shortwave_radiation_sum,
      weathercode::float as weathercode
    from public.yerevan_weather_expanded
    where time is not null
    order by time
    """
    with engine.connect() as conn:
        res = conn.execute(text(sql))
        df = pd.DataFrame(res.fetchall(), columns=res.keys())
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    df["temperature_avg"] = (df["temperature_2m_max"] + df["temperature_2m_min"]) / 2.0
    df = df.sort_values("time").reset_index(drop=True)
    return df.ffill()


def load_history_cached() -> pd.DataFrame:
    now = time.time()
    if _history_cache["df"] is None or now - _history_cache["loaded_at"] > HISTORY_TTL_SECONDS:
        _history_cache["df"] = load_history()
        _history_cache["loaded_at"] = now
    return _history_cache["df"].copy()


def train_prophet(df: pd.DataFrame, target: str) -> Prophet:
    train_df = df[["time", target] + REGRESSORS].rename(columns={"time": "ds", target: "y"})
    model = Prophet(daily_seasonality=True, yearly_seasonality=True)
    for r in REGRESSORS:
        model.add_regressor(r)
    model.fit(train_df)
    return model


def create_lag_features(data: pd.DataFrame, target: str, lag: int) -> pd.DataFrame:
    d = data.copy()
    for i in range(1, lag + 1):
        d[f"lag_{i}"] = d[target].shift(i)
    return d.dropna().reset_index(drop=True)


def load_or_train_lstm(df: pd.DataFrame, target: str) -> Dict[str, object]:
    MODEL_CACHE_DIR.mkdir(exist_ok=True)
    model_path = MODEL_CACHE_DIR / f"lstm_{target}.keras"
    sX_path = MODEL_CACHE_DIR / f"sX_{target}.pkl"
    sY_path = MODEL_CACHE_DIR / f"sY_{target}.pkl"
    expected_features = len(REGRESSORS) + LAG
    if model_path.exists() and sX_path.exists() and sY_path.exists():
        model = load_model(model_path)
        sX = pickle.load(open(sX_path, "rb"))
        sY = pickle.load(open(sY_path, "rb"))
        n_features = getattr(sX, "n_features_in_", expected_features)
        if n_features == expected_features:
            return {"model": model, "sX": sX, "sY": sY}
        logging.warning(
            "[LSTM %s] Cached scaler has %s features (expected %s); retraining",
            target, n_features, expected_features,
        )

    logging.info("[LSTM %s] Training fresh model", target)
    frame = create_lag_features(df[["time", target] + REGRESSORS], target, LAG)
    X = frame[REGRESSORS + [f"lag_{i}" for i in range(1, LAG + 1)]].values
    y = frame[target].values.reshape(-1, 1)
    sX = StandardScaler(); sY = StandardScaler()
    Xs = sX.fit_transform(X).reshape(X.shape[0], X.shape[1], 1)
    ys = sY.fit_transform(y)

    model = Sequential([
        Input(shape=(Xs.shape[1], 1)),
        Bidirectional(LSTM(32, return_sequences=True)),
        BatchNormalization(), Dropout(0.15),
        LSTM(32),
        BatchNormalization(), Dropout(0.15),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.fit(
        Xs,
        ys,
        epochs=22,
        batch_size=32,
        verbose=0,
        validation_split=0.1,
        callbacks=[EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)],
    )

    model.save(model_path)
    pickle.dump(sX, open(sX_path, "wb"))
    pickle.dump(sY, open(sY_path, "wb"))
    return {"model": model, "sX": sX, "sY": sY}


def _add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    d = frame.copy()
    d["dayofyear"] = d["time"].dt.dayofyear.astype(int)
    week = d["time"].dt.isocalendar().week.astype(int)
    d["month"] = d["time"].dt.month.astype(int)
    d["weekofyear"] = week
    d["year"] = d["time"].dt.year.astype(int)
    d["sin_day"] = np.sin(2 * np.pi * d["dayofyear"] / 365.25)
    d["cos_day"] = np.cos(2 * np.pi * d["dayofyear"] / 365.25)
    d["sin_week"] = np.sin(2 * np.pi * week / 52.0)
    d["cos_week"] = np.cos(2 * np.pi * week / 52.0)
    d["trend_index"] = np.arange(len(d), dtype=float)
    return d


def _window_stat(values: List[float], window: int, kind: str) -> float:
    if not values:
        return 0.0
    arr = np.array(values[-window:], dtype=float)
    if kind == "mean":
        return float(arr.mean())
    if kind == "std":
        return float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    if kind == "min":
        return float(arr.min())
    if kind == "max":
        return float(arr.max())
    raise ValueError(f"Unknown stat {kind}")


def _safe_pct_change(newer: float, older: float) -> float:
    if np.abs(older) < 1e-6:
        return 0.0
    return (newer - older) / older


class HybridPipeline:
    def __init__(self):
        self.prophet_models: Dict[str, Prophet] = {}
        self.lstm_bundle: Dict[str, Dict[str, object]] = {}
        self.hybrid_models: Dict[str, HistGradientBoostingRegressor] = {}
        self.feature_names: Dict[str, List[str]] = {}
        self.df: pd.DataFrame | None = None
        self.regressor_climo: pd.DataFrame | None = None
        self.last_refresh: float = 0.0

    def ensure_ready(self):
        now = time.time()
        if self.df is None or now - self.last_refresh > PIPELINE_REFRESH_SECONDS:
            self.refresh()

    def refresh(self):
        df = load_history_cached()
        self.df = df
        self.last_refresh = time.time()
        self.regressor_climo = df.assign(dayofyear=df["time"].dt.dayofyear).groupby("dayofyear")[REGRESSORS].mean()

        logging.info("[Hybrid] Training Prophet models …")
        for target in TARGETS:
            self.prophet_models[target] = train_prophet(df, target)

        logging.info("[Hybrid] Loading LSTM bundles …")
        for target in TARGETS:
            self.lstm_bundle[target] = load_or_train_lstm(df, target)

        logging.info("[Hybrid] Fitting gradient boosting models …")
        for target in TARGETS:
            frame, features = self._build_training_frame(df, target)
            model = HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=0.05,
                max_iter=350,
                max_depth=6,
                min_samples_leaf=20,
                l2_regularization=0.05,
                random_state=42,
            )
            model.fit(frame[features], frame[target])
            self.hybrid_models[target] = model
            self.feature_names[target] = features
        logging.info("[Hybrid] Pipeline ready with %d rows", len(df))

    def _build_training_frame(self, df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, List[str]]:
        base = df[["time", target] + REGRESSORS].copy()
        base = _add_time_features(base)

        shifted = base[target].shift(1)
        for w in HYBRID_ROLL_WINDOWS:
            base[f"roll_mean_{w}"] = shifted.rolling(window=w).mean()
            base[f"roll_std_{w}"] = shifted.rolling(window=w).std()
            base[f"roll_min_{w}"] = shifted.rolling(window=w).min()
            base[f"roll_max_{w}"] = shifted.rolling(window=w).max()

        base["diff_1"] = base[target].diff()
        base["diff_7"] = base[target].diff(7)
        base["pct_change_1"] = base[target].pct_change()
        base["pct_change_7"] = base[target].pct_change(7)

        hist_df = df[["time"] + REGRESSORS].rename(columns={"time": "ds"})
        prophet_pred = self.prophet_models[target].predict(hist_df)
        prophet_pred = prophet_pred[["ds", "yhat"]].rename(columns={"ds": "time", "yhat": "prophet_yhat"})
        base = base.merge(prophet_pred, on="time", how="left")

        frame = create_lag_features(base, target, LAG)

        seq_features = REGRESSORS + [f"lag_{i}" for i in range(1, LAG + 1)]
        X_seq = frame[seq_features].values
        bundle = self.lstm_bundle[target]
        X_scaled = bundle["sX"].transform(X_seq).reshape(X_seq.shape[0], X_seq.shape[1], 1)
        lstm_pred = bundle["model"].predict(X_scaled, verbose=0)
        frame["lstm_pred"] = bundle["sY"].inverse_transform(lstm_pred)[:, 0]

        frame = frame.dropna().reset_index(drop=True)

        features = (
            REGRESSORS
            + [f"lag_{i}" for i in range(1, LAG + 1)]
            + [f"roll_mean_{w}" for w in HYBRID_ROLL_WINDOWS]
            + [f"roll_std_{w}" for w in HYBRID_ROLL_WINDOWS]
            + [f"roll_min_{w}" for w in HYBRID_ROLL_WINDOWS]
            + [f"roll_max_{w}" for w in HYBRID_ROLL_WINDOWS]
            + ["diff_1", "diff_7", "pct_change_1", "pct_change_7",
               "month", "weekofyear", "sin_day", "cos_day",
               "sin_week", "cos_week",
               "prophet_yhat", "lstm_pred"]
        )
        return frame, list(features)

    def _future_regressors(self, df: pd.DataFrame, start_date: pd.Timestamp, steps: int) -> pd.DataFrame:
        rows = []
        fallback = df[df["time"] < start_date].tail(7).mean(numeric_only=True)
        for i in range(steps):
            date = start_date + pd.Timedelta(days=i)
            match = df[df["time"] == date]
            dayofyear = date.timetuple().tm_yday
            climo_row = {}
            if self.regressor_climo is not None and dayofyear in self.regressor_climo.index:
                climo_row = self.regressor_climo.loc[dayofyear].to_dict()
            row = {r: float(climo_row.get(r, fallback.get(r, 0.0))) for r in REGRESSORS}
            if not match.empty:
                for r in REGRESSORS:
                    row[r] = float(match.iloc[0][r])
            rows.append({"ds": date, **row})
        return pd.DataFrame(rows)

    def _predict_lstm_series(
        self,
        df: pd.DataFrame,
        target: str,
        start_date: pd.Timestamp,
        steps: int,
        regs_future: pd.DataFrame,
    ) -> np.ndarray:
        history = df[df["time"] < start_date]
        if len(history) < LAG:
            raise ValueError("Not enough history to seed LSTM lags")
        lags = history[target].tail(LAG).astype(float).tolist()
        last_actual_date = history["time"].iloc[-1]
        gap_days = (start_date - last_actual_date).days - 1
        if gap_days > 0:
            gap_start = last_actual_date + pd.Timedelta(days=1)
            regs_gap = self._future_regressors(df, gap_start, gap_days) if gap_days > 0 else pd.DataFrame()
            if not regs_gap.empty:
                prophet_gap = self.prophet_models[target].predict(regs_gap)["yhat"].values
                for val in prophet_gap:
                    lags = lags[1:] + [float(val)]
        bundle = self.lstm_bundle[target]
        preds = []
        for i in range(steps):
            reg_row = regs_future.iloc[i]
            x_vec = [float(reg_row[r]) for r in REGRESSORS] + lags
            Xp = np.array(x_vec).reshape(1, -1)
            Xp_s = bundle["sX"].transform(Xp).reshape(1, len(x_vec), 1)
            yp = bundle["model"].predict(Xp_s, verbose=0)
            yp = bundle["sY"].inverse_transform(yp)[0, 0]
            preds.append(float(yp))
            lags = lags[1:] + [float(yp)]
        return np.array(preds)

    def _forecast_target(self, target: str, start_date: pd.Timestamp, steps: int):
        df = self.df[["time", target] + REGRESSORS].copy()
        regs_future = self._future_regressors(df, start_date, steps)
        prophet_future = self.prophet_models[target].predict(regs_future)
        prophet_future = prophet_future[["ds", "yhat"]].reset_index(drop=True)
        lstm_future = self._predict_lstm_series(df, target, start_date, steps, regs_future)

        history = df[df["time"] < start_date]
        if len(history) < LAG:
            raise ValueError("Not enough history to build features")
        target_history = history[target].astype(float).tolist()
        last_actual_date = history["time"].iloc[-1]
        gap_days = (start_date - last_actual_date).days - 1
        if gap_days > 0:
            gap_start = last_actual_date + pd.Timedelta(days=1)
            regs_gap = self._future_regressors(df, gap_start, gap_days) if gap_days > 0 else pd.DataFrame()
            if not regs_gap.empty:
                prophet_gap = self.prophet_models[target].predict(regs_gap)["yhat"].values
                target_history.extend(prophet_gap.tolist())

        hybrid_preds = []
        prophet_preds = []
        lstm_preds = []
        blend_preds = []
        dates = []

        features = self.feature_names[target]
        model = self.hybrid_models[target]

        for idx in range(steps):
            current_date = start_date + pd.Timedelta(days=idx)
            reg_row = regs_future.iloc[idx]
            feature_vals: Dict[str, float] = {}
            for r in REGRESSORS:
                feature_vals[r] = float(reg_row[r])
            for i in range(1, LAG + 1):
                feature_vals[f"lag_{i}"] = float(target_history[-i])
            for w in HYBRID_ROLL_WINDOWS:
                feature_vals[f"roll_mean_{w}"] = _window_stat(target_history, w, "mean")
                feature_vals[f"roll_std_{w}"] = _window_stat(target_history, w, "std")
                feature_vals[f"roll_min_{w}"] = _window_stat(target_history, w, "min")
                feature_vals[f"roll_max_{w}"] = _window_stat(target_history, w, "max")

            if len(target_history) >= 2:
                feature_vals["diff_1"] = float(target_history[-1] - target_history[-2])
                feature_vals["pct_change_1"] = float(_safe_pct_change(target_history[-1], target_history[-2]))
            else:
                feature_vals["diff_1"] = 0.0
                feature_vals["pct_change_1"] = 0.0
            if len(target_history) >= 8:
                feature_vals["diff_7"] = float(target_history[-1] - target_history[-8])
                feature_vals["pct_change_7"] = float(_safe_pct_change(target_history[-1], target_history[-8]))
            else:
                feature_vals["diff_7"] = 0.0
                feature_vals["pct_change_7"] = 0.0

            feature_vals["month"] = float(current_date.month)
            feature_vals["weekofyear"] = float(current_date.isocalendar().week)
            dayofyear = current_date.timetuple().tm_yday
            feature_vals["sin_day"] = float(np.sin(2 * np.pi * dayofyear / 365.25))
            feature_vals["cos_day"] = float(np.cos(2 * np.pi * dayofyear / 365.25))
            week = current_date.isocalendar().week
            feature_vals["sin_week"] = float(np.sin(2 * np.pi * week / 52.0))
            feature_vals["cos_week"] = float(np.cos(2 * np.pi * week / 52.0))

            prophet_val = float(prophet_future.loc[idx, "yhat"])
            lstm_val = float(lstm_future[idx])
            feature_vals["prophet_yhat"] = prophet_val
            feature_vals["lstm_pred"] = lstm_val

            vector_df = pd.DataFrame([{col: feature_vals.get(col, 0.0) for col in features}])
            hybrid_val = float(model.predict(vector_df)[0])

            hybrid_preds.append(hybrid_val)
            prophet_preds.append(prophet_val)
            lstm_preds.append(lstm_val)
            blend_preds.append(0.5 * (prophet_val + lstm_val))
            target_history.append(hybrid_val)
            dates.append(current_date)

        return {
            "dates": dates,
            "hybrid": hybrid_preds,
            "prophet": prophet_preds,
            "lstm": lstm_preds,
            "blend": blend_preds,
        }

    def forecast(self, start_date: pd.Timestamp, steps: int):
        self.ensure_ready()
        per_target = {target: self._forecast_target(target, start_date, steps) for target in TARGETS}
        dates = per_target[TARGETS[0]]["dates"]
        rows = []
        for idx, date in enumerate(dates):
            row = {
                "date": date.strftime("%Y-%m-%d"),
                "hybrid": {},
                "prophet": {},
                "lstm": {},
                "blend": {},
            }
            for target in TARGETS:
                key = TARGET_LABELS[target]
                row["hybrid"][key] = round(per_target[target]["hybrid"][idx], 2)
                row["prophet"][key] = round(per_target[target]["prophet"][idx], 2)
                row["lstm"][key] = round(per_target[target]["lstm"][idx], 2)
                row["blend"][key] = round(per_target[target]["blend"][idx], 2)
            rows.append(row)
        return rows


pipeline = HybridPipeline()

def ensure_pipeline_ready():
    """Convenience wrapper for external callers (e.g. Airflow, FastAPI)."""
    pipeline.ensure_ready()


def forecast_hybrid(start_date: pd.Timestamp, horizon: int = HORIZON):
    """Return HybridBoost forecasts for the requested horizon."""
    return pipeline.forecast(start_date, horizon)
