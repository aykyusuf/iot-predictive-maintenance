"""MetroPT-3 anomali tespiti ve arıza öncesi erken uyarı modelleri.

İçerik:
1. IsolationForest (yalnızca normal veriyle eğitilir)
2. PyTorch Dense Autoencoder (yalnızca normal veriyle, MPS/CPU)
3. XGBoost denetimli sınıflandırıcı (Leave-One-Failure-Out zaman bloklu doğrulama)
4. Ardışık k pencere alarm mantığı, olay ve pencere bazlı metrikler
5. Model serileştirme (P2 canlı çıkarım uyumlu) ve grafik üretimi

Not: macOS ARM64'te PyTorch ve XGBoost'un farklı `libomp.dylib` kütüphaneleri
aynı süreçte çakıştığından `torch` ve `xgboost` yalnızca ilgili aşamalarda
tembel yüklenir; `run_metropt_pipeline` aşamaları yalıtılmış alt süreçlerde yürütür.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from .config import (
    FIGURES_DIR,
    METROPT_ALARM_CONSECUTIVE_K,
    METROPT_PRE_FAILURE_HOURS,
    METROPT_STRIDE_SECONDS,
    METROPT_WINDOW_SECONDS,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    RESULTS_DIR,
    get_torch_device,
    set_global_seed,
)
from .features import FEATURE_COLUMNS
from .metropt_data import (
    FailureEvent,
    LABEL_DURING_FAILURE,
    LABEL_NORMAL,
    LABEL_PRE_FAILURE,
    build_lofo_time_blocks,
    label_metropt_windows,
    load_failures,
    load_or_build_metropt_windows,
)


def build_dense_autoencoder(input_dim: int, hidden_dims: tuple[int, int, int] = (32, 16, 8)) -> Any:
    """MetroPT-3 pencere öznitelikleri için kompakt PyTorch dense otokodlayıcı üretir."""
    import torch
    from torch import nn

    class DenseAutoencoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            h1, h2, h3 = hidden_dims
            self.input_dim = input_dim
            self.hidden_dims = hidden_dims

            self.encoder = nn.Sequential(
                nn.Linear(input_dim, h1),
                nn.LayerNorm(h1),
                nn.SiLU(),
                nn.Linear(h1, h2),
                nn.LayerNorm(h2),
                nn.SiLU(),
                nn.Linear(h2, h3),
                nn.SiLU(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(h3, h2),
                nn.LayerNorm(h2),
                nn.SiLU(),
                nn.Linear(h2, h1),
                nn.LayerNorm(h1),
                nn.SiLU(),
                nn.Linear(h1, input_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.decoder(self.encoder(x))

    return DenseAutoencoder()


def apply_consecutive_alarm(
    scores: np.ndarray,
    timestamps: pd.Series | pd.DatetimeIndex,
    threshold: float,
    k: int = METROPT_ALARM_CONSECUTIVE_K,
    max_gap_seconds: int = METROPT_STRIDE_SECONDS * 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Ardışık k pencere eşik üstündeyse alarm üretir.

    Kayıt boşluklarında (iki pencere arası `max_gap_seconds` değerini aşarsa)
    ardışıklık sayacı sıfırlanır; böylece kopuk dönemler yanlışlıkla ardışık sayılmaz.
    """
    n = len(scores)
    alarm_active = np.zeros(n, dtype=bool)
    alarm_trigger = np.zeros(n, dtype=bool)
    if n == 0:
        return alarm_active, alarm_trigger

    ts_sec = pd.to_datetime(timestamps).astype("datetime64[s]").astype(np.int64).to_numpy()
    above = np.asarray(scores, dtype=np.float64) >= float(threshold)

    streak = 0
    in_alarm = False
    for i in range(n):
        if i > 0 and (ts_sec[i] - ts_sec[i - 1]) > max_gap_seconds:
            streak = 0
            in_alarm = False

        if above[i]:
            streak += 1
        else:
            streak = 0
            in_alarm = False

        if streak >= k:
            alarm_active[i] = True
            if not in_alarm:
                alarm_trigger[i] = True
                in_alarm = True

    return alarm_active, alarm_trigger


def evaluate_metropt_predictions(
    df_eval: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    failures: list[FailureEvent],
    pre_failure_hours: float = METROPT_PRE_FAILURE_HOURS,
    k: int = METROPT_ALARM_CONSECUTIVE_K,
    stride_seconds: int = METROPT_STRIDE_SECONDS,
) -> dict[str, Any]:
    """Olay bazlı (arıza yakalama, lead time, günlük yanlış alarm) ve pencere bazlı metrikleri hesaplar.

    Not: Satır bazlı doğruluk (accuracy) dengesiz veri setlerinde yanıltıcı olduğu için
    kasıtlı olarak raporlanmaz.
    """
    ts = pd.to_datetime(df_eval["timestamp"]).reset_index(drop=True)
    labels = df_eval["label"].to_numpy(dtype=np.int8)
    scores_arr = np.asarray(scores, dtype=np.float64)

    alarm_active, alarm_trigger = apply_consecutive_alarm(
        scores_arr, ts, threshold=threshold, k=k, max_gap_seconds=stride_seconds * 2
    )
    raw_pred = scores_arr >= float(threshold)

    # 1) Pencere bazlı metrikler: Arıza öncesi (1) vs Normal (0) — arıza süresince (2) hariç
    mask_pre = labels != LABEL_DURING_FAILURE
    y_true_pre = (labels[mask_pre] == LABEL_PRE_FAILURE).astype(np.int32)
    y_score_pre = scores_arr[mask_pre]
    y_pred_pre_alarm = alarm_active[mask_pre].astype(np.int32)
    y_pred_pre_raw = raw_pred[mask_pre].astype(np.int32)

    pre_pr_auc = float(average_precision_score(y_true_pre, y_score_pre)) if y_true_pre.sum() > 0 else 0.0
    window_metrics_pre = {
        "precision": float(precision_score(y_true_pre, y_pred_pre_alarm, zero_division=0)),
        "recall": float(recall_score(y_true_pre, y_pred_pre_alarm, zero_division=0)),
        "f1": float(f1_score(y_true_pre, y_pred_pre_alarm, zero_division=0)),
        "pr_auc": pre_pr_auc,
        "raw_threshold_precision": float(precision_score(y_true_pre, y_pred_pre_raw, zero_division=0)),
        "raw_threshold_recall": float(recall_score(y_true_pre, y_pred_pre_raw, zero_division=0)),
        "raw_threshold_f1": float(f1_score(y_true_pre, y_pred_pre_raw, zero_division=0)),
        "support_positive_windows": int(y_true_pre.sum()),
        "support_normal_windows": int((y_true_pre == 0).sum()),
    }

    # 2) Ek şeffaflık: Tüm arıza bağlantılı pencereler (pre + during) vs normal
    y_true_all = (labels != LABEL_NORMAL).astype(np.int32)
    all_pr_auc = float(average_precision_score(y_true_all, scores_arr)) if y_true_all.sum() > 0 else 0.0
    window_metrics_all_fault = {
        "precision": float(precision_score(y_true_all, alarm_active.astype(np.int32), zero_division=0)),
        "recall": float(recall_score(y_true_all, alarm_active.astype(np.int32), zero_division=0)),
        "f1": float(f1_score(y_true_all, alarm_active.astype(np.int32), zero_division=0)),
        "pr_auc": all_pr_auc,
    }

    # 3) Yanlış alarm istatistikleri (yalnızca normal pencerelerde)
    normal_mask = labels == LABEL_NORMAL
    n_normal_windows = int(normal_mask.sum())
    observed_normal_days = float(n_normal_windows * stride_seconds / 86400.0)
    false_alarm_events = int((alarm_trigger & normal_mask).sum())
    false_alarm_windows = int((alarm_active & normal_mask).sum())
    false_alarms_per_day = (
        float(false_alarm_events / observed_normal_days) if observed_normal_days > 0 else 0.0
    )
    false_alarm_windows_per_day = (
        float(false_alarm_windows / observed_normal_days) if observed_normal_days > 0 else 0.0
    )

    # 4) Her arıza olayı için yakalama durumu ve lead time (dakika)
    t_min = ts.iloc[0]
    t_max = ts.iloc[-1]
    pre_delta = pd.Timedelta(hours=pre_failure_hours)

    per_failure: list[dict[str, Any]] = []
    detected_pre_count = 0
    detected_any_count = 0

    for ev in failures:
        if ev.end < t_min or (ev.start - pre_delta) > t_max:
            continue

        # Arıza öncesi pencere: [start - pre_failure_hours, start)
        pre_mask_ev = (ts >= ev.start - pre_delta) & (ts < ev.start) & alarm_active
        pre_alarm_times = ts[pre_mask_ev]
        if len(pre_alarm_times) > 0:
            first_pre = pre_alarm_times.iloc[0]
            lead_min = float((ev.start - first_pre).total_seconds() / 60.0)
            detected_pre = True
            detected_pre_count += 1
        else:
            first_pre = None
            lead_min = None
            detected_pre = False

        # Geniş olay penceresi (arıza öncesi + arıza süresi): [start - pre_failure_hours, end]
        event_mask_ev = (ts >= ev.start - pre_delta) & (ts <= ev.end) & alarm_active
        event_alarm_times = ts[event_mask_ev]
        if len(event_alarm_times) > 0:
            first_event = event_alarm_times.iloc[0]
            offset_vs_start_min = float((ev.start - first_event).total_seconds() / 60.0)
            lead_before_end_min = float((ev.end - first_event).total_seconds() / 60.0)
            detected_event = True
            detected_any_count += 1
        else:
            first_event = None
            offset_vs_start_min = None
            lead_before_end_min = None
            detected_event = False

        per_failure.append(
            {
                "failure_id": ev.failure_id,
                "failure_start": ev.start.isoformat(),
                "failure_end": ev.end.isoformat(),
                "detected_pre_failure": detected_pre,
                "lead_time_minutes": round(lead_min, 2) if lead_min is not None else None,
                "first_pre_failure_alarm": first_pre.isoformat() if first_pre is not None else None,
                "detected_during_or_pre_failure": detected_event,
                "first_event_alarm": first_event.isoformat() if first_event is not None else None,
                "offset_before_start_minutes": (
                    round(offset_vs_start_min, 2) if offset_vs_start_min is not None else None
                ),
                "lead_time_before_end_minutes": (
                    round(lead_before_end_min, 2) if lead_before_end_min is not None else None
                ),
            }
        )

    return {
        "threshold": float(threshold),
        "alarm_consecutive_k": int(k),
        "pre_failure_hours": float(pre_failure_hours),
        "eval_start": t_min.isoformat(),
        "eval_end": t_max.isoformat(),
        "eval_window_count": int(len(df_eval)),
        "observed_normal_days": round(observed_normal_days, 2),
        "failures_detected_pre_failure": int(detected_pre_count),
        "failures_detected_total_event": int(detected_any_count),
        "failures_total": int(len(per_failure)),
        "per_failure": per_failure,
        "false_alarms": {
            "total_false_alarm_events": false_alarm_events,
            "false_alarms_per_day": round(false_alarms_per_day, 3),
            "total_false_alarm_windows": false_alarm_windows,
            "false_alarm_windows_per_day": round(false_alarm_windows_per_day, 3),
        },
        "window_metrics_pre_failure": {
            key: round(val, 4) if isinstance(val, float) else val
            for key, val in window_metrics_pre.items()
        },
        "window_metrics_all_fault": {
            key: round(val, 4) if isinstance(val, float) else val
            for key, val in window_metrics_all_fault.items()
        },
    }


def _plot_anomaly_timeseries(
    df_eval: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    failures: list[FailureEvent],
    title: str,
    ylabel: str,
    save_path: Path,
    pre_failure_hours: float = METROPT_PRE_FAILURE_HOURS,
    k: int = METROPT_ALARM_CONSECUTIVE_K,
) -> None:
    """Genel zaman serisi + 4 arıza etrafında yakınlaştırılmış alt grafikler çizer."""
    ts = pd.to_datetime(df_eval["timestamp"]).reset_index(drop=True)
    scores_arr = np.asarray(scores, dtype=np.float64)
    alarm_active, _ = apply_consecutive_alarm(scores_arr, ts, threshold=threshold, k=k)

    # Üstte genel görünüm, altta 4 arıza için 1x4 yakınlaştırma
    fig = plt.figure(figsize=(15, 8), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.2, 1.0], hspace=0.38, wspace=0.25)

    # Görselleştirme okunaklılığı için üst panelde aşırı uçlar varsa y-eksenini makul persentile göre ölçekle
    ax_top = fig.add_subplot(gs[0, :])
    step = max(1, len(ts) // 12_000)
    ax_top.plot(ts.iloc[::step], scores_arr[::step], color="#1f4e79", lw=0.7, alpha=0.85, label="Anomali Skoru")
    ax_top.axhline(threshold, color="#d62728", ls="--", lw=1.2, label=f"Eşik ({threshold:.4f})")

    y_hi = float(max(np.percentile(scores_arr, 99.8), threshold * 1.5))
    y_lo = float(min(np.min(scores_arr), 0.0))
    if y_hi > y_lo:
        ax_top.set_ylim(y_lo - 0.03 * (y_hi - y_lo), y_hi * 1.08)

    pre_delta = pd.Timedelta(hours=pre_failure_hours)
    for i, ev in enumerate(failures):
        ax_top.axvspan(
            ev.start - pre_delta,
            ev.start,
            color="#ff9800",
            alpha=0.28,
            label="Arıza Öncesi (2 saat)" if i == 0 else None,
        )
        ax_top.axvspan(
            ev.start,
            ev.end,
            color="#d62728",
            alpha=0.22,
            label="Arıza Aralığı" if i == 0 else None,
        )
        ax_top.text(
            ev.start,
            ax_top.get_ylim()[1] * 0.95,
            f"F{ev.failure_id}",
            fontsize=8,
            fontweight="bold",
            color="#8b0000",
            va="top",
        )

    ax_top.set_title(title, fontsize=12, fontweight="bold")
    ax_top.set_ylabel(ylabel)
    ax_top.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax_top.grid(True, alpha=0.25)
    ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

    # Alt paneller: her arıza için [start - 6 saat, min(end + 2 saat, start + 10 saat)]
    for col_idx, ev in enumerate(failures):
        ax = fig.add_subplot(gs[1, col_idx])
        z_start = ev.start - pd.Timedelta(hours=6)
        z_end = min(ev.end + pd.Timedelta(hours=2), ev.start + pd.Timedelta(hours=10))
        mask = (ts >= z_start) & (ts <= z_end)
        if mask.any():
            sub_ts = ts[mask]
            sub_sc = scores_arr[mask]
            sub_al = alarm_active[mask]
            ax.plot(sub_ts, sub_sc, color="#1f4e79", lw=1.0)
            if sub_al.any():
                ax.scatter(
                    sub_ts[sub_al],
                    sub_sc[sub_al],
                    color="#d62728",
                    s=8,
                    zorder=4,
                    label="Alarm (k>=3)",
                )
            ax.axhline(threshold, color="#d62728", ls="--", lw=1.0)
            ax.axvspan(ev.start - pre_delta, ev.start, color="#ff9800", alpha=0.25)
            ax.axvspan(ev.start, min(ev.end, z_end), color="#d62728", alpha=0.20)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax.tick_params(axis="x", labelsize=7, rotation=30)
            ax.tick_params(axis="y", labelsize=8)
        ax.set_title(f"Arıza #{ev.failure_id} ({ev.start.strftime('%d %b %H:%M')})", fontsize=9)
        ax.grid(True, alpha=0.25)
        if col_idx == 0:
            ax.set_ylabel(ylabel, fontsize=9)

    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _plot_xgb_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    save_path: Path,
    top_k: int = 20,
) -> None:
    """XGBoost en önemli öznitelikler yatay çubuk grafiği."""
    order = np.argsort(importances)[::-1][:top_k]
    top_names = [feature_names[i] for i in order][::-1]
    top_vals = importances[order][::-1]

    fig, ax = plt.subplots(figsize=(9, 6.5), dpi=150)
    ax.barh(top_names, top_vals, color="#2b6cb0", alpha=0.9)
    ax.set_xlabel("XGBoost Öznitelik Önemi (Gain)")
    ax.set_title(f"MetroPT-3 — XGBoost En Önemli {top_k} Öznitelik", fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _train_isolation_forest(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    failures: list[FailureEvent],
    save_dir: Path,
    fig_dir: Path,
) -> dict[str, Any]:
    """Yalnızca ilk arıza öncesi normal veriyle IsolationForest eğitir ve test eder."""
    feat_cols = list(FEATURE_COLUMNS)
    X_train = df_train[feat_cols].to_numpy(dtype=np.float32)
    X_test = df_test[feat_cols].to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    iso = IsolationForest(
        n_estimators=200,
        max_samples=2048,
        contamination="auto",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    iso.fit(X_train_s)

    # Yüksek skor = daha anomal olacak şekilde karar fonksiyonunun tersini al
    train_scores = -iso.decision_function(X_train_s)
    test_scores = -iso.decision_function(X_test_s)
    threshold = float(np.percentile(train_scores, 99.0))

    metrics = evaluate_metropt_predictions(
        df_test, test_scores, threshold=threshold, failures=failures
    )
    metrics["train_window_count"] = int(len(df_train))
    metrics["train_end"] = pd.to_datetime(df_train["timestamp"].iloc[-1]).isoformat()
    metrics["threshold_method"] = "train_normal_p99"

    # Model ve meta veriyi P2 servisi için kaydet
    joblib.dump({"model": iso, "scaler": scaler}, save_dir / "isolation_forest.joblib")
    meta = {
        "model_type": "isolation_forest",
        "model_file": "isolation_forest.joblib",
        "score_formula": "-model.decision_function(scaler.transform(X))",
        "threshold": threshold,
        "threshold_percentile": 99.0,
        "alarm_consecutive_k": METROPT_ALARM_CONSECUTIVE_K,
        "window_seconds": METROPT_WINDOW_SECONDS,
        "stride_seconds": METROPT_STRIDE_SECONDS,
        "pre_failure_hours": METROPT_PRE_FAILURE_HOURS,
        "features": feat_cols,
    }
    (save_dir / "isolation_forest_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _plot_anomaly_timeseries(
        df_test,
        test_scores,
        threshold=threshold,
        failures=failures,
        title="MetroPT-3 — IsolationForest Anomali Skoru (Test Dönemi)",
        ylabel="Anomali Skoru (-decision_function)",
        save_path=fig_dir / "metropt_anomaly_isolation_forest.png",
    )
    return metrics


def _train_autoencoder(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    failures: list[FailureEvent],
    save_dir: Path,
    fig_dir: Path,
    epochs: int = 35,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> dict[str, Any]:
    """Yalnızca normal veriyle PyTorch Dense Autoencoder eğitir (MPS varsa kullanır)."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    set_global_seed(RANDOM_SEED, with_torch=True)
    device = get_torch_device()
    feat_cols = list(FEATURE_COLUMNS)

    X_train_all = df_train[feat_cols].to_numpy(dtype=np.float32)
    X_test = df_test[feat_cols].to_numpy(dtype=np.float32)

    # Kronolojik erken durdurma için eğitim sonundaki %10'luk normal kesiti doğrulama yap
    split_idx = int(len(X_train_all) * 0.9)
    scaler = StandardScaler()
    X_tr_fit = scaler.fit_transform(X_train_all[:split_idx]).astype(np.float32)
    X_tr_val = scaler.transform(X_train_all[split_idx:]).astype(np.float32)
    X_tr_full = scaler.transform(X_train_all).astype(np.float32)
    X_te_s = scaler.transform(X_test).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_fit)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = build_dense_autoencoder(input_dim=len(feat_cols), hidden_dims=(32, 16, 8)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience = 6
    bad_epochs = 0

    X_val_t = torch.from_numpy(X_tr_val).to(device)

    for _epoch in range(epochs):
        model.train()
        for (bx,) in train_loader:
            bx = bx.to(device)
            optimizer.zero_grad(set_to_none=True)
            recon = model(bx)
            loss = criterion(recon, bx)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_recon = model(X_val_t)
            val_loss = float(criterion(val_recon, X_val_t).item())

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    def _score_array(arr: np.ndarray) -> np.ndarray:
        out_scores: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(arr), 4096):
                chunk = torch.from_numpy(arr[i : i + 4096]).to(device)
                rec = model(chunk)
                mse = torch.mean((rec - chunk) ** 2, dim=1)
                out_scores.append(mse.cpu().numpy())
        return np.concatenate(out_scores, axis=0)

    train_errors = _score_array(X_tr_full)
    test_errors = _score_array(X_te_s)

    # Eşik = eğitim hatasının 99. persentili
    threshold = float(np.percentile(train_errors, 99.0))

    metrics = evaluate_metropt_predictions(
        df_test, test_errors, threshold=threshold, failures=failures
    )
    metrics["device"] = str(device)
    metrics["best_val_mse"] = round(best_val_loss, 6)
    metrics["train_window_count"] = int(len(df_train))
    metrics["threshold_method"] = "train_reconstruction_error_p99"

    # P2 canlı çıkarım için PyTorch ağırlıkları + scaler + meta JSON kaydet
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "input_dim": model.input_dim,
            "hidden_dims": list(model.hidden_dims),
        },
        save_dir / "autoencoder.pt",
    )
    joblib.dump(scaler, save_dir / "autoencoder_scaler.joblib")
    meta = {
        "model_type": "dense_autoencoder",
        "weights_file": "autoencoder.pt",
        "scaler_file": "autoencoder_scaler.joblib",
        "input_dim": model.input_dim,
        "hidden_dims": list(model.hidden_dims),
        "score_formula": "mean((autoencoder(scaler.transform(X)) - scaler.transform(X))**2)",
        "threshold": threshold,
        "threshold_percentile": 99.0,
        "alarm_consecutive_k": METROPT_ALARM_CONSECUTIVE_K,
        "window_seconds": METROPT_WINDOW_SECONDS,
        "stride_seconds": METROPT_STRIDE_SECONDS,
        "pre_failure_hours": METROPT_PRE_FAILURE_HOURS,
        "features": feat_cols,
    }
    (save_dir / "autoencoder_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _plot_anomaly_timeseries(
        df_test,
        test_errors,
        threshold=threshold,
        failures=failures,
        title="MetroPT-3 — PyTorch Dense Autoencoder Yeniden Yapılandırma Hatası (Test Dönemi)",
        ylabel="MSE Yeniden Yapılandırma Hatası",
        save_path=fig_dir / "metropt_anomaly_autoencoder.png",
    )
    return metrics


def _train_xgboost_lofo(
    df_labeled: pd.DataFrame,
    failures: list[FailureEvent],
    save_dir: Path,
    fig_dir: Path,
) -> dict[str, Any]:
    """XGBoost sınıflandırıcısını Leave-One-Failure-Out (LOFO) kronolojik bloklarla değerlendirir.

    Arıza süresince olan pencereler ayrı bir sınıf olarak işaretlenir
    (0: normal, 1: arıza öncesi [2 saat], 2: arıza süresince). Karar skoru,
    arıza risk olasılığı P(arıza öncesi) + P(arıza süresince) = 1 - P(normal)
    olarak hesaplanır; böylece ağaçlar gerçek hava kaçağı fiziğini öğrenir.
    """
    import xgboost as xgb

    set_global_seed(RANDOM_SEED, with_torch=False)
    feat_cols = list(FEATURE_COLUMNS)
    X_all = df_labeled[feat_cols].to_numpy(dtype=np.float32)
    y_all = df_labeled["label"].to_numpy(dtype=np.int32)
    blocks = build_lofo_time_blocks(df_labeled, failures)

    oof_scores = np.zeros(len(df_labeled), dtype=np.float64)
    fold_thresholds: list[float] = []
    fold_summaries: list[dict[str, Any]] = []

    def _compute_sample_weights(y_vec: np.ndarray) -> np.ndarray:
        counts = np.bincount(y_vec, minlength=3).astype(np.float64)
        # Sınıf dengesizliği için karekök ters frekans ağırlığı
        w_cls = np.sqrt(counts[0] / np.maximum(counts, 1.0))
        w_cls[0] = 1.0
        return w_cls[y_vec]

    for held_out in range(1, len(failures) + 1):
        tr_mask = blocks != held_out
        te_mask = blocks == held_out

        X_tr = X_all[tr_mask]
        y_tr = y_all[tr_mask]
        X_te = X_all[te_mask]
        sw_tr = _compute_sample_weights(y_tr)

        clf = xgb.XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=2.0,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=RANDOM_SEED + held_out,
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr, sample_weight=sw_tr)

        te_probs_3 = clf.predict_proba(X_te)
        # Toplam arıza risk olasılığı: P(pre_failure) + P(during_failure)
        te_risk = te_probs_3[:, LABEL_PRE_FAILURE] + te_probs_3[:, LABEL_DURING_FAILURE]
        oof_scores[te_mask] = te_risk

        fold_thr = 0.50
        fold_thresholds.append(fold_thr)
        fold_eval = evaluate_metropt_predictions(
            df_labeled.loc[te_mask].reset_index(drop=True),
            te_risk,
            threshold=fold_thr,
            failures=[failures[held_out - 1]],
        )
        fold_summaries.append(
            {
                "held_out_failure_id": held_out,
                "train_windows": int(tr_mask.sum()),
                "train_pre_failure": int((y_tr == LABEL_PRE_FAILURE).sum()),
                "train_during_failure": int((y_tr == LABEL_DURING_FAILURE).sum()),
                "test_windows": int(te_mask.sum()),
                "pr_auc_pre_failure": fold_eval["window_metrics_pre_failure"]["pr_auc"],
                "pr_auc_all_fault": fold_eval["window_metrics_all_fault"]["pr_auc"],
                "f1_all_fault": fold_eval["window_metrics_all_fault"]["f1"],
                "detected_pre_failure": fold_eval["per_failure"][0]["detected_pre_failure"],
                "detected_during_or_pre_failure": fold_eval["per_failure"][0]["detected_during_or_pre_failure"],
                "lead_time_minutes": fold_eval["per_failure"][0]["lead_time_minutes"],
                "offset_before_start_minutes": fold_eval["per_failure"][0]["offset_before_start_minutes"],
                "false_alarms_per_day": fold_eval["false_alarms"]["false_alarms_per_day"],
            }
        )

    global_threshold = float(np.mean(fold_thresholds))

    # Tüm zaman çizelgesi üzerinde birleştirilmiş OOF (out-of-fold) değerlendirmesi
    metrics = evaluate_metropt_predictions(
        df_labeled.reset_index(drop=True),
        oof_scores,
        threshold=global_threshold,
        failures=failures,
    )
    metrics["validation_scheme"] = "leave_one_failure_out_time_blocks_3class"
    metrics["classes"] = {"0": "normal", "1": "pre_failure_2h", "2": "during_failure"}
    metrics["score_definition"] = "P(pre_failure) + P(during_failure)"
    metrics["folds"] = fold_summaries

    # P2 canlı servisinde kullanılacak final XGBoost modelini tüm 3 sınıflı veriyle eğit
    sw_all = _compute_sample_weights(y_all)
    final_clf = xgb.XGBClassifier(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    final_clf.fit(X_all, y_all, sample_weight=sw_all)

    # Gain tabanlı öznitelik önem sıralaması
    booster = final_clf.get_booster()
    gain_map = booster.get_score(importance_type="gain")
    importances = np.array([gain_map.get(f"f{i}", 0.0) for i in range(len(feat_cols))], dtype=np.float64)
    top_order = np.argsort(importances)[::-1][:10]
    metrics["top_10_features_gain"] = [
        {"feature": feat_cols[i], "gain": round(float(importances[i]), 3)} for i in top_order
    ]

    joblib.dump(final_clf, save_dir / "xgboost_classifier.joblib")
    meta = {
        "model_type": "xgboost_classifier_3class",
        "model_file": "xgboost_classifier.joblib",
        "classes": {"0": "normal", "1": "pre_failure", "2": "during_failure"},
        "score_formula": "model.predict_proba(X)[:, 1] + model.predict_proba(X)[:, 2]",
        "threshold": global_threshold,
        "alarm_consecutive_k": METROPT_ALARM_CONSECUTIVE_K,
        "window_seconds": METROPT_WINDOW_SECONDS,
        "stride_seconds": METROPT_STRIDE_SECONDS,
        "pre_failure_hours": METROPT_PRE_FAILURE_HOURS,
        "features": feat_cols,
        "note": "3 sınıflı final model (0:normal, 1:arıza öncesi, 2:arıza süresince); raporlanan metrikler LOFO OOF sonuçlarıdır.",
    }
    (save_dir / "xgboost_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _plot_anomaly_timeseries(
        df_labeled.reset_index(drop=True),
        oof_scores,
        threshold=global_threshold,
        failures=failures,
        title="MetroPT-3 — XGBoost (3-Sınıf LOFO OOF) Arıza Risk Olasılığı",
        ylabel="Arıza Risk Olasılığı P(1+2)",
        save_path=fig_dir / "metropt_anomaly_xgboost.png",
    )
    _plot_xgb_feature_importance(
        feat_cols,
        importances,
        save_path=fig_dir / "metropt_xgboost_feature_importance.png",
        top_k=20,
    )
    return metrics


def _run_stage(stage: str, out_json: Path, force_rebuild_windows: bool = False) -> None:
    """Belirtilen alt aşamayı (iso_ae veya xgb) tek başına çalıştırıp JSON olarak yazar."""
    save_dir = MODELS_DIR / "metropt"
    save_dir.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    failures = load_failures()
    df_win = load_or_build_metropt_windows(force_rebuild=force_rebuild_windows)
    df_labeled = label_metropt_windows(df_win, failures, pre_failure_hours=METROPT_PRE_FAILURE_HOURS)

    first_pre_start = failures[0].start - pd.Timedelta(hours=METROPT_PRE_FAILURE_HOURS)
    df_train_normal = df_labeled[df_labeled["timestamp"] < first_pre_start].reset_index(drop=True)
    df_test_anomaly = df_labeled[df_labeled["timestamp"] >= first_pre_start].reset_index(drop=True)

    payload: dict[str, Any] = {}
    if stage == "iso_ae":
        payload["isolation_forest"] = _train_isolation_forest(
            df_train_normal, df_test_anomaly, failures, save_dir=save_dir, fig_dir=FIGURES_DIR
        )
        payload["autoencoder"] = _train_autoencoder(
            df_train_normal, df_test_anomaly, failures, save_dir=save_dir, fig_dir=FIGURES_DIR
        )
        payload["_meta"] = {
            "total_windows": int(len(df_labeled)),
            "label_distribution": {
                "normal": int((df_labeled["label"] == LABEL_NORMAL).sum()),
                "pre_failure": int((df_labeled["label"] == LABEL_PRE_FAILURE).sum()),
                "during_failure": int((df_labeled["label"] == LABEL_DURING_FAILURE).sum()),
            },
        }
    elif stage == "xgb":
        payload["xgboost_lofo"] = _train_xgboost_lofo(
            df_labeled, failures, save_dir=save_dir, fig_dir=FIGURES_DIR
        )
    else:
        raise ValueError(f"Bilinmeyen aşama: {stage}")

    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_metropt_pipeline(force_rebuild_windows: bool = False) -> dict[str, Any]:
    """MetroPT-3 çevrimdışı ML hattını yalıtılmış alt süreçlerle uçtan uca çalıştırır."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    src_path = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path

    part_iso_ae = RESULTS_DIR / ".tmp_metropt_iso_ae.json"
    part_xgb = RESULTS_DIR / ".tmp_metropt_xgb.json"

    cmd_iso = [sys.executable, "-m", "pdm.metropt_models", "--stage", "iso_ae", "--out", str(part_iso_ae)]
    if force_rebuild_windows:
        cmd_iso.append("--rebuild-cache")
    subprocess.run(cmd_iso, env=env, check=True)

    cmd_xgb = [sys.executable, "-m", "pdm.metropt_models", "--stage", "xgb", "--out", str(part_xgb)]
    subprocess.run(cmd_xgb, env=env, check=True)

    d_iso_ae = json.loads(part_iso_ae.read_text(encoding="utf-8"))
    d_xgb = json.loads(part_xgb.read_text(encoding="utf-8"))
    part_iso_ae.unlink(missing_ok=True)
    part_xgb.unlink(missing_ok=True)

    summary = {
        "dataset": "MetroPT-3",
        "window_seconds": METROPT_WINDOW_SECONDS,
        "stride_seconds": METROPT_STRIDE_SECONDS,
        "pre_failure_hours": METROPT_PRE_FAILURE_HOURS,
        "alarm_consecutive_k": METROPT_ALARM_CONSECUTIVE_K,
        "feature_count": len(FEATURE_COLUMNS),
        "total_windows": d_iso_ae["_meta"]["total_windows"],
        "label_distribution": d_iso_ae["_meta"]["label_distribution"],
        "models": {
            "isolation_forest": d_iso_ae["isolation_forest"],
            "autoencoder": d_iso_ae["autoencoder"],
            "xgboost_lofo": d_xgb["xgboost_lofo"],
        },
    }

    metrics_path = RESULTS_DIR / "metrics_metropt.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _cli() -> None:
    parser = argparse.ArgumentParser(description="MetroPT-3 model aşama çalıştırıcısı")
    parser.add_argument("--stage", required=True, choices=("iso_ae", "xgb"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()
    _run_stage(args.stage, args.out, force_rebuild_windows=args.rebuild_cache)


if __name__ == "__main__":
    _cli()
