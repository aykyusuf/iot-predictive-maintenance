"""NASA C-MAPSS FD001 Kalan Faydalı Ömür (RUL) tahmin hattı.

İçerik:
1. Veri yükleme, RUL = max_cycle - cycle (125'te kırpma)
2. Sabit / varyanssız sensörlerin veriden tespit edilip atılması + yalnızca train ile MinMax ölçekleme
3. Motor bazında eğitim / doğrulama ayrımı (veri sızıntısı yok)
4. 30 döngülük pencere ile XGBoost, LSTM ve 1D-CNN modelleri (PyTorch MPS/CPU)
5. Test motorlarının son penceresiyle RUL_FD001.txt karşılaştırması (RMSE, MAE, NASA score)

Not: macOS ARM64'te PyTorch ve XGBoost `libomp.dylib` çakışmasını önlemek için
XGBoost ve PyTorch aşamaları yalıtılmış alt süreçlerde çalıştırılır.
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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .config import (
    CMAPSS_DIR,
    CMAPSS_RUL_CAP,
    CMAPSS_VAL_RATIO,
    CMAPSS_WINDOW_SIZE,
    FIGURES_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    RESULTS_DIR,
    get_torch_device,
    set_global_seed,
)

CMAPSS_COLUMNS: list[str] = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
OP_COLUMNS: list[str] = ["op1", "op2", "op3"]
SENSOR_COLUMNS: list[str] = [f"s{i}" for i in range(1, 22)]


def compute_nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NASA C-MAPSS asimetrik skor fonksiyonu: d = pred - true.

    d < 0 (erken tahmin): exp(-d / 13) - 1
    d >= 0 (geç tahmin, daha ağır ceza): exp(d / 10) - 1
    """
    d = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    scores = np.where(d < 0.0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(scores))


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE ve NASA skorunu hesaplar."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    mae = float(np.mean(np.abs(yp - yt)))
    nasa = compute_nasa_score(yt, yp)
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "nasa_score": round(nasa, 2),
    }


def load_cmapss_fd001(
    data_dir: Path = CMAPSS_DIR,
    rul_cap: int = CMAPSS_RUL_CAP,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """FD001 eğitim, test ve gerçek test RUL dosyalarını yükler."""
    train_df = pd.read_csv(data_dir / "train_FD001.txt", sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
    test_df = pd.read_csv(data_dir / "test_FD001.txt", sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
    rul_true = pd.read_csv(data_dir / "RUL_FD001.txt", sep=r"\s+", header=None, names=["rul"])["rul"].to_numpy(
        dtype=np.float32
    )

    max_cycles = train_df.groupby("unit")["cycle"].transform("max")
    train_df["rul"] = np.minimum(max_cycles - train_df["cycle"], rul_cap).astype(np.float32)

    return train_df, test_df, rul_true


def select_informative_sensors(
    train_df: pd.DataFrame,
    std_threshold: float = 1e-2,
) -> tuple[list[str], list[str]]:
    """Eğitim verisindeki varyansa göre bilgilendirici sensörleri seçer."""
    kept: list[str] = []
    dropped: list[str] = list(OP_COLUMNS)
    for col in SENSOR_COLUMNS:
        std_val = float(train_df[col].std(ddof=0))
        nunique = int(train_df[col].nunique())
        if std_val < std_threshold or nunique <= 2:
            dropped.append(col)
        else:
            kept.append(col)
    return kept, dropped


def build_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int = CMAPSS_WINDOW_SIZE,
    include_target: bool = True,
    last_window_only: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Motor bazında (N, window_size, F) zaman pencereleri üretir."""
    seqs: list[np.ndarray] = []
    targets: list[float] = []
    units: list[int] = []

    for unit_id, grp in df.groupby("unit", sort=True):
        grp_sorted = grp.sort_values("cycle")
        vals = grp_sorted[feature_cols].to_numpy(dtype=np.float32)
        n = len(vals)
        if n < window_size:
            raise ValueError(f"Motor {unit_id} yalnızca {n} döngüye sahip; pencere={window_size}.")

        if last_window_only:
            seqs.append(vals[n - window_size : n])
            units.append(int(unit_id))
            if include_target:
                targets.append(float(grp_sorted["rul"].iloc[-1]))
        else:
            ruls = grp_sorted["rul"].to_numpy(dtype=np.float32) if include_target else None
            for end in range(window_size, n + 1):
                seqs.append(vals[end - window_size : end])
                units.append(int(unit_id))
                if include_target and ruls is not None:
                    targets.append(float(ruls[end - 1]))

    X = np.stack(seqs, axis=0)
    y = np.asarray(targets, dtype=np.float32) if include_target else None
    u = np.asarray(units, dtype=np.int32)
    return X, y, u


def sequences_to_tabular(X_seq: np.ndarray, sensor_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """(N, W, F) pencerelerini XGBoost için özet istatistik özniteliklerine dönüştürür."""
    _, w, _ = X_seq.shape
    t = np.arange(w, dtype=np.float32)
    t_centered = t - t.mean()
    t_denom = float(np.sum(t_centered ** 2))

    mean_f = np.mean(X_seq, axis=1)
    std_f = np.std(X_seq, axis=1)
    min_f = np.min(X_seq, axis=1)
    max_f = np.max(X_seq, axis=1)
    last_f = X_seq[:, -1, :]
    diff_f = X_seq[:, -1, :] - X_seq[:, 0, :]
    slope_f = np.sum(X_seq * t_centered[None, :, None], axis=1) / t_denom

    feats = np.concatenate([mean_f, std_f, min_f, max_f, last_f, diff_f, slope_f], axis=1)
    names = [
        f"{s}_{stat}"
        for stat in ("mean", "std", "min", "max", "last", "diff", "slope")
        for s in sensor_names
    ]
    return feats.astype(np.float32), names


def _prepare_cmapss_splits() -> dict[str, Any]:
    """Motor bazlı ayrım, MinMax ölçekleme (yalnızca train) ve 30 döngülük dizileri hazırlar."""
    train_df, test_df, y_test_true = load_cmapss_fd001()
    kept_sensors, dropped_cols = select_informative_sensors(train_df)

    all_units = np.sort(train_df["unit"].unique())
    rng = np.random.default_rng(RANDOM_SEED)
    perm_units = rng.permutation(all_units)
    n_val = max(1, int(round(len(all_units) * CMAPSS_VAL_RATIO)))
    val_units = set(int(u) for u in perm_units[:n_val])
    tr_units = set(int(u) for u in perm_units[n_val:])

    tr_df = train_df[train_df["unit"].isin(tr_units)].copy()
    val_df = train_df[train_df["unit"].isin(val_units)].copy()
    te_df = test_df.copy()

    # MinMax ölçekleme YALNIZCA eğitim motorlarına fit edilir
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    tr_df[kept_sensors] = scaler.fit_transform(tr_df[kept_sensors])
    val_df[kept_sensors] = scaler.transform(val_df[kept_sensors])
    te_df[kept_sensors] = scaler.transform(te_df[kept_sensors])

    X_tr_seq, y_tr, _ = build_sequences(tr_df, kept_sensors, window_size=CMAPSS_WINDOW_SIZE, include_target=True)
    X_val_seq, y_val, _ = build_sequences(val_df, kept_sensors, window_size=CMAPSS_WINDOW_SIZE, include_target=True)
    X_te_seq, _, test_units = build_sequences(
        te_df, kept_sensors, window_size=CMAPSS_WINDOW_SIZE, include_target=False, last_window_only=True
    )
    assert y_tr is not None and y_val is not None
    assert len(X_te_seq) == len(y_test_true), "Test motor sayısı ile RUL_FD001.txt uzunluğu eşleşmelidir."

    return {
        "scaler": scaler,
        "kept_sensors": kept_sensors,
        "dropped_cols": dropped_cols,
        "train_engines": len(tr_units),
        "val_engines": len(val_units),
        "test_engines": int(len(test_units)),
        "X_tr_seq": X_tr_seq,
        "y_tr": y_tr,
        "X_val_seq": X_val_seq,
        "y_val": y_val,
        "X_te_seq": X_te_seq,
        "y_test_true": y_test_true,
    }


def _train_torch_stage(data: dict[str, Any], save_dir: Path) -> dict[str, Any]:
    """LSTM ve 1D-CNN RUL modellerini PyTorch (MPS/CPU) ile eğitir."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    class RULLSTM(nn.Module):
        """30 döngülük sensör dizilerinden RUL tahmin eden 2 katmanlı LSTM ağı."""

        def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * 2, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x)
            feat = torch.cat([out[:, -1, :], out.mean(dim=1)], dim=1)
            return self.head(feat).squeeze(-1)

    class RULCNN1D(nn.Module):
        """30 döngülük sensör dizilerinden zamansal sırayı koruyarak RUL tahmin eden 1D-CNN."""

        def __init__(self, input_dim: int, dropout: float = 0.2) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.conv = nn.Sequential(
                nn.Conv1d(input_dim, 32, kernel_size=5, padding=2),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
                nn.Conv1d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
            )
            # 30 -> MaxPool1d(2) -> 15 -> AvgPool1d(3) -> 5 zaman dilimi (MPS uyumlu) + son adım
            self.temporal_pool = nn.AvgPool1d(kernel_size=3, stride=3)
            self.head = nn.Sequential(
                nn.Linear(64 * 5 + 64, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv(x.transpose(1, 2))
            pooled = self.temporal_pool(h).flatten(1)
            last_step = h[:, :, -1]
            return self.head(torch.cat([pooled, last_step], dim=1)).squeeze(-1)

    def _fit(
        model: nn.Module,
        epochs: int = 80,
        batch_size: int = 128,
        lr: float = 1e-3,
        patience: int = 12,
    ) -> tuple[nn.Module, np.ndarray, np.ndarray, int]:
        model = model.to(device)
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(data["X_tr_seq"]), torch.from_numpy(data["y_tr"])),
            batch_size=batch_size,
            shuffle=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=4
        )
        criterion = nn.MSELoss()

        X_val_t = torch.from_numpy(data["X_val_seq"]).to(device)
        best_val_rmse = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        bad_epochs = 0

        for epoch in range(1, epochs + 1):
            model.train()
            for bx, by in train_loader:
                bx = bx.to(device)
                by = by.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(bx), by)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_preds = model(X_val_t).cpu().numpy()
            val_rmse = float(np.sqrt(np.mean((val_preds - data["y_val"]) ** 2)))
            scheduler.step(val_rmse)

            if val_rmse < best_val_rmse - 1e-4:
                best_val_rmse = val_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            val_pred = np.clip(model(X_val_t).cpu().numpy(), 0.0, None)
            test_pred = np.clip(model(torch.from_numpy(data["X_te_seq"]).to(device)).cpu().numpy(), 0.0, None)
        return model, val_pred, test_pred, best_epoch

    device = get_torch_device()
    n_sensors = len(data["kept_sensors"])

    set_global_seed(RANDOM_SEED, with_torch=True)
    lstm_model = RULLSTM(input_dim=n_sensors, hidden_dim=64, num_layers=2, dropout=0.2)
    lstm_model, lstm_val, lstm_test, lstm_ep = _fit(lstm_model)

    set_global_seed(RANDOM_SEED, with_torch=True)
    cnn_model = RULCNN1D(input_dim=n_sensors, dropout=0.2)
    cnn_model, cnn_val, cnn_test, cnn_ep = _fit(cnn_model)

    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in lstm_model.state_dict().items()},
            "input_dim": n_sensors,
            "hidden_dim": lstm_model.hidden_dim,
            "num_layers": lstm_model.num_layers,
        },
        save_dir / "lstm_rul.pt",
    )
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in cnn_model.state_dict().items()},
            "input_dim": n_sensors,
        },
        save_dir / "cnn1d_rul.pt",
    )

    return {
        "lstm": {
            "val": compute_regression_metrics(data["y_val"], lstm_val),
            "test": compute_regression_metrics(data["y_test_true"], lstm_test),
            "best_epoch": int(lstm_ep),
            "device": str(device),
            "test_preds": lstm_test.tolist(),
        },
        "cnn1d": {
            "val": compute_regression_metrics(data["y_val"], cnn_val),
            "test": compute_regression_metrics(data["y_test_true"], cnn_test),
            "best_epoch": int(cnn_ep),
            "device": str(device),
            "test_preds": cnn_test.tolist(),
        },
    }


def _train_xgb_stage(data: dict[str, Any], save_dir: Path) -> dict[str, Any]:
    """Son 30 döngünün özet pencere öznitelikleriyle XGBoost RUL regresyonu eğitir."""
    import xgboost as xgb

    set_global_seed(RANDOM_SEED, with_torch=False)
    X_tr_tab, tab_names = sequences_to_tabular(data["X_tr_seq"], data["kept_sensors"])
    X_val_tab, _ = sequences_to_tabular(data["X_val_seq"], data["kept_sensors"])
    X_te_tab, _ = sequences_to_tabular(data["X_te_seq"], data["kept_sensors"])

    xgb_reg = xgb.XGBRegressor(
        n_estimators=600,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=2.0,
        objective="reg:squarederror",
        early_stopping_rounds=30,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    xgb_reg.fit(X_tr_tab, data["y_tr"], eval_set=[(X_val_tab, data["y_val"])], verbose=False)
    xgb_val = np.clip(xgb_reg.predict(X_val_tab), 0.0, None)
    xgb_test = np.clip(xgb_reg.predict(X_te_tab), 0.0, None)

    joblib.dump(data["scaler"], save_dir / "minmax_scaler.joblib")
    joblib.dump(xgb_reg, save_dir / "xgboost_rul.joblib")

    meta = {
        "dataset": "C-MAPSS FD001",
        "rul_cap": CMAPSS_RUL_CAP,
        "window_size": CMAPSS_WINDOW_SIZE,
        "kept_sensors": data["kept_sensors"],
        "dropped_columns": data["dropped_cols"],
        "tabular_features": tab_names,
    }
    (save_dir / "cmapss_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "xgboost": {
            "val": compute_regression_metrics(data["y_val"], xgb_val),
            "test": compute_regression_metrics(data["y_test_true"], xgb_test),
            "best_iteration": int(xgb_reg.best_iteration),
            "tabular_feature_count": len(tab_names),
            "test_preds": xgb_test.tolist(),
        },
        "_meta": {
            "train_engines": data["train_engines"],
            "val_engines": data["val_engines"],
            "test_engines": data["test_engines"],
            "train_windows": int(len(data["X_tr_seq"])),
            "val_windows": int(len(data["X_val_seq"])),
            "kept_sensors": data["kept_sensors"],
            "dropped_columns": data["dropped_cols"],
            "y_test_true": data["y_test_true"].tolist(),
        },
    }


def _plot_cmapss_results(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    metrics_by_model: dict[str, dict[str, Any]],
    save_path: Path,
) -> None:
    """Tahmin vs gerçek RUL saçılım + sıralı motor karşılaştırma grafiği çizer."""
    model_order = [
        ("xgboost", "XGBoost (Pencere 30)"),
        ("lstm", "LSTM (Pencere 30)"),
        ("cnn1d", "1D-CNN (Pencere 30)"),
    ]
    colors = {"xgboost": "#1f77b4", "lstm": "#2ca02c", "cnn1d": "#d62728"}

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=150)

    max_val = max(float(np.max(y_true)), max(float(np.max(p)) for p in preds_by_model.values())) + 5.0
    sort_idx = np.argsort(y_true)
    sorted_true = y_true[sort_idx]
    x_rank = np.arange(1, len(y_true) + 1)

    for col_idx, (key, label) in enumerate(model_order):
        pred = preds_by_model[key]
        m = metrics_by_model[key]["test"]

        ax_s = axes[0, col_idx]
        ax_s.scatter(y_true, pred, s=22, alpha=0.75, color=colors[key], edgecolors="white", linewidths=0.4)
        ax_s.plot([0, max_val], [0, max_val], "k--", lw=1.1, alpha=0.7, label="İdeal (y = x)")
        ax_s.set_xlim(0, max_val)
        ax_s.set_ylim(0, max_val)
        ax_s.set_title(
            f"{label}\nRMSE={m['rmse']:.2f} | NASA={m['nasa_score']:.1f}",
            fontsize=10,
            fontweight="bold",
        )
        ax_s.set_xlabel("Gerçek RUL (döngü)")
        if col_idx == 0:
            ax_s.set_ylabel("Tahmin Edilen RUL (döngü)")
        ax_s.grid(True, alpha=0.25)
        ax_s.legend(loc="upper left", fontsize=8)

        ax_l = axes[1, col_idx]
        ax_l.plot(x_rank, sorted_true, color="#111111", lw=1.6, label="Gerçek RUL")
        ax_l.plot(x_rank, pred[sort_idx], color=colors[key], lw=1.2, alpha=0.85, label="Tahmin RUL")
        ax_l.set_xlabel("Test Motoru (Gerçek RUL Sırasına Göre)")
        if col_idx == 0:
            ax_l.set_ylabel("RUL (döngü)")
        ax_l.grid(True, alpha=0.25)
        ax_l.legend(loc="upper left", fontsize=8)

    fig.suptitle(
        "NASA C-MAPSS FD001 — Test Seti RUL Tahmin vs Gerçek Karşılaştırması",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _run_stage(stage: str, out_json: Path) -> None:
    """Belirtilen C-MAPSS aşamasını (xgb veya deep) tek başına çalıştırır."""
    save_dir = MODELS_DIR / "cmapss"
    save_dir.mkdir(parents=True, exist_ok=True)
    data = _prepare_cmapss_splits()

    if stage == "xgb":
        payload = _train_xgb_stage(data, save_dir=save_dir)
    elif stage == "deep":
        payload = _train_torch_stage(data, save_dir=save_dir)
    else:
        raise ValueError(f"Bilinmeyen aşama: {stage}")

    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_cmapss_pipeline() -> dict[str, Any]:
    """C-MAPSS FD001 RUL eğitim ve değerlendirme hattını yalıtılmış alt süreçlerle çalıştırır."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    src_path = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path

    part_xgb = RESULTS_DIR / ".tmp_cmapss_xgb.json"
    part_deep = RESULTS_DIR / ".tmp_cmapss_deep.json"

    subprocess.run(
        [sys.executable, "-m", "pdm.cmapss", "--stage", "xgb", "--out", str(part_xgb)],
        env=env,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pdm.cmapss", "--stage", "deep", "--out", str(part_deep)],
        env=env,
        check=True,
    )

    d_xgb = json.loads(part_xgb.read_text(encoding="utf-8"))
    d_deep = json.loads(part_deep.read_text(encoding="utf-8"))
    part_xgb.unlink(missing_ok=True)
    part_deep.unlink(missing_ok=True)

    meta = d_xgb["_meta"]
    y_test_true = np.asarray(meta["y_test_true"], dtype=np.float32)

    preds_by_model = {
        "xgboost": np.asarray(d_xgb["xgboost"].pop("test_preds"), dtype=np.float32),
        "lstm": np.asarray(d_deep["lstm"].pop("test_preds"), dtype=np.float32),
        "cnn1d": np.asarray(d_deep["cnn1d"].pop("test_preds"), dtype=np.float32),
    }

    models_metrics = {
        "xgboost": d_xgb["xgboost"],
        "lstm": d_deep["lstm"],
        "cnn1d": d_deep["cnn1d"],
    }

    _plot_cmapss_results(
        y_test_true,
        preds_by_model=preds_by_model,
        metrics_by_model=models_metrics,
        save_path=FIGURES_DIR / "cmapss_pred_vs_true.png",
    )

    summary = {
        "dataset": "NASA C-MAPSS FD001",
        "rul_cap": CMAPSS_RUL_CAP,
        "window_size": CMAPSS_WINDOW_SIZE,
        "train_engines": meta["train_engines"],
        "val_engines": meta["val_engines"],
        "test_engines": meta["test_engines"],
        "train_windows": meta["train_windows"],
        "val_windows": meta["val_windows"],
        "kept_sensors": meta["kept_sensors"],
        "dropped_columns": meta["dropped_columns"],
        "models": models_metrics,
    }

    metrics_path = RESULTS_DIR / "metrics_cmapss.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _cli() -> None:
    parser = argparse.ArgumentParser(description="C-MAPSS FD001 model aşama çalıştırıcısı")
    parser.add_argument("--stage", required=True, choices=("xgb", "deep"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    _run_stage(args.stage, args.out)


if __name__ == "__main__":
    _cli()
