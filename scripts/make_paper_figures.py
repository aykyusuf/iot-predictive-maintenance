"""IEEE konferans makalesi için tek stilde vektör (PDF) şekiller üretir.

Modelleri veya deneyleri YENİDEN ÇALIŞTIRMAZ; yalnızca mevcut kayıtlı
sonuç dosyalarından (`results/`) ve eğitimli model ağırlıklarından
(`models/`, yalnızca çıkarım) okunur, basılı boyutta (>= 8 pt) PDF şekiller
üretir.

Çıktı klasörü: `results/figures/paper/`
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_NET_DIR = RESULTS_DIR / "network"
MODELS_DIR = PROJECT_ROOT / "models"
OUT_DIR = RESULTS_DIR / "figures" / "paper"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# IEEEtran sütun genişlikleri (inç)
COL_W = 3.50
FULL_W = 7.16

# Okabe-Ito renk körü dostu ortak palet
# QoS 0 / 1 / 2 için ayrılmış sabit renkler (başka metriklerde kullanılmaz)
C_QOS0 = "#0072B2"   # Mavi (QoS 0)
C_QOS1 = "#E69F00"   # Turuncu (QoS 1)
C_QOS2 = "#D55E00"   # Kırmızı-turuncu (QoS 2)

# QoS dışı metrik ve model grafikleri için ayrı palet
C_TEAL = "#009E73"     # Yeşil-camgöbeği
C_PURPLE = "#7A5195"   # Koyu mor
C_NAVY = "#2B4162"     # Lacivert-arduvaz
C_SLATE = "#4A5568"    # Koyu gri-mavi
C_ROSE = "#A63A50"     # Bordo-gül
C_CRIMSON = "#B2182B"  # Uyarı kırmızısı
C_YELLOW = "#F0E442"   # Ön-arıza sarısı
C_DARK = "#222222"
C_GRAY = "#666666"

# Geriye dönük takma adlar
C_BLUE = C_QOS0
C_ORANGE = C_QOS1
C_VERM = C_QOS2
C_GREEN = C_TEAL

QOS_COLORS = {0: C_QOS0, 1: C_QOS1, 2: C_QOS2}

TR_MONTHS = {
    1: "Oca",
    2: "Şub",
    3: "Mar",
    4: "Nis",
    5: "May",
    6: "Haz",
    7: "Tem",
    8: "Ağu",
    9: "Eyl",
    10: "Eki",
    11: "Kas",
    12: "Ara",
}


def fmt_tr(val: float, decimals: int = 1) -> str:
    """Sayıyı Türkçe biçimde (binlik nokta, ondalık virgül) biçimlendirir."""
    if decimals == 0:
        s = f"{val:,.0f}"
    else:
        s = f"{val:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def tr_tick_formatter(decimals: int | None = None) -> FuncFormatter:
    """Matplotlib eksen etiketleri için Türkçe ondalık/binlik biçimleyici."""

    def _fn(x: float, _pos: int) -> str:
        if decimals is not None:
            return fmt_tr(x, decimals)
        if abs(x - round(x)) < 1e-9:
            return fmt_tr(x, 0)
        if abs(x * 10 - round(x * 10)) < 1e-6:
            return fmt_tr(x, 1)
        return fmt_tr(x, 2)

    return FuncFormatter(_fn)


def tr_date_formatter(x: float, _pos: int) -> str:
    dt = mdates.num2date(x)
    return f"{dt.day:02d} {TR_MONTHS[dt.month]}"


def configure_rcparams() -> None:
    """Tüm makale şekilleri için ortak yayın stili (basılı boyutta >= 8 pt)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.7,
            "axes.edgecolor": "#333333",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "axes.unicode_minus": False,
        }
    )


def _save_pdf(fig: plt.Figure, name: str) -> Path:
    out = OUT_DIR / f"{name}.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"[make_paper_figures] Yazıldı -> {out}")
    return out


# ============================================================================
# 1. MetroPT-3 Isolation Forest (Genel Görünüm + Arıza #2 ve #4 Yakın Plan)
# ============================================================================
def make_metropt_if() -> None:
    from pdm.metropt_data import (
        label_metropt_windows,
        load_failures,
        load_or_build_metropt_windows,
    )
    from pdm.metropt_models import apply_consecutive_alarm

    failures = load_failures()
    df_win = load_or_build_metropt_windows(force_rebuild=False)
    df_lab = label_metropt_windows(df_win, failures, pre_failure_hours=2.0)

    meta_if = json.loads((MODELS_DIR / "metropt" / "isolation_forest_meta.json").read_text(encoding="utf-8"))
    metrics_ref = json.loads((RESULTS_DIR / "metrics_metropt.json").read_text(encoding="utf-8"))
    bundle = joblib.load(MODELS_DIR / "metropt" / "isolation_forest.joblib")

    test_start = pd.Timestamp(metrics_ref["models"]["isolation_forest"]["eval_start"])
    df_test = df_lab[pd.to_datetime(df_lab["timestamp"]) >= test_start].reset_index(drop=True)
    X_test = df_test[meta_if["features"]].to_numpy(dtype=np.float32)
    scores = -bundle["model"].decision_function(bundle["scaler"].transform(X_test))
    threshold = float(meta_if["threshold"])

    ts = pd.to_datetime(df_test["timestamp"]).reset_index(drop=True)
    alarm_active, _ = apply_consecutive_alarm(scores, ts, threshold=threshold, k=3)
    pre_delta = pd.Timedelta(hours=2.0)

    fig = plt.figure(figsize=(FULL_W, 3.40))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.46, wspace=0.22)

    # Üst panel: Tüm test dönemi
    ax_top = fig.add_subplot(gs[0, :])
    step = max(1, len(ts) // 8000)
    ax_top.plot(ts.iloc[::step], scores[::step], color=C_BLUE, lw=0.6, alpha=0.85, label="Anomali skoru")
    ax_top.axhline(
        threshold,
        color=C_VERM,
        ls="--",
        lw=1.1,
        label=f"Eşik ({fmt_tr(threshold, 4)})",
    )

    y_hi = float(max(np.percentile(scores, 99.8), threshold * 1.5))
    y_lo = float(min(np.min(scores), -0.15))
    ax_top.set_ylim(y_lo - 0.01, y_hi * 1.18)

    for i, ev in enumerate(failures):
        ax_top.axvspan(
            ev.start - pre_delta,
            ev.start,
            color=C_ORANGE,
            alpha=0.35,
            label="Ön-arıza (2 sa)" if i == 0 else None,
        )
        ax_top.axvspan(
            ev.start,
            ev.end,
            color=C_VERM,
            alpha=0.22,
            label="Arıza aralığı" if i == 0 else None,
        )
        ax_top.text(
            ev.start,
            ax_top.get_ylim()[1] * 0.97,
            f"A{ev.failure_id}",
            fontsize=8.0,
            fontweight="bold",
            color="#8B2500",
            va="top",
            ha="left",
        )

    ax_top.set_ylabel("Anomali skoru")
    ax_top.yaxis.set_major_formatter(tr_tick_formatter(2))
    ax_top.xaxis.set_major_formatter(FuncFormatter(tr_date_formatter))
    ax_top.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.24),
        ncol=4,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.2,
    )

    # Alt paneller: Arıza #2 ve Arıza #4 yakın planları
    zoom_targets = [
        (failures[1], "Arıza #2 (29 May 23:30, +10 dk)"),
        (failures[3], "Arıza #4 (15 Tem 14:30, +109 dk)"),
    ]
    for col_idx, (ev, panel_title) in enumerate(zoom_targets):
        ax = fig.add_subplot(gs[1, col_idx])
        z_start = ev.start - pd.Timedelta(hours=4)
        z_end = min(ev.end + pd.Timedelta(hours=1.5), ev.start + pd.Timedelta(hours=8))
        mask = (ts >= z_start) & (ts <= z_end)
        sub_ts = ts[mask]
        sub_sc = scores[mask]
        sub_al = alarm_active[mask]

        ax.plot(sub_ts, sub_sc, color=C_BLUE, lw=0.95)
        if sub_al.any():
            ax.scatter(
                sub_ts[sub_al],
                sub_sc[sub_al],
                color=C_VERM,
                s=9,
                zorder=4,
                label="Alarm (k≥3)",
            )
        ax.axhline(threshold, color=C_VERM, ls="--", lw=1.0)
        ax.axvspan(ev.start - pre_delta, ev.start, color=C_ORANGE, alpha=0.32)
        ax.axvspan(ev.start, min(ev.end, z_end), color=C_VERM, alpha=0.20)
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.yaxis.set_major_formatter(tr_tick_formatter(2))
        ax.set_title(panel_title, pad=4)
        ax.set_xlabel("Saat (UTC)")
        if col_idx == 0:
            ax.set_ylabel("Anomali skoru")
        else:
            ax.legend(loc="upper left", frameon=True, markerscale=1.3)

    _save_pdf(fig, "fig_metropt_if")


# ============================================================================
# 2. MetroPT-3 XGBoost LOFO Katman Bazlı PR-AUC ve F1 (metrics_metropt.json)
# ============================================================================
def make_metropt_xgb_lofo() -> None:
    metrics = json.loads((RESULTS_DIR / "metrics_metropt.json").read_text(encoding="utf-8"))
    folds = metrics["models"]["xgboost_lofo"]["folds"]

    labels = [f"A{f['held_out_failure_id']}" for f in folds]
    pr_aucs = [float(f["pr_auc_all_fault"]) for f in folds]
    f1s = [float(f["f1_all_fault"]) for f in folds]

    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    b1 = ax.bar(x - w / 2, pr_aucs, width=w, color=C_TEAL, label="Tüm-arıza PR-AUC")
    b2 = ax.bar(x + w / 2, f1s, width=w, color=C_PURPLE, label="Tüm-arıza F1")

    for idx, (rect, val) in enumerate(zip(b1, pr_aucs)):
        # 0.2905 -> 0,291 (standart yuvarlama)
        val_str = fmt_tr(val + 1e-9, 3)
        ax.text(
            rect.get_x() + rect.get_width() / 2 - (0.04 if idx == 3 else 0.0),
            val + 0.015,
            val_str,
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
    for idx, (rect, val) in enumerate(zip(b2, f1s)):
        if idx == 3:
            ax.annotate(
                "0,000\n(Kaçırdı)",
                xy=(rect.get_x() + rect.get_width() / 2, 0.01),
                xytext=(rect.get_x() + rect.get_width() / 2 + 0.02, 0.20),
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=C_CRIMSON,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.9),
            )
        else:
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                val + 0.015,
                fmt_tr(val + 1e-9, 3),
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Test edilen arıza bloğu (LOFO)")
    ax.set_ylabel("Skor")
    ax.set_ylim(0.0, 0.72)
    ax.yaxis.set_major_formatter(tr_tick_formatter(1))
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.17),
        ncol=2,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.0,
    )

    _save_pdf(fig, "fig_metropt_xgb_lofo")


# ============================================================================
# 3. NASA C-MAPSS FD001 — Tahmin vs. Gerçek RUL (1x3 sade saçılım)
# ============================================================================
def _infer_cmapss_predictions() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Kayıtlı C-MAPSS modellerini yalıtılmış alt süreçlerde yalnızca çıkarım için çalıştırır."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        xgb_out = tmp / "xgb.npz"
        deep_out = tmp / "deep.npz"

        xgb_code = f"""
import json, sys
from pathlib import Path
import joblib, numpy as np
sys.path.insert(0, {str(SRC_DIR)!r})
from pdm.cmapss import load_cmapss_fd001, build_sequences, sequences_to_tabular
meta = json.loads(Path({str(MODELS_DIR / 'cmapss' / 'cmapss_meta.json')!r}).read_text())
_, test_df, y_true = load_cmapss_fd001()
scaler = joblib.load({str(MODELS_DIR / 'cmapss' / 'minmax_scaler.joblib')!r})
kept = meta['kept_sensors']
test_df = test_df.copy()
test_df[kept] = scaler.transform(test_df[kept])
X_te_seq, _, _ = build_sequences(test_df, kept, window_size=meta['window_size'], include_target=False, last_window_only=True)
X_te_tab, _ = sequences_to_tabular(X_te_seq, kept)
xgb_reg = joblib.load({str(MODELS_DIR / 'cmapss' / 'xgboost_rul.joblib')!r})
p_xgb = np.clip(xgb_reg.predict(X_te_tab), 0.0, None)
np.savez({str(xgb_out)!r}, y_true=y_true, xgboost=p_xgb)
"""
        deep_code = f"""
import json, sys
from pathlib import Path
import joblib, numpy as np, torch
from torch import nn
sys.path.insert(0, {str(SRC_DIR)!r})
from pdm.cmapss import load_cmapss_fd001, build_sequences
meta = json.loads(Path({str(MODELS_DIR / 'cmapss' / 'cmapss_meta.json')!r}).read_text())
_, test_df, y_true = load_cmapss_fd001()
scaler = joblib.load({str(MODELS_DIR / 'cmapss' / 'minmax_scaler.joblib')!r})
kept = meta['kept_sensors']
test_df = test_df.copy()
test_df[kept] = scaler.transform(test_df[kept])
X_te_seq, _, _ = build_sequences(test_df, kept, window_size=meta['window_size'], include_target=False, last_window_only=True)

class RULLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden_dim*2, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(torch.cat([out[:, -1, :], out.mean(dim=1)], dim=1)).squeeze(-1)

class RULCNN1D(nn.Module):
    def __init__(self, input_dim, dropout=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.temporal_pool = nn.AvgPool1d(kernel_size=3, stride=3)
        self.head = nn.Sequential(nn.Linear(64*5 + 64, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))
    def forward(self, x):
        h = self.conv(x.transpose(1, 2))
        return self.head(torch.cat([self.temporal_pool(h).flatten(1), h[:, :, -1]], dim=1)).squeeze(-1)

ck_l = torch.load({str(MODELS_DIR / 'cmapss' / 'lstm_rul.pt')!r}, map_location='cpu', weights_only=True)
m_l = RULLSTM(ck_l['input_dim'], ck_l['hidden_dim'], ck_l['num_layers']); m_l.load_state_dict(ck_l['state_dict']); m_l.eval()
ck_c = torch.load({str(MODELS_DIR / 'cmapss' / 'cnn1d_rul.pt')!r}, map_location='cpu', weights_only=True)
m_c = RULCNN1D(ck_c['input_dim']); m_c.load_state_dict(ck_c['state_dict']); m_c.eval()
with torch.no_grad():
    p_l = np.clip(m_l(torch.from_numpy(X_te_seq)).numpy(), 0.0, None)
    p_c = np.clip(m_c(torch.from_numpy(X_te_seq)).numpy(), 0.0, None)
np.savez({str(deep_out)!r}, lstm=p_l, cnn1d=p_c)
"""
        subprocess.run([sys.executable, "-c", xgb_code], check=True)
        subprocess.run([sys.executable, "-c", deep_code], check=True)
        d_x = np.load(xgb_out)
        d_d = np.load(deep_out)
        return d_x["y_true"], {
            "xgboost": d_x["xgboost"],
            "lstm": d_d["lstm"],
            "cnn1d": d_d["cnn1d"],
        }


def make_cmapss_scatter() -> None:
    metrics = json.loads((RESULTS_DIR / "metrics_cmapss.json").read_text(encoding="utf-8"))["models"]
    y_true, preds = _infer_cmapss_predictions()

    specs = [
        ("xgboost", "XGBoost (98 özn.)", C_BLUE),
        ("lstm", "LSTM (2 katman)", C_GREEN),
        ("cnn1d", "1D-CNN", C_VERM),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.38), sharey=True)
    max_val = 150.0
    ticks = [0, 30, 60, 90, 120, 150]

    for idx, (key, label, col) in enumerate(specs):
        ax = axes[idx]
        m = metrics[key]["test"]
        ax.scatter(
            y_true,
            preds[key],
            s=16,
            alpha=0.80,
            color=col,
            edgecolors="white",
            linewidths=0.35,
            zorder=3,
        )
        ax.plot([0, max_val], [0, max_val], ls="--", color=C_DARK, lw=1.0, alpha=0.75, label="İdeal (y = x)")
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(label, pad=4)
        ax.set_xlabel("Gerçek RUL (döngü)")
        if idx == 0:
            ax.set_ylabel("Tahmin edilen RUL (döngü)")

        info = f"RMSE: {fmt_tr(m['rmse'], 2)}\nNASA: {fmt_tr(m['nasa_score'], 1)}"
        ax.text(
            0.05,
            0.94,
            info,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        )
        if idx == 2:
            ax.legend(loc="lower right", frameon=True)

    fig.subplots_adjust(wspace=0.14)
    _save_pdf(fig, "fig_cmapss_pred_vs_true")


# ============================================================================
# 4. Deney E2 — Bozulmuş Ağda Gecikme ve <=1 sn SLA (1x3 sadeleştirilmiş)
# ============================================================================
def make_e2_netem() -> None:
    from matplotlib.ticker import FixedLocator, NullFormatter

    df = pd.read_csv(RESULTS_NET_DIR / "e2_netem_degraded_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.55))

    # Panel (a) 50 ms ve Panel (b) 200 ms: p50 (düz) + p95 (kesikli)
    for idx, (delay_ms, title) in enumerate([(50, "(a) Gecikme: 50±5 ms"), (200, "(b) Gecikme: 200±20 ms")]):
        ax = axes[idx]
        sub = df[df["delay_ms"] == delay_ms]
        for qos in [0, 1, 2]:
            qsub = sub[sub["qos"] == qos].sort_values("loss_pct")
            ax.plot(
                qsub["loss_pct"],
                qsub["latency_p50_ms_mean"],
                marker="o",
                color=QOS_COLORS[qos],
                lw=1.6,
                label=f"QoS {qos} (p50)",
            )
            ax.plot(
                qsub["loss_pct"],
                qsub["latency_p95_ms_mean"],
                marker="^",
                ls="--",
                color=QOS_COLORS[qos],
                alpha=0.72,
                lw=1.1,
                markersize=3.8,
                label=f"QoS {qos} (p95)",
            )
        ax.axhline(1000.0, color=C_DARK, ls=":", lw=0.95, alpha=0.85)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel("Paket kaybı (%)")
        ax.set_title(title, pad=4)
        if idx == 0:
            ax.set_ylabel("Uçtan uca gecikme (ms)")
            ax.set_ylim(55, 2000)
            ax.yaxis.set_major_locator(FixedLocator([100, 300, 1000]))
            ax.yaxis.set_major_formatter(tr_tick_formatter(0))
            ax.text(0.4, 1120.0, "1 sn SLA", fontsize=8.0, color=C_DARK)
        else:
            ax.set_ylim(240, 4200)
            ax.yaxis.set_major_locator(FixedLocator([300, 1000, 3000]))
            ax.yaxis.set_major_formatter(tr_tick_formatter(0))
            ax.text(0.4, 800.0, "1 sn SLA", fontsize=8.0, color=C_DARK)

    # Panel (c): 200 ms <=1 sn SLA teslim oranı (%)
    ax_c = axes[2]
    sub200 = df[df["delay_ms"] == 200]
    for qos, mk in [(0, "o"), (1, "s"), (2, "D")]:
        qsub = sub200[sub200["qos"] == qos].sort_values("loss_pct")
        ax_c.plot(
            qsub["loss_pct"],
            qsub["sla_1s_delivery_ratio_mean"] * 100.0,
            marker=mk,
            color=QOS_COLORS[qos],
            lw=1.7,
            label=f"QoS {qos}",
        )
    ax_c.annotate(
        "%92,5",
        xy=(20, 92.5),
        xytext=(15.0, 99.0),
        fontsize=8.0,
        fontweight="bold",
        color="#A66A00",
    )
    ax_c.annotate(
        "%85,8",
        xy=(20, 85.8),
        xytext=(13.8, 72.0),
        fontsize=8.0,
        fontweight="bold",
        color=C_BLUE,
    )
    ax_c.annotate(
        "%9,2",
        xy=(20, 9.2),
        xytext=(15.0, 18.0),
        fontsize=8.0,
        fontweight="bold",
        color=C_VERM,
    )
    ax_c.set_xticks([0, 5, 10, 15, 20])
    ax_c.set_ylim(-4, 110)
    ax_c.set_xlabel("Paket kaybı (%)")
    ax_c.set_ylabel("≤1 sn SLA oranı (%)")
    ax_c.set_title("(c) SLA oranı (200±20 ms)", pad=4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=6,
        frameon=False,
        handlelength=1.8,
        columnspacing=0.95,
    )
    fig.subplots_adjust(wspace=0.38)
    _save_pdf(fig, "fig_e2_netem")


# ============================================================================
# 5. Deney E3 (Bölüm 1/2) — Teslim Oranı ve Denetimsiz Model Uyarı Ofseti
# ============================================================================
def make_e3_delivery_offset() -> None:
    df = pd.read_csv(RESULTS_NET_DIR / "e3_loss_prediction_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.45))

    # Sol panel: Satır teslimi ve geçerli pencere oranı (en fazla 2 çizgi stili; renk = QoS)
    ax0 = axes[0]
    for qos in [0, 1]:
        sub = df[(df["qos"] == qos) & (df["model"] == "isolation_forest")].sort_values("outage_pct")
        ax0.plot(
            sub["outage_pct"],
            sub["row_delivery_ratio"] * 100.0,
            marker="o",
            ls="-",
            color=QOS_COLORS[qos],
            lw=1.7,
            label=f"QoS {qos} — satır",
        )
        ax0.plot(
            sub["outage_pct"],
            sub["window_survival_ratio"] * 100.0,
            marker="s",
            ls="--",
            color=QOS_COLORS[qos],
            alpha=0.78,
            lw=1.4,
            label=f"QoS {qos} — pencere",
        )

    sub_q0 = df[(df["qos"] == 0) & (df["model"] == "isolation_forest")].sort_values("outage_pct")
    offsets = {1: (6, -18), 5: (-6, -16), 10: (-6, -16), 20: (-14, -15)}
    for _, row in sub_q0.iterrows():
        pct = int(row["outage_pct"])
        if pct == 0:
            continue
        val = float(row["row_delivery_ratio"]) * 100.0
        dx, dy = offsets[pct]
        ax0.annotate(
            f"%{fmt_tr(val, 1)}",
            xy=(pct, val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color=QOS_COLORS[0],
        )

    ax0.set_xticks([0, 5, 10, 20])
    ax0.set_xlim(-1.0, 21.8)
    ax0.set_ylim(64, 105)
    ax0.set_xlabel("Planlı kesinti oranı (%)")
    ax0.set_ylabel("Oran (%)")
    ax0.set_title("(a) Veri ve pencere teslimi", pad=34)
    ax0.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=2,
        frameon=False,
        handlelength=1.6,
        columnspacing=0.9,
    )

    # Sağ panel: Denetimsiz modeller (IF ve AE) gerçek-zamanlı uyarı ofseti
    # Sadeleştirilmiş 4 seri, en fazla 2 çizgi stili (düz = IF, kesikli = AE); renk = QoS
    ax1 = axes[1]
    ax1.axhline(0, color=C_GRAY, lw=0.9, ls="-", alpha=0.65, zorder=1)
    ax1.text(0.3, -1.6, "Arıza #3 (t = 0)", fontsize=8.0, color=C_DARK)

    series_specs = [
        ("isolation_forest", 0, "-", "o", "IF — QoS 0"),
        ("isolation_forest", 1, "-", "o", "IF — QoS 1"),
        ("autoencoder", 0, "--", "s", "AE — QoS 0"),
        ("autoencoder", 1, "--", "s", "AE — QoS 1"),
    ]
    for model, qos, ls, mk, lbl in series_specs:
        sub = df[(df["qos"] == qos) & (df["model"] == model)].sort_values("outage_pct")
        ax1.plot(
            sub["outage_pct"],
            sub["realtime_offset_before_start_min"],
            ls=ls,
            marker=mk,
            color=QOS_COLORS[qos],
            lw=1.7 if ls == "-" else 1.5,
            markersize=4.4,
            label=lbl,
            zorder=3 if qos == 1 else 2,
        )

    ax1.annotate(
        "−9,03 dk",
        xy=(20, -9.03),
        xytext=(-46, -2),
        textcoords="offset points",
        fontsize=8.0,
        fontweight="bold",
        color=QOS_COLORS[0],
    )
    ax1.annotate(
        "+0,76 / +0,73",
        xy=(20, 0.76),
        xytext=(-58, -17),
        textcoords="offset points",
        fontsize=8.0,
        fontweight="bold",
        color="#A66A00",
    )

    ax1.set_xticks([0, 5, 10, 20])
    ax1.set_xlim(-1.0, 21.8)
    ax1.set_ylim(-10.8, 8.0)
    ax1.yaxis.set_major_formatter(tr_tick_formatter(0))
    ax1.set_xlabel("Planlı kesinti oranı (%)")
    ax1.set_ylabel("Gerçek-zamanlı ofset (veri-dk)")
    ax1.set_title("(b) Gerçek-zamanlı uyarı ofseti", pad=34)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=2,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.0,
        fontsize=8.0,
    )

    fig.subplots_adjust(wspace=0.28)
    _save_pdf(fig, "fig_e3_delivery_offset")


# ============================================================================
# 6. Deney E3 (Bölüm 2/2) — QoS 1 Çevrimdışı Kuyruk Alım-Zamanı Gecikmesi
# ============================================================================
def make_e3_queue_delay() -> None:
    df = pd.read_csv(RESULTS_NET_DIR / "e3_loss_prediction_summary.csv")
    pcts = [0, 1, 5, 10, 20]
    bx = np.arange(len(pcts))
    bw = 0.25

    q1_if = df[(df["qos"] == 1) & (df["model"] == "isolation_forest")].set_index("outage_pct").reindex(pcts)
    q1_xgb = df[(df["qos"] == 1) & (df["model"] == "xgboost")].set_index("outage_pct").reindex(pcts)

    v_if = q1_if["first_alarm_delay_data_min"].fillna(0.0).to_numpy()
    v_xgb = q1_xgb["alarm_delay_p95_data_min"].fillna(0.0).to_numpy()
    v_row = q1_if["row_delay_max_data_min"].fillna(0.0).to_numpy()

    fig, ax = plt.subplots(figsize=(COL_W, 2.15))
    ax.bar(bx - bw, v_if, width=bw, color=C_TEAL, label="IF ilk alarm")
    ax.bar(bx, v_xgb, width=bw, color=C_PURPLE, label="XGBoost p95")
    ax.bar(bx + bw, v_row, width=bw, color=C_SLATE, label="Maks. satır")

    for i in range(len(pcts)):
        if v_if[i] >= 0.5:
            ax.text(i - bw, v_if[i] + 0.25, fmt_tr(v_if[i], 1), ha="center", va="bottom", fontsize=8.0)
        if v_row[i] >= 1.0:
            ax.text(i + bw, v_row[i] + 0.25, fmt_tr(v_row[i], 1), ha="center", va="bottom", fontsize=8.0)

    ax.set_xticks(bx)
    ax.set_xticklabels([f"%{p}" for p in pcts])
    ax.set_xlabel("Planlı kesinti oranı")
    ax.set_ylabel("Alım-zamanı gecikmesi (veri-dk)")
    ax.set_ylim(0, 12.6)
    ax.yaxis.set_major_formatter(tr_tick_formatter(0))
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=3,
        frameon=False,
        handlelength=1.1,
        columnspacing=0.7,
    )

    _save_pdf(fig, "fig_e3_queue_delay")


# ============================================================================
# 7. Deney E4 — Bulut vs. Uç vs. Uç+ Bant Genişliği (Tek Sütun)
# ============================================================================
def make_e4_bandwidth() -> None:
    df = pd.read_csv(RESULTS_NET_DIR / "e4_edge_vs_cloud_summary.csv")
    sub = df[df["qos"] == 1].set_index("architecture").reindex(["cloud", "edge", "edge_plus"])

    labels = ["Bulut\n(Ham)", "Uç\n(Öznitelik)", "Uç+\n(Model.*)"]
    x = np.arange(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(COL_W, 2.18))
    ax.bar(x - w / 2, sub["mqtt_kb_per_day"], width=w, color=C_TEAL, label="MQTT yükü")
    ax.bar(x + w / 2, sub["wire_kb_per_day"], width=w, color=C_NAVY, label="Toplam tel (L2–L4)")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Günlük trafik (KB/gün, log)")
    ax.set_ylim(2.0, 4.8e4)

    for i, arch in enumerate(["cloud", "edge", "edge_plus"]):
        w_kb = float(sub.loc[arch, "wire_kb_per_day"])
        sav = float(sub.loc[arch, "wire_saving_vs_cloud_pct"])
        gb_mo = float(sub.loc[arch, "fleet_100_wire_gb_per_month"])
        if arch == "cloud":
            txt = f"{fmt_tr(w_kb, 0)} KB\n({fmt_tr(gb_mo, 2)} GB/ay)"
        else:
            dec = 1 if sav < 99 else 2
            gb_dec = 2 if gb_mo >= 1 else 3
            txt = f"−%{fmt_tr(sav, dec)}\n({fmt_tr(gb_mo, gb_dec)} GB/ay)"
        ax.text(
            i + 0.04,
            w_kb * 1.25,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=C_DARK,
        )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=2,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.9,
    )
    _save_pdf(fig, "fig_e4_bandwidth")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_rcparams()
    make_metropt_if()
    make_metropt_xgb_lofo()
    make_cmapss_scatter()
    make_e2_netem()
    make_e3_delivery_offset()
    make_e3_queue_delay()
    make_e4_bandwidth()


if __name__ == "__main__":
    main()
