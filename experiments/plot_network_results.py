"""P3 ağ deneyleri (E1–E5) sonuçlarından Türkçe eksenli, yayın kalitesinde PNG grafikler üretir.

Çıktılar (`results/figures/network/`):
- `e1_qos_latency_throughput.png`
- `e2_netem_latency_delivery.png`
- `e3_loss_ml_impact.png` (Ana E3: bağlantı kesintisi senaryosu)
- `e3b_buffer_constrained_impact.png` (E3-B: kaynak kısıtlı cihaz tampon senaryosu)
- `e4_edge_vs_cloud_bandwidth.png`
- `e5_tls_overhead.png`
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_NET_DIR = PROJECT_ROOT / "results" / "network"
FIGURES_NET_DIR = PROJECT_ROOT / "results" / "figures" / "network"

# Renk körlüğüne duyarlı, temiz yayın paleti
QOS_COLORS = {0: "#1f77b4", 1: "#ff7f0e", 2: "#d62728"}
QOS_LABELS = {0: "QoS 0 (En fazla 1 kez)", 1: "QoS 1 (En az 1 kez)", 2: "QoS 2 (Tam 1 kez)"}
MODEL_COLORS = {
    "isolation_forest": "#1f77b4",
    "autoencoder": "#2ca02c",
    "xgboost": "#9467bd",
}
MODEL_LABELS = {
    "isolation_forest": "Isolation Forest",
    "autoencoder": "Autoencoder",
    "xgboost": "XGBoost",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "legend.fontsize": 9,
            "figure.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def plot_e1() -> None:
    """E1 — Temiz ağda QoS 0/1/2 gecikme, throughput ve tel baytı grafiği."""
    path = RESULTS_NET_DIR / "e1_qos_clean_summary.csv"
    if not path.exists():
        print(f"[plot] Atlandı (yok): {path}")
        return

    df = pd.read_csv(path)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    fig.suptitle("Deney E1 — Temiz Ağda MQTT QoS 0 / 1 / 2 Karşılaştırması", fontsize=13, fontweight="bold")

    rates = sorted(df["target_rate_msg_s"].unique())
    x = np.arange(len(rates))
    width = 0.25

    # (0,0) Ham satır gecikme (p50 dolu, p99 şeffaf/hat)
    # (0,1) Öznitelik mesajı gecikme
    for col_idx, (mtype, title) in enumerate(
        [("raw", "Ham Sensör Satırı (~304 B) — Gecikme"), ("feature", "Pencere Özniteliği (~1153 B) — Gecikme")]
    ):
        ax = axes[0, col_idx]
        sub = df[df["msg_type"] == mtype]
        for qi, qos in enumerate([0, 1, 2]):
            qsub = sub[sub["qos"] == qos].set_index("target_rate_msg_s").reindex(rates)
            p50 = qsub["latency_p50_ms_mean"].to_numpy()
            p99 = qsub["latency_p99_ms_mean"].to_numpy()
            p50_std = qsub["latency_p50_ms_std"].fillna(0).to_numpy()
            pos = x + (qi - 1) * width
            ax.bar(pos, p50, width=width * 0.9, color=QOS_COLORS[qos], alpha=0.88,
                   yerr=p50_std, capsize=3, label=f"QoS {qos} (p50)")
            ax.scatter(pos, p99, marker="^", s=45, color=QOS_COLORS[qos], edgecolors="black",
                       linewidths=0.6, zorder=5, label=f"QoS {qos} (p99)" if col_idx == 1 else None)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r} msg/s" for r in rates])
        ax.set_ylabel("Uçtan Uca Gecikme (ms)")
        ax.set_title(title)
        ax.set_yscale("log")
        ax.set_ylim(0.22, 10.5)
        ax.legend(ncol=2, loc="upper left", frameon=True, fontsize=8)

    # (1,0) Elde edilen teslim throughput'u (Ham ve Öznitelik, 1000 msg/s vurgulu)
    ax = axes[1, 0]
    for mtype, ls, mk in [("raw", "-", "o"), ("feature", "--", "s")]:
        sub = df[df["msg_type"] == mtype]
        m_tr = "Ham" if mtype == "raw" else "Öznitelik"
        for qos in [0, 1, 2]:
            qsub = sub[sub["qos"] == qos].set_index("target_rate_msg_s").reindex(rates)
            ax.plot(
                rates,
                qsub["sub_throughput_msg_s_mean"],
                linestyle=ls,
                marker=mk,
                color=QOS_COLORS[qos],
                linewidth=1.8,
                label=f"{m_tr} QoS {qos}",
            )
    ax.plot(rates, rates, linestyle=":", color="black", linewidth=1.2, label="İdeal (y = x)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Hedef Yayın Hızı (msg/s)")
    ax.set_ylabel("Teslim Edilen Throughput (msg/s)")
    ax.set_title("Hedef Hız vs Gerçekleşen Throughput")
    ax.legend(ncol=2, loc="upper left", fontsize=8)

    # (1,1) Mesaj başına tel baytı (100 msg/s referansında TX ve toplam karşılaştırma)
    ax = axes[1, 1]
    ref_rate = 100 if 100 in rates else rates[0]
    sub_ref = df[df["target_rate_msg_s"] == ref_rate]
    cats = ["Ham\nQoS 0", "Ham\nQoS 1", "Ham\nQoS 2", "Öznitelik\nQoS 0", "Öznitelik\nQoS 1", "Öznitelik\nQoS 2"]
    payload_vals = []
    tx_vals = []
    tot_vals = []
    for mtype in ["raw", "feature"]:
        for qos in [0, 1, 2]:
            row = sub_ref[(sub_ref["msg_type"] == mtype) & (sub_ref["qos"] == qos)]
            if len(row) > 0:
                payload_vals.append(float(row["payload_bytes_per_msg_mean"].iloc[0]))
                tx_vals.append(float(row["wire_tx_bytes_per_msg_mean"].iloc[0]))
                tot_vals.append(float(row["wire_total_bytes_per_msg_mean"].iloc[0]))
            else:
                payload_vals.append(0.0)
                tx_vals.append(0.0)
                tot_vals.append(0.0)

    bx = np.arange(len(cats))
    bw = 0.26
    ax.bar(bx - bw, payload_vals, width=bw, color="#7f7f7f", label="JSON Yük (Payload)")
    ax.bar(bx, tx_vals, width=bw, color="#1f77b4", label="Tel TX (Pub->Broker+ACK)")
    ax.bar(bx + bw, tot_vals, width=bw, color="#ff7f0e", label="Tel Toplam (TX+RX)")
    ax.set_xticks(bx)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Bayt / Mesaj (B)")
    ax.set_title(f"Mesaj Başına Protokol ve Tel Yükü ({ref_rate} msg/s)")
    ax.legend(loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIGURES_NET_DIR / "e1_qos_latency_throughput.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] Yazıldı -> {out}")


def plot_e2() -> None:
    """E2 — Netem paket kaybı ve gecikme altında teslim oranı ve gecikme grafiği."""
    path = RESULTS_NET_DIR / "e2_netem_degraded_summary.csv"
    if not path.exists():
        print(f"[plot] Atlandı (yok): {path}")
        return

    df = pd.read_csv(path)
    delays = sorted(df["delay_ms"].unique())
    n_cols = len(delays)

    fig, axes = plt.subplots(2, n_cols, figsize=(4.8 * n_cols, 8.2), sharex=True)
    if n_cols == 1:
        axes = axes.reshape(2, 1)
    fig.suptitle(
        "Deney E2 — Bozulmuş Ağda (tc netem) MQTT QoS 0 / 1 / 2 Gecikme ve Teslim Oranı",
        fontsize=13,
        fontweight="bold",
    )

    for ci, delay_ms in enumerate(delays):
        sub = df[df["delay_ms"] == delay_ms]
        jitter = int(sub["jitter_ms"].iloc[0]) if len(sub) > 0 else 0
        title_suffix = f"{delay_ms} ms (±{jitter} ms)" if jitter > 0 else f"{delay_ms} ms"

        # Üst satır: p50 (düz çizgi) ve p95 (kesikli) gecikme
        ax_top = axes[0, ci]
        for qos in [0, 1, 2]:
            qsub = sub[sub["qos"] == qos].sort_values("loss_pct")
            ax_top.plot(
                qsub["loss_pct"],
                qsub["latency_p50_ms_mean"],
                marker="o",
                color=QOS_COLORS[qos],
                linewidth=2.0,
                label=f"QoS {qos} (p50)",
            )
            ax_top.plot(
                qsub["loss_pct"],
                qsub["latency_p95_ms_mean"],
                marker="^",
                linestyle="--",
                color=QOS_COLORS[qos],
                alpha=0.7,
                linewidth=1.3,
                label=f"QoS {qos} (p95)",
            )
        ax_top.set_title(f"Ağ Gecikmesi: {title_suffix}")
        ax_top.set_yscale("log")
        if ci == 0:
            ax_top.set_ylabel("Uçtan Uca Gecikme (ms, log)")
        if ci == n_cols - 1:
            ax_top.set_ylim(220, 6500)
            ax_top.legend(loc="upper left", fontsize=8, ncol=2, frameon=True)

        # Alt satır: Teslim oranı (%) ve <=1 sn SLA teslim oranı (%)
        ax_bot = axes[1, ci]
        for qos in [0, 1, 2]:
            qsub = sub[sub["qos"] == qos].sort_values("loss_pct")
            ax_bot.plot(
                qsub["loss_pct"],
                qsub["delivery_ratio_mean"] * 100.0,
                marker="o",
                color=QOS_COLORS[qos],
                linewidth=2.0,
                label=f"QoS {qos} (Toplam)",
            )
            ax_bot.plot(
                qsub["loss_pct"],
                qsub["sla_1s_delivery_ratio_mean"] * 100.0,
                marker="x",
                linestyle=":",
                color=QOS_COLORS[qos],
                linewidth=1.5,
                alpha=0.85,
                label=f"QoS {qos} (≤1 sn SLA)",
            )
        ax_bot.set_ylim(-5, 110)
        ax_bot.set_xlabel("Netem Paket Kaybı (%)")
        if ci == 0:
            ax_bot.set_ylabel("Teslim Oranı (%)")
        if ci == n_cols - 1:
            ax_bot.legend(loc="center right", fontsize=8, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGURES_NET_DIR / "e2_netem_latency_delivery.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] Yazıldı -> {out}")


def plot_e3() -> None:
    """Ana E3 — Bağlantı kesintilerinin (tünel/hücresel kopma) MetroPT-3 tahminine etkisi."""
    path = RESULTS_NET_DIR / "e3_loss_prediction_summary.csv"
    if not path.exists():
        print(f"[plot] Atlandı (yok): {path}")
        return

    df = pd.read_csv(path)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    fig.suptitle(
        "Deney E3 — Bağlantı Kesintilerinin (Tünel/Hücresel Kopma) MetroPT-3 Arıza #3 Tahminine Etkisi\n"
        "(12 saatlik dilim, 60× zaman sıkıştırma, gerçek MQTT keepalive=2 sn & otomatik yeniden bağlanma, seed=42)",
        fontsize=12.0,
        fontweight="bold",
    )

    # (0,0) Satır teslim oranı, pencere hayatta kalma oranı ve gerçek kopma sayıları
    ax0 = axes[0, 0]
    for qos, ls in [(0, "-"), (1, "--")]:
        sub = df[(df["qos"] == qos) & (df["model"] == "isolation_forest")].sort_values("outage_pct")
        ax0.plot(
            sub["outage_pct"],
            sub["row_delivery_ratio"] * 100.0,
            marker="o",
            linestyle=ls,
            color=QOS_COLORS[qos],
            linewidth=2.2,
            label=f"QoS {qos} — Ham Satır Teslimi",
        )
        ax0.plot(
            sub["outage_pct"],
            sub["window_survival_ratio"] * 100.0,
            marker="s",
            linestyle=":" if qos == 0 else "-.",
            color=QOS_COLORS[qos],
            alpha=0.82,
            linewidth=1.8,
            label=f"QoS {qos} — Geçerli Pencere (≥30 örnek)",
        )
    sub_q0 = df[(df["qos"] == 0) & (df["model"] == "isolation_forest")].sort_values("outage_pct")
    for _, row in sub_q0.iterrows():
        pct = float(row["outage_pct"])
        val = float(row["row_delivery_ratio"]) * 100.0
        disc = int(row["disconnect_episodes"])
        if pct > 0:
            ax0.annotate(
                f"%{val:.1f}\n({disc} kopma)",
                xy=(pct, val),
                xytext=(0, -24 if pct != 1 else -26),
                textcoords="offset points",
                ha="center",
                fontsize=7.8,
                color="#124a73",
                fontweight="bold",
            )
    ax0.set_xlabel("Planlı Kesinti Oranı (%)")
    ax0.set_ylabel("Oran (%)")
    ax0.set_xlim(-1.0, 22.0)
    ax0.set_ylim(60, 106)
    ax0.set_xticks([0, 1, 5, 10, 20])
    ax0.set_title("Veri Teslimi, Geçerli Pencere ve Keepalive Kopmaları")
    ax0.legend(loc="lower left", fontsize=8.2, frameon=True)

    # (0,1) Denetimsiz modeller (IF & AE): Veri zamanı vs Gerçek zaman (alım anı) erken uyarı
    ax1 = axes[0, 1]
    ax1.axhline(0, color="black", linewidth=1.2, linestyle="--", label="Arıza #3 Başlangıcı (t=0)")
    for model, mk in [("isolation_forest", "o"), ("autoencoder", "s")]:
        col = MODEL_COLORS[model]
        lbl = MODEL_LABELS[model]
        s0 = df[(df["qos"] == 0) & (df["model"] == model)].sort_values("outage_pct")
        s1 = df[(df["qos"] == 1) & (df["model"] == model)].sort_values("outage_pct")
        ax1.plot(
            s0["outage_pct"],
            s0["realtime_offset_before_start_min"],
            linestyle="-",
            marker=mk,
            color=col,
            linewidth=2.2,
            label=f"{lbl} — QoS 0 (gerçek zaman)",
        )
        ax1.plot(
            s1["outage_pct"],
            s1["offset_before_start_min"],
            linestyle=":",
            marker="^",
            color=col,
            alpha=0.55,
            linewidth=1.5,
            label=f"{lbl} — QoS 1 (veri zamanı)",
        )
        ax1.plot(
            s1["outage_pct"],
            s1["realtime_offset_before_start_min"],
            linestyle="--",
            marker="D",
            color=col,
            linewidth=2.0,
            alpha=0.9,
            label=f"{lbl} — QoS 1 (gerçek zaman)",
        )
    ax1.set_xlabel("Planlı Kesinti Oranı (%)")
    ax1.set_ylabel("Arıza Başlangıcına Göre Uyarı Ofseti (veri-dk)\n(+: Erken Uyarı / -: Arıza Sonrası Geç)")
    ax1.set_xticks([0, 1, 5, 10, 20])
    ax1.set_ylim(-11.5, 8.5)
    ax1.set_title("Denetimsiz Modeller: Veri Zamanı vs Gerçek Zamanlı Uyarı")
    ax1.legend(loc="lower left", fontsize=7.4, ncol=1, frameon=True)

    # (1,0) Denetimli model (XGBoost): Erken uyarı süresi ve tüm-arıza F1 skoru
    ax2 = axes[1, 0]
    ax2_r = ax2.twinx()
    s0_x = df[(df["qos"] == 0) & (df["model"] == "xgboost")].sort_values("outage_pct")
    s1_x = df[(df["qos"] == 1) & (df["model"] == "xgboost")].sort_values("outage_pct")
    l1 = ax2.plot(
        s0_x["outage_pct"],
        s0_x["realtime_offset_before_start_min"],
        linestyle="-",
        marker="o",
        color=QOS_COLORS[0],
        linewidth=2.2,
        label="QoS 0 — Erken Uyarı (dk)",
    )
    l2 = ax2.plot(
        s1_x["outage_pct"],
        s1_x["realtime_offset_before_start_min"],
        linestyle="--",
        marker="^",
        color=QOS_COLORS[1],
        linewidth=2.2,
        label="QoS 1 — Erken Uyarı (gerçek zaman, dk)",
    )
    l3 = ax2_r.plot(
        s0_x["outage_pct"],
        s0_x["f1_all_fault"],
        linestyle=":",
        marker="s",
        color="#2ca02c",
        linewidth=2.0,
        label="QoS 0 — Pencere F1 (sağ eksen)",
    )
    l4 = ax2_r.plot(
        s1_x["outage_pct"],
        s1_x["f1_all_fault"],
        linestyle="-.",
        marker="D",
        color="#9467bd",
        linewidth=1.8,
        label="QoS 1 — Pencere F1 (sağ eksen)",
    )
    ax2.set_xlabel("Planlı Kesinti Oranı (%)")
    ax2.set_ylabel("XGBoost Erken Uyarı Ofseti (veri-dk)")
    ax2_r.set_ylabel("Tüm-Arıza Pencere F1 Skoru")
    ax2.set_xticks([0, 1, 5, 10, 20])
    ax2.set_ylim(98, 123)
    ax2_r.set_ylim(0.76, 0.94)
    ax2_r.grid(False)
    ax2.set_title("XGBoost: Kesinti Oranına Göre Erken Uyarı ve F1 Skoru")
    lines = l1 + l2 + l3 + l4
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=7.8, frameon=True)

    # (1,1) QoS 1 gecikmeli teslimin gerçek zamanlı alarm süresine etkisi (veri-dk)
    ax3 = axes[1, 1]
    pcts = [0, 1, 5, 10, 20]
    bx = np.arange(len(pcts))
    bw = 0.21
    q1_if = df[(df["qos"] == 1) & (df["model"] == "isolation_forest")].set_index("outage_pct").reindex(pcts)
    q1_ae = df[(df["qos"] == 1) & (df["model"] == "autoencoder")].set_index("outage_pct").reindex(pcts)
    q1_xgb = df[(df["qos"] == 1) & (df["model"] == "xgboost")].set_index("outage_pct").reindex(pcts)

    ax3.bar(
        bx - 1.5 * bw,
        q1_if["first_alarm_delay_data_min"].fillna(0),
        width=bw,
        color="#1f77b4",
        label="IF — İlk Alarm Gecikmesi",
    )
    ax3.bar(
        bx - 0.5 * bw,
        q1_xgb["alarm_delay_p95_data_min"].fillna(0),
        width=bw,
        color="#9467bd",
        label="XGBoost — Alarm p95 Gecikmesi",
    )
    ax3.bar(
        bx + 0.5 * bw,
        q1_xgb["alarm_delay_max_data_min"].fillna(0),
        width=bw,
        color="#ff7f0e",
        label="XGBoost — Maks. Alarm Gecikmesi",
    )
    ax3.bar(
        bx + 1.5 * bw,
        q1_if["row_delay_max_data_min"].fillna(0),
        width=bw,
        color="#d62728",
        alpha=0.85,
        label="QoS 1 — Maks. Satır Teslim Gecikmesi",
    )
    for i, pct in enumerate(pcts):
        v_if = float(q1_if.loc[pct, "first_alarm_delay_data_min"])
        v_max = float(q1_if.loc[pct, "row_delay_max_data_min"])
        if v_if >= 0.5:
            ax3.text(i - 1.5 * bw, v_if + 0.2, f"{v_if:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        if v_max >= 1.0:
            ax3.text(i + 1.5 * bw, v_max + 0.2, f"{v_max:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax3.set_xticks(bx)
    ax3.set_xticklabels([f"%{p}" for p in pcts])
    ax3.set_xlabel("Planlı Kesinti Oranı (%)")
    ax3.set_ylabel("Gerçek Zamanlı Gecikme (eşdeğer veri-dk)")
    ax3.set_ylim(0, 12.8)
    ax3.set_title("QoS 1 Çevrimdışı Kuyruk: Alım Zamanı Alarm Gecikmesi")
    ax3.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_NET_DIR / "e3_loss_ml_impact.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] Yazıldı -> {out}")


def plot_e3b() -> None:
    """E3-B — Kaynak kısıtlı cihaz (32 mesaj tampon) + hızlandırılmış oynatma (~1400×)."""
    path = RESULTS_NET_DIR / "e3b_buffer_constrained_summary.csv"
    if not path.exists():
        print(f"[plot] Atlandı (yok): {path}")
        return

    df = pd.read_csv(path)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    fig.suptitle(
        "Deney E3-B — Kaynak Kısıtlı Cihaz (32 Mesaj Tampon) + Hızlandırılmış Oynatma (~1400×)\n"
        "(Cihaz tampon politikası etkisi — MQTT QoS'un TCP üzerindeki doğal özelliği değildir; QoS 1 skipped_rows = 0)",
        fontsize=11.5,
        fontweight="bold",
    )

    ax0 = axes[0]
    for qos, ls in [(0, "-"), (1, "--")]:
        sub = df[(df["qos"] == qos) & (df["model"] == "isolation_forest")].sort_values("netem_loss_pct")
        ax0.plot(
            sub["netem_loss_pct"],
            sub["row_delivery_ratio"] * 100.0,
            marker="o",
            linestyle=ls,
            color=QOS_COLORS[qos],
            linewidth=2.0,
            label=f"QoS {qos} — Ham Satır Teslimi",
        )
        ax0.plot(
            sub["netem_loss_pct"],
            sub["window_survival_ratio"] * 100.0,
            marker="s",
            linestyle=":" if qos == 0 else "-.",
            color=QOS_COLORS[qos],
            alpha=0.8,
            linewidth=1.8,
            label=f"QoS {qos} — Geçerli Pencere (≥30 örnek)",
        )
    ax0.set_xlabel("Netem Paket Kaybı (%)")
    ax0.set_ylabel("Oran (%)")
    ax0.set_ylim(-5, 108)
    ax0.set_title("Veri ve Pencere Hayatta Kalma Oranı")
    ax0.legend(loc="lower left", fontsize=8)

    ax1 = axes[1]
    ax1.axhline(0, color="black", linewidth=1.1, linestyle="--", label="Arıza #3 Başlangıcı (t=0)")
    for model in ["isolation_forest", "autoencoder", "xgboost"]:
        for qos, ls, mk in [(0, "-", "o"), (1, "--", "^")]:
            sub = df[(df["qos"] == qos) & (df["model"] == model)].sort_values("netem_loss_pct")
            xs = sub["netem_loss_pct"].to_numpy()
            ys = sub["offset_before_start_min"].to_numpy(dtype=float)
            valid = ~np.isnan(ys)
            if valid.any():
                ax1.plot(
                    xs[valid],
                    ys[valid],
                    linestyle=ls,
                    marker=mk,
                    color=MODEL_COLORS[model],
                    alpha=0.95 if qos == 0 else 0.55,
                    linewidth=2.0 if qos == 0 else 1.4,
                    label=f"{MODEL_LABELS[model]} (QoS {qos})",
                )
    ax1.set_xlabel("Netem Paket Kaybı (%)")
    ax1.set_ylabel("Arıza Başlangıcına Göre Uyarı Ofseti (dk)\n(+: Erken Uyarı / -: Geç)")
    ax1.set_title("Arıza #3 Erken Uyarı Süresi (Lead Time)")
    ax1.legend(loc="best", fontsize=7.5, ncol=1)

    ax2 = axes[2]
    for model in ["isolation_forest", "autoencoder", "xgboost"]:
        for qos, ls, mk in [(0, "-", "o"), (1, "--", "^")]:
            sub = df[(df["qos"] == qos) & (df["model"] == model)].sort_values("netem_loss_pct")
            ax2.plot(
                sub["netem_loss_pct"],
                sub["false_alarms_per_day"],
                linestyle=ls,
                marker=mk,
                color=MODEL_COLORS[model],
                alpha=0.95 if qos == 0 else 0.55,
                linewidth=2.0 if qos == 0 else 1.4,
                label=f"{MODEL_LABELS[model]} (QoS {qos})",
            )
    ax2.set_xlabel("Netem Paket Kaybı (%)")
    ax2.set_ylabel("Günlük Yanlış Alarm Sayısı (olay/gün)")
    ax2.set_title("Normal Dönemde Yanlış Alarm Oranı")
    ax2.set_ylim(-0.2, 4.3)
    ax2.legend(loc="upper left", fontsize=7.5, ncol=1, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = FIGURES_NET_DIR / "e3b_buffer_constrained_impact.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] Yazıldı -> {out}")


def plot_e4() -> None:
    """E4 — Edge vs Cloud günlük bant genişliği ve tasarruf grafiği."""
    path = RESULTS_NET_DIR / "e4_edge_vs_cloud_summary.csv"
    if not path.exists():
        print(f"[plot] Atlandı (yok): {path}")
        return

    df = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    fig.suptitle(
        "Deney E4 — Bulut vs Uç vs Uç+ Mimari Bant Genişliği Karşılaştırması (MetroPT-3)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Sol: QoS 1 (varsayılan) günlük KB — MQTT protokol vs Toplam Tel
    sub_q1 = df[df["qos"] == 1].set_index("architecture").reindex(["cloud", "edge", "edge_plus"])
    labels = ["Bulut\n(Ham Veri)", "Uç\n(Öznitelikler)", "Uç+\n(Alarm + Saatlik Özet)"]
    x = np.arange(len(labels))
    w = 0.34

    ax0 = axes[0]
    b1 = ax0.bar(x - w / 2, sub_q1["mqtt_kb_per_day"], width=w, color="#1f77b4", label="MQTT (Yük + Başlıklar + ACK)")
    b2 = ax0.bar(x + w / 2, sub_q1["wire_kb_per_day"], width=w, color="#ff7f0e", label="Toplam Tel (L2/L3/L4 + MQTT)")
    ax0.set_yscale("log")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_ylabel("Günlük Ağ Trafiği (KB/gün, log ölçek)")
    ax0.set_title("Tek Kompresör Günlük Trafiği (QoS 1)")
    ax0.legend(loc="upper right")

    for i, arch in enumerate(["cloud", "edge", "edge_plus"]):
        w_kb = float(sub_q1.loc[arch, "wire_kb_per_day"])
        m_kb = float(sub_q1.loc[arch, "mqtt_kb_per_day"])
        sav_w = float(sub_q1.loc[arch, "wire_saving_vs_cloud_pct"])
        sav_m = float(sub_q1.loc[arch, "mqtt_saving_vs_cloud_pct"])
        ax0.text(
            i - w / 2 - 0.03,
            m_kb * 1.18,
            f"{m_kb:.1f} KB" if arch == "cloud" else f"{m_kb:.1f} KB\n(-%{sav_m:.1f})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#124a73",
            fontweight="bold",
        )
        ax0.text(
            i + w / 2 + 0.03,
            w_kb * 1.18,
            f"{w_kb:.1f} KB" if arch == "cloud" else f"{w_kb:.1f} KB\n(-%{sav_w:.1f})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#9e4d00",
            fontweight="bold",
        )
    ax0.set_ylim(1, sub_q1["wire_kb_per_day"].max() * 6.0)

    # Sağ: 100 trenlik filo aylık tel trafiği (GB/ay) — QoS 0 ve QoS 1
    ax1 = axes[1]
    sub_q0 = df[df["qos"] == 0].set_index("architecture").reindex(["cloud", "edge", "edge_plus"])
    ax1.bar(x - w / 2, sub_q0["fleet_100_wire_gb_per_month"], width=w, color="#2ca02c", label="QoS 0 — 100 Tren Filosu")
    ax1.bar(x + w / 2, sub_q1["fleet_100_wire_gb_per_month"], width=w, color="#d62728", label="QoS 1 — 100 Tren Filosu")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Aylık Toplam Tel Trafiği (GB/ay, log ölçek)")
    ax1.set_title("100 Trenlik Filo Ölçeğinde Aylık Trafik (30 Gün)")
    ax1.legend(loc="upper right")

    for i, arch in enumerate(["cloud", "edge", "edge_plus"]):
        v0 = float(sub_q0.loc[arch, "fleet_100_wire_gb_per_month"])
        v1 = float(sub_q1.loc[arch, "fleet_100_wire_gb_per_month"])
        ax1.text(i - w / 2, v0 * 1.18, f"{v0:.3f} GB", ha="center", va="bottom", fontsize=8)
        ax1.text(i + w / 2, v1 * 1.18, f"{v1:.3f} GB", ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(0.0005, max(sub_q0["fleet_100_wire_gb_per_month"].max(), sub_q1["fleet_100_wire_gb_per_month"].max()) * 5.0)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGURES_NET_DIR / "e4_edge_vs_cloud_bandwidth.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] Yazıldı -> {out}")


def plot_e5() -> None:
    """E5 — TLS (8883) vs Şifresiz (1883) el sıkışma, gecikme ve tel baytı grafiği."""
    hs_path = RESULTS_NET_DIR / "e5_tls_handshake_summary.csv"
    st_path = RESULTS_NET_DIR / "e5_tls_overhead_summary.csv"
    if not (hs_path.exists() and st_path.exists()):
        print("[plot] E5 dosyaları bulunamadı; atlandı.")
        return

    df_hs = pd.read_csv(hs_path)
    df_st = pd.read_csv(st_path)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    fig.suptitle(
        "Deney E5 — MQTT TLS (8883) Açık / Kapalı (1883) Ek Yük Analizi",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 1: Handshake süresi (ms) ve toplam bayt
    ax0 = axes[0]
    modes = ["Şifresiz\n(1883)", "TLS\n(8883)"]
    hs_p50 = [
        float(df_hs.loc[~df_hs["use_tls"], "handshake_p50_ms"].iloc[0]),
        float(df_hs.loc[df_hs["use_tls"], "handshake_p50_ms"].iloc[0]),
    ]
    hs_bytes = [
        float(df_hs.loc[~df_hs["use_tls"], "handshake_total_bytes_mean"].iloc[0]),
        float(df_hs.loc[df_hs["use_tls"], "handshake_total_bytes_mean"].iloc[0]),
    ]
    bars = ax0.bar(modes, hs_p50, color=["#1f77b4", "#d62728"], width=0.5)
    ax0.set_ylabel("Bağlantı Kurma Süresi p50 (ms)")
    ax0.set_title("Bağlantı El Sıkışması (Handshake)")
    for b, ms, by in zip(bars, hs_p50, hs_bytes):
        ax0.text(
            b.get_x() + b.get_width() / 2,
            ms * 1.05,
            f"{ms:.2f} ms\n({by:.0f} B)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax0.set_ylim(0, max(hs_p50) * 1.35)

    # Panel 2: Kararlı durum p50 & p99 gecikmesi (QoS 1)
    ax1 = axes[1]
    q1 = df_st[df_st["qos"] == 1]
    rates = sorted(q1["target_rate_msg_s"].unique())
    x = np.arange(len(rates))
    w = 0.34
    for i, (use_tls, lbl, col) in enumerate([(False, "Şifresiz (1883)", "#1f77b4"), (True, "TLS (8883)", "#d62728")]):
        sub = q1[q1["use_tls"] == use_tls].set_index("target_rate_msg_s").reindex(rates)
        pos = x + (i - 0.5) * w
        ax1.bar(pos, sub["latency_p50_ms_mean"], width=w * 0.9, color=col, alpha=0.88, label=f"{lbl} p50")
        ax1.scatter(pos, sub["latency_p99_ms_mean"], marker="^", s=45, color=col, edgecolors="black",
                    zorder=5, label=f"{lbl} p99")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r} msg/s" for r in rates])
    ax1.set_ylabel("Uçtan Uca Gecikme (ms)")
    ax1.set_title("Kararlı Durum Gecikmesi (QoS 1)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.5, 9.5)
    ax1.legend(loc="upper left", fontsize=7.8, ncol=2, frameon=True)

    # Panel 3: Mesaj başına tel baytı (100 msg/s referans)
    ax2 = axes[2]
    ref_r = 100 if 100 in rates else rates[0]
    sub_r = df_st[df_st["target_rate_msg_s"] == ref_r]
    cats = ["QoS 0\nŞifresiz", "QoS 0\nTLS", "QoS 1\nŞifresiz", "QoS 1\nTLS"]
    tx_v = []
    tot_v = []
    for qos in [0, 1]:
        for use_tls in [False, True]:
            row = sub_r[(sub_r["qos"] == qos) & (sub_r["use_tls"] == use_tls)]
            tx_v.append(float(row["wire_tx_bytes_per_msg_mean"].iloc[0]))
            tot_v.append(float(row["wire_total_bytes_per_msg_mean"].iloc[0]))
    bx = np.arange(len(cats))
    bw = 0.35
    ax2.bar(bx - bw / 2, tx_v, width=bw, color="#1f77b4", label="Tel TX (B/msg)")
    ax2.bar(bx + bw / 2, tot_v, width=bw, color="#ff7f0e", label="Tel Toplam TX+RX (B/msg)")
    for i, (t1, t2) in enumerate(zip(tx_v, tot_v)):
        ax2.text(i + bw / 2, t2 + 12, f"{t2:.0f} B", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Bayt / Mesaj (B)")
    ax2.set_title(f"TLS Tel Baytı Ek Yükü ({ref_r} msg/s)")
    ax2.set_ylim(0, max(tot_v) * 1.22)
    ax2.legend(loc="upper left", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIGURES_NET_DIR / "e5_tls_overhead.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[plot] Yazıldı -> {out}")


def main() -> None:
    _configure_style()
    FIGURES_NET_DIR.mkdir(parents=True, exist_ok=True)
    plot_e1()
    plot_e2()
    plot_e3()
    plot_e3b()
    plot_e4()
    plot_e5()


if __name__ == "__main__":
    main()
