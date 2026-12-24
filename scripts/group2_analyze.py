"""Latent ODE-LSTM - phân tích kết quả dự báo CAR-T: so sánh cặp, khoảng tin cậy bootstrap, hình.

Chạy sau group2_cart_forecast.py:  python scripts/group2_analyze.py
"""
import common  # noqa: F401
import numpy as np
import pandas as pd
from scipy import stats

from odelstm.cart_forecast import IN_DAYS, OUT_DAYS, build_dataset
from vincart.cleaning import clean
from vincart.config import OUT_DIR
from vincart.plotstyle import C, plt, save, setup

out = OUT_DIR / "group2"
fig_dir = out / "figures"
P, L, _ = clean()
ids, Yall, S, _ = build_dataset(OUT_DIR / "task2" / "cart_cleaned.csv", OUT_DIR / "task2" / "cart_patients.csv")
Y = Yall[:, :8, 0]
REF = ["Tỉ lệ trung bình", "LOCF (giữ D30)", "Mô hình động học (Stein 2019)"]
ORDER = ["LOCF (giữ D30)", "Ngoại suy log-tuyến tính", "Trung bình quần thể", "Tỉ lệ trung bình",
         "Mô hình động học (Stein 2019)", "GRU",
         "GRU + nền", "Latent ODE-RNN", "Latent ODE-RNN + GC", "Latent ODE-LSTM", "Latent ODE-LSTM + GC",
         "Latent ODE-LSTM + nền", "Latent ODE-LSTM + nền + GC", "Latent ODE-LSTM + nền IL-6",
         "Latent ODE-LSTM + kênh tế bào B", "Latent ODE-LSTM + BN ảo", "Latent ODE-LSTM + BN ảo + GC"]
SIMPLE = ("LOCF (giữ D30)", "Ngoại suy log-tuyến tính", "Trung bình quần thể", "Tỉ lệ trung bình",
          "Mô hình động học (Stein 2019)")


def boot_ci(d, n=5000, rng=np.random.default_rng(0)):
    d = np.asarray(d)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])


for tag in ("full", "missing", "missing_nodropout", "extension", "nhom_check"):
    f = out / f"cart_forecast_predictions_{tag}.csv"
    if not f.exists():
        continue
    df = pd.read_csv(f)
    df["seed"] = df["seed"].astype(str)
    # bảng tổng hợp (ghi lại để luôn khớp với file dự đoán hiện tại)
    from odelstm.cart_forecast import summarize
    Ssum = summarize(df)
    pp = df.groupby(["model", "patient_id"]).ae.mean().unstack(0)
    Ssum["wilcoxon_p_vs_LOCF"] = [np.nan if m == "LOCF (giữ D30)" else
                                  stats.wilcoxon(pp[m], pp["LOCF (giữ D30)"]).pvalue for m in Ssum.index]
    Ssum["so_BN_tot_hon_LOCF"] = [(pp[m] < pp["LOCF (giữ D30)"]).sum() for m in Ssum.index]
    Ssum.round(4).to_csv(out / f"cart_forecast_summary_{tag}.csv", encoding="utf-8-sig")
    per = df.groupby(["model", "patient_id"]).ae.mean().unstack(0)
    rows = []
    for m in [o for o in ORDER if o in per.columns]:
        r = dict(model=m, mae=per[m].mean())
        diag = P.loc[per.index, "diagnosis"]
        r["mae_ALL"] = per[m][diag == "ALL"].mean()
        r["mae_NHL"] = per[m][diag == "NHL"].mean()
        for ref in REF:
            if m == ref:
                continue
            d = per[m] - per[ref]
            lo, hi = boot_ci(d)
            r[f"chenh_vs_{ref}"] = d.mean()
            r[f"CI95_vs_{ref}"] = f"[{lo:.3f}, {hi:.3f}]"
            r[f"p_wilcoxon_vs_{ref}"] = stats.wilcoxon(per[m], per[ref]).pvalue
        rows.append(r)
    T = pd.DataFrame(rows)
    T.round(4).to_csv(out / f"cart_forecast_paired_{tag}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(f"\n===== {tag}\n", T.round(3).to_string(index=False))

    # --- hình 1: MAE theo mô hình (trung bình ± SD qua seed)
    setup()
    ps = df.groupby(["model", "seed"]).ae.mean().reset_index()
    ms = [o for o in ORDER if o in ps.model.unique()]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for k, m in enumerate(ms):
        v = ps[ps.model == m].ae
        col = C["gray"] if m in SIMPLE else (C["orange"] if "GRU" in m else C["blue"])
        if m == "Mô hình động học (Stein 2019)":
            col = C["aqua"]
        ax.bar(k, v.mean(), color=col, width=0.7)
        if len(v) > 1:
            ax.errorbar(k, v.mean(), yerr=v.std(), color=C["ink"], capsize=3, lw=1)
            ax.scatter(np.full(len(v), k), v, s=8, color=C["ink"], zorder=3)
        if tag not in ("full", "extension") or v.mean() < 1.2:
            ax.text(k, v.mean() + 0.03, f"{v.mean():.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(ms)), [m.replace("Latent ", "").replace(" (giữ D30)", "").replace("Mô hình động học (Stein 2019)", "Động học Stein") for m in ms],
                  rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("MAE log10 (trung bình D60, D90)")
    lim = 1.2 if tag in ("full", "extension") else None
    if lim:
        ax.set_ylim(0, lim)
        big = ps[ps.model == "Ngoại suy log-tuyến tính"].ae
        if len(big) and big.mean() > lim:
            k = ms.index("Ngoại suy log-tuyến tính")
            ax.text(k, lim - 0.08, f"{big.mean():.2f}↑", ha="center", fontsize=7, color=C["ink"])
    ax.grid(axis="x", visible=False)
    ax.set_title("Xám: mô hình đơn giản; xanh ngọc: mô hình động học; cam: GRU; xanh: Latent ODE. Thanh lỗi: SD qua seed", fontsize=7.5)
    save(fig, fig_dir / f"cart_forecast_mae_{tag}.png")

    # --- hình 2: chuẩn gradient lớn nhất mỗi lần chạy (thang log)
    if "max_gnorm" in df:
        nm = [m for m in ms if m.startswith(("Latent", "GRU"))]
        fig, ax = plt.subplots(figsize=(6.6, 2.8))
        rng = np.random.default_rng(0)
        for k, m in enumerate(nm):
            v = df[df.model == m].max_gnorm.dropna()
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=7, alpha=0.6,
                       color=C["orange"] if "GC" in m else C["blue"])
        ax.set_yscale("log")
        ax.set_xticks(range(len(nm)), [m.replace("Latent ", "") for m in nm], rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("Chuẩn gradient lớn nhất\ntrong 1 lần huấn luyện")
        ax.axhline(30, color=C["ink2"], ls="--", lw=0.8)
        ax.text(len(nm) - 0.5, 34, "ngưỡng GC = 30", ha="right", fontsize=7, color=C["ink2"])
        ax.grid(axis="x", visible=False)
        save(fig, fig_dir / f"cart_forecast_gradnorm_{tag}.png")

    # --- hình 3: quỹ đạo + dự báo cho 4 BN
    if tag == "full":
        fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7), sharey=True)
        show = ["BN07", "BN10", "BN05", "BN11"]
        for ax, p in zip(axes, show):
            i = ids.index(p)
            ax.plot(np.r_[IN_DAYS, OUT_DAYS], Y[i], color=C["ink"], marker="o", lw=1.2, label="thực tế")
            for m, col in (("LOCF (giữ D30)", C["gray"]), ("Tỉ lệ trung bình", C["yellow"]),
                           ("Mô hình động học (Stein 2019)", C["aqua"]),
                           ("GRU", C["orange"]), ("Latent ODE-LSTM", C["blue"])):
                g = df[(df.model == m) & (df.patient_id == p)]
                pr = g[["pred60", "pred90"]].mean().values
                ax.plot([30, 60, 90], [Y[i, 5], pr[0], pr[1]], color=col, ls="--", marker="s", ms=3, lw=1.2,
                        label=m)
            ax.axvline(30, color=C["ink2"], lw=0.6, ls=":")
            ax.set_title(f"{p} ({P.loc[p,'diagnosis']}, {P.loc[p,'outcome_group'].replace('durable_CR','CR')})", fontsize=8)
            ax.set_xlabel("Ngày")
        axes[0].set_ylabel("log10 CAR-T (tế bào/µL)")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.12), fontsize=7)
        save(fig, fig_dir / "cart_forecast_examples.png")
