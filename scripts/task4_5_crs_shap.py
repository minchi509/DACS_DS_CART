"""Dự đoán CRS và giải thích bằng SHAP -> results/task4_5/

Chạy nhanh (như kết quả trong báo cáo):   python scripts/task4_5_crs_shap.py
Chạy đầy đủ trên PC (khuyến nghị):        python scripts/task4_5_crs_shap.py --n-perm 500 --seeds 0 1 2 3 4 5 6 7 8 9
Nếu máy có xgboost, mô hình thứ 4 tự động là XGBoost thật; nếu có thư viện shap,
script đối chiếu giá trị Shapley tự tính với shap.KernelExplainer.
"""
import argparse
import json

import common  # noqa: F401
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from vincart import crs_model as cm
from vincart.cleaning import clean
from vincart.config import OUT_DIR
from vincart.plotstyle import C, plt, save, setup

ap = argparse.ArgumentParser()
ap.add_argument("--n-perm", type=int, default=50, help="số lần hoán vị nhãn cho kiểm định AUC")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="các seed cho RF/boosting")
ap.add_argument("--no-xgboost", action="store_true")
args = ap.parse_args()

out = OUT_DIR / "task4_5"
(out / "figures").mkdir(parents=True, exist_ok=True)
P, L, _ = clean()
X_all = cm.build_X(P)
use_xgb = False if args.no_xgboost else None

# --- 0. AUC đơn biến (mô tả, trong mẫu) + p hoán vị chính xác
uni = []
for lab in ("crs_any", "crs_ge2"):
    y = P[lab].values
    for f in list(cm.FEATURES) + list(cm.LEAKY):
        a = roc_auc_score(y, X_all[f].values)
        u = stats.mannwhitneyu(X_all[f][y == 1], X_all[f][y == 0], method="asymptotic")
        uni.append(dict(label=lab, feature=f, ten=({**cm.FEATURES, **cm.LEAKY})[f],
                        auc_in_sample=round(a, 3), p_MWU=round(u.pvalue, 3),
                        leaky=f in cm.LEAKY))
pd.DataFrame(uni).to_csv(out / "univariate_auc.csv", index=False, encoding="utf-8-sig")

# --- 1. Bốn mô hình, LOO + LPO, nhiều seed, kiểm định hoán vị
allres = []
for lab in ("crs_any", "crs_ge2"):
    df, preds, X, y, feats = cm.evaluate(P, lab, seeds=tuple(args.seeds), n_perm=args.n_perm,
                                         use_xgboost=use_xgb)
    df.insert(0, "label", lab)
    allres.append(df)
    pd.DataFrame({f"{k[0]}|seed{k[1]}": v for k, v in preds.items()}, index=P.index).assign(
        y=y).to_csv(out / f"loo_predictions_{lab}.csv", encoding="utf-8-sig")
res = pd.concat(allres)
res.to_csv(out / "model_comparison.csv", index=False, encoding="utf-8-sig")
summ = (res[res.seed != "-"].groupby(["label", "model"])
        [["accuracy", "precision", "recall", "f1", "auc_loo", "auc_lpo", "perm_p"]]
        .agg(["mean", "std"]).round(3))
summ.to_csv(out / "model_comparison_mean_sd.csv", encoding="utf-8-sig")

# --- 2. Minh họa rò rỉ: thêm nhiệt độ, IL-6 cao nhất, tocilizumab
leak = []
for lab in ("crs_any",):
    df, *_ = cm.evaluate(P, lab, features=list(cm.FEATURES) + list(cm.LEAKY), seeds=(0,),
                         n_perm=0, use_xgboost=use_xgb)
    df.insert(0, "label", lab)
    leak.append(df)
pd.concat(leak).to_csv(out / "leakage_demo.csv", index=False, encoding="utf-8-sig")

# --- 3. SHAP cho Logistic Regression và mô hình boosting
feats = list(cm.FEATURES)
X = X_all[feats].values.astype(float)
y = P.crs_any.values
shap_out = {}
for name in ("LogisticRegression", [k for k in cm.models(0, use_xgb) if "Boost" in k][0]):
    mdl = cm.models(0, use_xgb)[name]
    S_in, base, fx, S_oos, full = cm.shap_all(mdl, X, y, feats)
    shap_out[name] = dict(S_in=S_in, base=base, fx=fx, S_oos=S_oos)
    pd.DataFrame(S_in, index=P.index, columns=feats).assign(base=base, f_x=fx).to_csv(
        out / f"shap_insample_{name.split('(')[0]}.csv", encoding="utf-8-sig")
    pd.DataFrame(S_oos, index=P.index, columns=feats).to_csv(
        out / f"shap_outofsample_{name.split('(')[0]}.csv", encoding="utf-8-sig")
    # đối chiếu với thư viện shap nếu có
    try:
        import shap
        f = lambda Z: full.predict_proba(Z)[:, 1]
        ke = shap.KernelExplainer(f, X)
        sv = ke.shap_values(X, nsamples=2 ** len(feats) + 2 * len(feats))
        diff = float(np.abs(np.asarray(sv) - S_in).max())
        json.dump({"max_abs_diff_vs_shap.KernelExplainer": diff}, open(out / f"shap_check_{name.split('(')[0]}.json", "w"))
        print(f"[{name}] chênh lệch tối đa so với shap.KernelExplainer: {diff:.2e}")
    except ImportError:
        print("Không có thư viện shap: dùng giá trị Shapley chính xác tự tính (duyệt 2^8 tập con).")

setup()
labs = [cm.FEATURES[f] for f in feats]
for name, d in shap_out.items():
    short = name.split("(")[0]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), sharey=True)
    for ax, S, ttl in ((axes[0], d["S_in"], "Mô hình huấn luyện trên 16 BN"),
                       (axes[1], d["S_oos"], "Ngoài mẫu (mỗi BN giải thích bởi mô hình LOO)")):
        imp = np.abs(S).mean(0)
        o = np.argsort(imp)
        ax.barh(range(len(o)), imp[o], color=C["blue"], height=0.62)
        ax.set_yticks(range(len(o)), [labs[i] for i in o])
        ax.set_title(ttl, fontsize=8)
        ax.set_xlabel("Trung bình |SHAP| (thang xác suất)")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Tầm quan trọng toàn cục: {short}", fontsize=10)
    save(fig, out / "figures" / f"shap_global_{short}.png")
    # beeswarm đơn giản: mỗi điểm 1 BN, màu theo giá trị đặc trưng
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    S = d["S_in"]
    o = np.argsort(np.abs(S).mean(0))
    rng = np.random.default_rng(0)
    for k, j in enumerate(o):
        v = X[:, j]
        z = (v - v.min()) / (np.ptp(v) + 1e-12)
        ax.scatter(S[:, j], k + rng.uniform(-0.15, 0.15, len(v)), c=z, cmap="coolwarm", s=22,
                   edgecolor="white", lw=0.5, zorder=3)
    ax.axvline(0, color=C["ink2"], lw=0.8)
    ax.set_yticks(range(len(o)), [labs[j] for j in o])
    ax.set_xlabel("Giá trị SHAP (đóng góp vào xác suất CRS)")
    ax.set_title(f"{short}: mỗi điểm là 1 BN (đỏ = giá trị đặc trưng cao, xanh = thấp)", fontsize=8)
    save(fig, out / "figures" / f"shap_beeswarm_{short}.png")
    # waterfall cho 3 BN: BN05 (CRS mức 3), BN10 (không CRS), BN03 (CRS mức 2)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, p in zip(axes, ("BN05", "BN03", "BN10")):
        i = list(P.index).index(p)
        s = S[i]
        oo = np.argsort(np.abs(s))
        ax.barh(range(len(oo)), s[oo], color=[C["orange"] if v > 0 else C["blue"] for v in s[oo]], height=0.6)
        ax.set_yticks(range(len(oo)), [f"{labs[j]} = {X[i, j]:.2g}" for j in oo], fontsize=7)
        ax.axvline(0, color=C["ink2"], lw=0.8)
        ax.set_title(f"{p}: CRS mức {P.loc[p,'crs_grade']}\n"
                     f"nền {d['base'][i]:.2f} → dự đoán {d['fx'][i]:.2f}", fontsize=8)
        ax.grid(axis="y", visible=False)
    axes[1].set_xlabel("Đóng góp SHAP (cam = tăng nguy cơ, xanh = giảm)")
    save(fig, out / "figures" / f"shap_waterfall_{short}.png")

# ổn định của xếp hạng SHAP: tương quan hạng trong mẫu vs ngoài mẫu
stab = {}
for name, d in shap_out.items():
    a, b = np.abs(d["S_in"]).mean(0), np.abs(d["S_oos"]).mean(0)
    stab[name] = float(stats.spearmanr(a, b).statistic)
json.dump(stab, open(out / "shap_rank_stability.json", "w"), indent=2)

# hình so sánh mô hình
r = res[(res.label == "crs_any")]
g = r.groupby("model")[["auc_lpo", "f1", "accuracy"]].mean()
fig, ax = plt.subplots(figsize=(6.4, 2.8))
xx = np.arange(len(g))
for k, (c, lab, col) in enumerate((("auc_lpo", "ROC-AUC (LPO)", C["blue"]), ("f1", "F1 (LOO)", C["orange"]),
                                    ("accuracy", "Accuracy (LOO)", C["aqua"]))):
    ax.bar(xx + (k - 1) * 0.26, g[c], 0.24, color=col, label=lab)
ax.axhline(0.5, color=C["ink2"], ls="--", lw=0.8)
ax.set_xticks(xx, [m.replace("(XGBoost-substitute)", "\n(thay XGBoost)").replace("Baseline (luôn đoán lớp đa số)", "Luôn đoán\n'có CRS'") for m in g.index], fontsize=7)
ax.set_ylim(0, 1.05)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
ax.grid(axis="x", visible=False)
save(fig, out / "figures" / "model_comparison_crs_any.png")

pd.set_option("display.width", 220)
print(res.round(3).to_string(index=False))
print(summ.to_string())
print(pd.concat(leak).round(3).to_string(index=False))
print("Độ ổn định hạng SHAP (Spearman trong/ngoài mẫu):", stab)
