"""Bổ sung giải thích mô hình: SHAP cho Logistic Regression dự đoán CRS mức >= 2 (mô hình có
ROC-AUC LPO cao nhất). Chạy:  python scripts/task5_shap_crs_ge2.py"""
import common  # noqa: F401
import numpy as np
import pandas as pd
from vincart import crs_model as cm
from vincart.cleaning import clean
from vincart.config import OUT_DIR
from vincart.plotstyle import C, plt, save, setup

out = OUT_DIR / "task4_5"
P, L, _ = clean()
feats = list(cm.FEATURES)
X = cm.build_X(P)[feats].values.astype(float)
y = P.crs_ge2.values
mdl = cm.models(0, False)["LogisticRegression"]
S_in, base, fx, S_oos, full = cm.shap_all(mdl, X, y, feats)
coef = full.named_steps["clf"].coef_[0]
df = pd.DataFrame({"feature": feats, "ten": [cm.FEATURES[f] for f in feats],
                   "coef_chuan_hoa": coef, "mean_abs_shap_in": np.abs(S_in).mean(0),
                   "mean_abs_shap_oos": np.abs(S_oos).mean(0)}).sort_values("mean_abs_shap_in", ascending=False)
df.round(4).to_csv(out / "shap_crs_ge2_LogisticRegression_global.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(S_in, index=P.index, columns=feats).assign(base=base, f_x=fx).round(4).to_csv(
    out / "shap_crs_ge2_LogisticRegression_insample.csv", encoding="utf-8-sig")
setup()
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharey=False)
labs = [cm.FEATURES[f] for f in feats]
for ax, p in zip(axes, ("BN05", "BN03")):
    i = list(P.index).index(p)
    s = S_in[i]
    o = np.argsort(np.abs(s))
    ax.barh(range(len(o)), s[o], color=[C["orange"] if v > 0 else C["blue"] for v in s[o]], height=0.6)
    ax.set_yticks(range(len(o)), [f"{labs[j]} = {X[i, j]:.2g}" for j in o], fontsize=7)
    ax.axvline(0, color=C["ink2"], lw=0.8)
    ax.set_title(f"{p} (CRS mức {P.loc[p,'crs_grade']}): nền {base[i]:.2f} → {fx[i]:.2f}", fontsize=8)
    ax.set_xlabel("Đóng góp SHAP vào xác suất CRS ≥ 2")
    ax.grid(axis="y", visible=False)
save(fig, out / "figures" / "shap_waterfall_crs_ge2_LR.png")
print(df.round(3).to_string(index=False))
print(pd.DataFrame({"p_CRSge2": fx}, index=P.index).round(3).T.to_string())
