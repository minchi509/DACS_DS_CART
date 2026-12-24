"""Nhiệm vụ 5: giải thích mô hình CRS của bộ pcCRS -> results/nv5_pccrs/

Nội dung:
  1. Giá trị Shapley chính xác theo định nghĩa cho mô hình lâm sàng (7 biến, 2^7 tập con),
     kèm kiểm tra đẳng thức hiệu quả.
  2. Giá trị SHAP cho mô hình tốt nhất trên nhóm đặc trưng đầy đủ, dùng thư viện shap nếu
     cài được, nếu không thì dùng hoán vị đặc trưng.
  3. Độ ổn định thứ hạng biến giữa trong mẫu và ngoài mẫu, đo bằng tương quan hạng Spearman.

Chạy:  python scripts/nv5_pccrs_shap.py
"""
import common  # noqa: F401

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from pccrs import features as F
from pccrs import model as M
from transfer.crs import exact_shapley_batch
from vincart.config import OUT_DIR

out = OUT_DIR / "nv5_pccrs"
out.mkdir(parents=True, exist_ok=True)
nv2, nv4 = OUT_DIR / "nv2", OUT_DIR / "nv4_pccrs"

pat = pd.read_csv(nv2 / "pccrs_patients.csv", index_col=0)
daily = pd.read_csv(nv2 / "pccrs_daily.csv")
best = pd.read_csv(nv4 / "mo_hinh_tot_nhat.csv").iloc[0]
THR = int(str(best["nhan"]).split(">=")[1])
L = int(best["cua_so"])
print(f"Mô hình tốt nhất của Nhiệm vụ 4: {best['mo_hinh']}, nhóm {best['nhom_bien']}, "
      f"{best['nhan']}, cửa sổ ngày 0 đến {L}")

X_all, y, info = F.build(pat, daily, last_day=L, thr=THR)
print(f"n = {info['n']}, số biến cố = {info['n_event']}, số đặc trưng = {X_all.shape[1]}")

LABELS = {"age": "Tuổi", "sex_male": "Giới nam", "prior_lines": "Số phác đồ trước",
          "tumor_burden": "Gánh nặng khối u", "problast": "Tỉ lệ tế bào non",
          "dose": "Liều CAR-T", "il6_d0": "IL-6 ngày 0"}

# ============================================ 1. Shapley chính xác, mô hình lâm sàng
print()
print("=" * 78)
print("1. GIÁ TRỊ SHAPLEY CHÍNH XÁC CHO MÔ HÌNH LÂM SÀNG")
print("=" * 78)
Xc = F.clinical_only(X_all)
mdl_c = M.models(0)["Hồi quy logistic"].fit(Xc, y)
# Nền quy chiếu: một mẫu gồm trung vị của từng biến (ma trận 1 dòng)
bg = Xc.median().to_frame().T
cols = list(Xc.columns)


def _pred(Z):
    return mdl_c.predict_proba(pd.DataFrame(np.asarray(Z, float), columns=cols))[:, 1]


phi_arr, base = exact_shapley_batch(_pred, Xc, bg.values)
phi = pd.DataFrame(phi_arr, index=Xc.index, columns=Xc.columns)
phi.to_csv(out / "shapley_chinh_xac_lam_sang.csv", encoding="utf-8-sig")

f_x = mdl_c.predict_proba(Xc)[:, 1]
err = np.abs(phi.sum(axis=1).values + base - f_x)
print(f"  Kiểm tra đẳng thức hiệu quả: sai số tuyệt đối lớn nhất = {err.max():.2e} "
      f"trên {len(err)} bệnh nhân, số tập con cho mỗi biến = 2^{Xc.shape[1]} = "
      f"{2 ** Xc.shape[1]}")
imp_c = phi.abs().mean().sort_values(ascending=False)
imp_c.index = [LABELS.get(i, i) for i in imp_c.index]
imp_c.to_frame("shapley_tuyet_doi_trung_binh").to_csv(
    out / "tam_quan_trong_lam_sang.csv", encoding="utf-8-sig")
print(imp_c.to_string(float_format=lambda v: f"{v:.5f}"))
pd.DataFrame([dict(sai_so_toi_da=float(err.max()), n_benh_nhan=len(err),
                   so_tap_con=2 ** Xc.shape[1])]).to_csv(
    out / "kiem_tra_dang_thuc.csv", index=False, encoding="utf-8-sig")

# ======================================= 2. SHAP cho mô hình trên nhóm đặc trưng đầy đủ
print()
print("=" * 78)
print("2. TẦM QUAN TRỌNG BIẾN CHO MÔ HÌNH TỐT NHẤT")
print("=" * 78)
groups = {"lam_sang": F.clinical_only(X_all),
          "xet_nghiem": X_all[[c for c in X_all.columns if not any(k in c for k in F.CYTOKINE)]],
          "day_du": X_all}
Xb = groups[str(best["nhom_bien"])]
mdl_b = M.models(0)[str(best["mo_hinh"])]

imp_rows = []
used = "hoán vị đặc trưng"
try:
    import shap
    fitted = clone(mdl_b).fit(Xb, y)
    clf = fitted.named_steps["clf"]
    Xt = Xb.copy()
    for name, step in list(fitted.named_steps.items())[:-1]:
        Xt = pd.DataFrame(step.transform(Xt), index=Xb.index, columns=Xb.columns)
    expl = shap.TreeExplainer(clf) if hasattr(clf, "feature_importances_") else \
        shap.LinearExplainer(clf, Xt)
    sv = expl.shap_values(Xt)
    sv = sv[1] if isinstance(sv, list) else sv
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    vals = np.abs(sv).mean(axis=0)
    used = "thư viện shap"
    imp_rows = [dict(bien=c, tam_quan_trong=float(v)) for c, v in zip(Xb.columns, vals)]
except Exception as e:                                        # pragma: no cover
    print(f"  Không dùng được thư viện shap ({type(e).__name__}), chuyển sang hoán vị đặc trưng.")

if not imp_rows:
    from sklearn.metrics import roc_auc_score
    fitted = clone(mdl_b).fit(Xb, y)
    base = roc_auc_score(y, fitted.predict_proba(Xb)[:, 1])
    rng = np.random.default_rng(0)
    for c in Xb.columns:
        drops = []
        for _ in range(20):
            Xp = Xb.copy()
            Xp[c] = rng.permutation(Xp[c].values)
            drops.append(base - roc_auc_score(y, fitted.predict_proba(Xp)[:, 1]))
        imp_rows.append(dict(bien=c, tam_quan_trong=float(np.mean(drops))))

imp = pd.DataFrame(imp_rows).sort_values("tam_quan_trong", ascending=False)
imp["phuong_phap"] = used
imp.to_csv(out / "tam_quan_trong_day_du.csv", index=False, encoding="utf-8-sig")
print(f"  Phương pháp: {used}")
print(imp.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# ============================== 3. độ ổn định thứ hạng trong mẫu với ngoài mẫu
print()
print("=" * 78)
print("3. ĐỘ ỔN ĐỊNH THỨ HẠNG BIẾN GIỮA TRONG MẪU VÀ NGOÀI MẪU")
print("=" * 78)
from sklearn.metrics import roc_auc_score


def perm_importance(fitted, X, yy, n=10, seed=0):
    rng = np.random.default_rng(seed)
    base = roc_auc_score(yy, fitted.predict_proba(X)[:, 1])
    res = {}
    for c in X.columns:
        dd = []
        for _ in range(n):
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].values)
            dd.append(base - roc_auc_score(yy, fitted.predict_proba(Xp)[:, 1]))
        res[c] = float(np.mean(dd))
    return pd.Series(res)


rows = []
for gname, Xg in groups.items():
    fit_in = clone(mdl_b).fit(Xg, y)
    imp_in = perm_importance(fit_in, Xg, y)
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    accum = []
    for tr, te in skf.split(Xg, y):
        f = clone(mdl_b).fit(Xg.iloc[tr], y.iloc[tr])
        if len(np.unique(y.iloc[te])) < 2:
            continue
        accum.append(perm_importance(f, Xg.iloc[te], y.iloc[te]))
    imp_out = pd.concat(accum, axis=1).mean(axis=1)
    rho = stats.spearmanr(imp_in.values, imp_out.reindex(imp_in.index).values).statistic
    rows.append(dict(nhom_bien=gname, n_bien=Xg.shape[1], spearman=float(rho)))
    print(f"  {gname} ({Xg.shape[1]} biến): tương quan hạng Spearman = {rho:.3f}")
pd.DataFrame(rows).to_csv(out / "do_on_dinh_thu_hang.csv", index=False, encoding="utf-8-sig")

print("\nĐã ghi xong results/nv5_pccrs/")
