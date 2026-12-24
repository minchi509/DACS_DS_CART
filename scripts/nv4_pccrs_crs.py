"""Nhiệm vụ 4: dự đoán CRS trên bộ pcCRS (202 bệnh nhân) -> results/nv4_pccrs/

Ba bài toán, mỗi bài toán một cửa sổ quan sát:
  L = 0   chỉ thông tin trước truyền
  L = 1   thêm xét nghiệm ngày 1
  L = 2   thêm xét nghiệm ngày 2 và mức thay đổi so với ngày 0

Hai ngưỡng nhãn: CRS độ >= 2 và CRS độ >= 3. Bệnh nhân đã đạt ngưỡng trong cửa sổ quan sát
bị loại khỏi bài toán tương ứng, nên mọi đặc trưng đều đo trước biến cố.

Ba nhóm đặc trưng:
  lam_sang    chỉ các biến VinCART cũng có (áp được sang VinCART)
  xet_nghiem  thêm xét nghiệm thường quy
  day_du      thêm cytokine

Chạy:  python scripts/nv4_pccrs_crs.py
"""
import common  # noqa: F401

import numpy as np
import pandas as pd
from sklearn.base import clone

from pccrs import features as F
from pccrs import model as M
from pccrs.clean import plausibility_mask
from vincart.config import OUT_DIR

out = OUT_DIR / "nv4_pccrs"
out.mkdir(parents=True, exist_ok=True)
nv2 = OUT_DIR / "nv2"

pat = pd.read_csv(nv2 / "pccrs_patients.csv", index_col=0)
daily = pd.read_csv(nv2 / "pccrs_daily.csv")

SEED = 0
N_PERM, N_BOOT = 200, 1000

rows_cv, rows_test, rows_info, rows_cmp = [], [], [], []
oof_store, test_store = {}, {}

for thr in (2, 3):
    for L in (0, 1, 2):
        X_all, y, info = F.build(pat, daily, last_day=L, thr=thr)
        info.update(nhan=f"CRS >= {thr}", cua_so=f"ngày 0 đến {L}")
        rows_info.append(info)
        print(f"\n{'=' * 78}\nCRS >= {thr}, cửa sổ ngày 0 đến {L}: "
              f"n = {info['n']}, số biến cố = {info['n_event']}, "
              f"loại vì đã đạt ngưỡng trong cửa sổ = {info['n_excluded_reached']}")
        if info["n_event"] < 15:
            print("  Bỏ qua: số biến cố quá ít để ước lượng ổn định.")
            continue

        groups = {
            "lam_sang": F.clinical_only(X_all),
            "xet_nghiem": X_all[[c for c in X_all.columns
                                 if not any(k in c for k in F.CYTOKINE)]],
            "day_du": X_all,
        }
        tr_idx, te_idx = M.stratified_holdout(list(X_all.index), y, 0.7, seed=SEED)

        for gname, Xg in groups.items():
            if Xg.shape[1] == 0:
                continue
            for mname, mdl in M.models(SEED).items():
                auc_cv, auc_sd, oof = M.cv_scores(mdl, Xg, y, seed=SEED)
                t_star = M.youden_threshold(y, oof)
                met = M.metrics(y, oof, t_star)
                lo, hi = M.boot_ci(y, oof, n=N_BOOT, seed=SEED)
                pp = M.perm_p(y, oof, n=N_PERM, seed=SEED)
                rows_cv.append(dict(nhan=f"CRS >= {thr}", cua_so=L, nhom_bien=gname,
                                    mo_hinh=mname, n=info["n"], n_bien_co=info["n_event"],
                                    n_dac_trung=Xg.shape[1], auc_cv=auc_cv, auc_sd=auc_sd,
                                    auc_lo=lo, auc_hi=hi, perm_p=pp, nguong=t_star, **met))
                oof_store[(thr, L, gname, mname)] = oof

            # Kiểm tra một lần trên tập tách ngẫu nhiên có phân tầng
            y_tr, y_te = y.loc[tr_idx], y.loc[te_idx]
            if min(int(y_tr.sum()), int((1 - y_tr).sum())) < 10 or len(np.unique(y_te)) < 2:
                continue
            for mname, mdl in M.models(SEED).items():
                m2 = clone(mdl).fit(Xg.loc[tr_idx], y_tr)
                p_te = m2.predict_proba(Xg.loc[te_idx])[:, 1]
                oof_tr = M.cv_scores(clone(mdl), Xg.loc[tr_idx], y_tr, n_repeat=3, seed=SEED)[2]
                t_star = M.youden_threshold(y_tr, oof_tr)
                met = M.metrics(y.loc[te_idx], p_te, t_star)
                lo, hi = M.boot_ci(y.loc[te_idx], p_te, n=N_BOOT, seed=SEED)
                pp = M.perm_p(y.loc[te_idx], p_te, n=N_PERM, seed=SEED)
                rows_test.append(dict(nhan=f"CRS >= {thr}", cua_so=L, nhom_bien=gname,
                                      mo_hinh=mname, n_train=len(tr_idx), n_test=len(te_idx),
                                      n_bien_co_test=int(y.loc[te_idx].sum()),
                                      auc_lo=lo, auc_hi=hi, perm_p=pp, **met))
                test_store[(thr, L, gname, mname)] = (y.loc[te_idx].values, p_te)

        # m-EASIX như một mốc so sánh theo y văn
        if "m_easix" in X_all.columns and X_all["m_easix"].notna().sum() > 0.8 * len(X_all):
            pe = X_all["m_easix"].fillna(X_all["m_easix"].median()).values
            lo, hi = M.boot_ci(y, pe, n=N_BOOT, seed=SEED)
            rows_cv.append(dict(nhan=f"CRS >= {thr}", cua_so=L, nhom_bien="moc_y_van",
                                mo_hinh="m-EASIX (log10)", n=info["n"],
                                n_bien_co=info["n_event"], n_dac_trung=1,
                                auc_cv=np.nan, auc_sd=np.nan, auc_lo=lo, auc_hi=hi,
                                perm_p=M.perm_p(y, pe, n=N_PERM, seed=SEED),
                                nguong=np.nan, **M.metrics(y, pe, np.median(pe))))

# Phát hiện về thứ tự bản ghi: dùng để biện minh cho cách tách tập
ord_rows = []
for thr in (2, 3):
    _, y_o, _ = F.build(pat, daily, last_day=0, thr=thr)
    d = M.order_dependence(list(y_o.index), y_o)
    d["nhan"] = f"CRS >= {thr}"
    ord_rows.append(d)
ordt = pd.DataFrame(ord_rows)
ordt.to_csv(out / "phu_thuoc_thu_tu.csv", index=False, encoding="utf-8-sig")
print()
print("=" * 78)
print("PHỤ THUỘC CỦA NHÃN VÀO THỨ TỰ BẢN GHI")
print("=" * 78)
for _, r in ordt.iterrows():
    print(f"  {r['nhan']}: Spearman giữa thứ tự và nhãn = {r['spearman']:.3f} "
          f"(p = {r['p']:.3g}); biến cố theo mười khúc = {r['bien_co_theo_khuc']}")
print("  Vì vậy mọi cách tách tập theo thứ tự bản ghi đều không hợp lệ trên bộ này; "
      "đồ án dùng tách ngẫu nhiên có phân tầng.")

pd.DataFrame(rows_info).to_csv(out / "bai_toan.csv", index=False, encoding="utf-8-sig")
cv = pd.DataFrame(rows_cv)
cv.to_csv(out / "cv_results.csv", index=False, encoding="utf-8-sig")
te = pd.DataFrame(rows_test)
te.to_csv(out / "test_results.csv", index=False, encoding="utf-8-sig")

print("\n" + "=" * 78)
print("KẾT QUẢ KIỂM ĐỊNH CHÉO (5 fold lặp 10 lần), sắp theo AUC")
print("=" * 78)
show = cv.sort_values("auc_cv", ascending=False)[
    ["nhan", "cua_so", "nhom_bien", "mo_hinh", "n", "n_bien_co", "auc_cv", "auc_lo", "auc_hi",
     "perm_p", "recall", "precision", "f1"]]
print(show.head(25).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ------------------------------------------------- giá trị tăng thêm của xét nghiệm
print("\n" + "=" * 78)
print("GIÁ TRỊ TĂNG THÊM CỦA XÉT NGHIỆM THƯỜNG QUY SO VỚI BIẾN LÂM SÀNG")
print("=" * 78)
for thr in (2, 3):
    for L in (0, 1, 2):
        best_ls = cv[(cv.nhan == f"CRS >= {thr}") & (cv.cua_so == L) & (cv.nhom_bien == "lam_sang")]
        best_xn = cv[(cv.nhan == f"CRS >= {thr}") & (cv.cua_so == L) & (cv.nhom_bien == "xet_nghiem")]
        if not len(best_ls) or not len(best_xn):
            continue
        a = best_ls.loc[best_ls.auc_cv.idxmax()]
        b = best_xn.loc[best_xn.auc_cv.idxmax()]
        key_a = (thr, L, "lam_sang", a.mo_hinh)
        key_b = (thr, L, "xet_nghiem", b.mo_hinh)
        X_all, y, _ = F.build(pat, daily, last_day=L, thr=thr)
        d, ci, p = M.delong_like_compare(y, oof_store[key_b], oof_store[key_a], seed=SEED)
        rows_cmp.append(dict(nhan=f"CRS >= {thr}", cua_so=L, mo_hinh_lam_sang=a.mo_hinh,
                             auc_lam_sang=a.auc_cv, mo_hinh_xet_nghiem=b.mo_hinh,
                             auc_xet_nghiem=b.auc_cv, chenh_lech=d, ci_lo=ci[0], ci_hi=ci[1], p=p))
        print(f"  CRS>={thr}, L={L}: lâm sàng {a.auc_cv:.3f} ({a.mo_hinh}) -> "
              f"thêm xét nghiệm {b.auc_cv:.3f} ({b.mo_hinh}); chênh {d:+.3f} "
              f"[{ci[0]:+.3f}, {ci[1]:+.3f}], p = {p:.3f}")
pd.DataFrame(rows_cmp).to_csv(out / "gia_tri_tang_them.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------- hiệu chuẩn và đường cong quyết định
best = cv[cv.nhom_bien != "moc_y_van"].sort_values("auc_cv", ascending=False).iloc[0]
thr_b, L_b = int(best.nhan.split(">=")[1]), int(best.cua_so)
oof_b = oof_store[(thr_b, L_b, best.nhom_bien, best.mo_hinh)]
_, y_b, _ = F.build(pat, daily, last_day=L_b, thr=thr_b)
M.calibration_table(y_b, oof_b).to_csv(out / "hieu_chuan.csv", index=False, encoding="utf-8-sig")
M.decision_curve(y_b, oof_b).to_csv(out / "duong_cong_quyet_dinh.csv", index=False,
                                    encoding="utf-8-sig")
print(f"\nMô hình tốt nhất: {best.mo_hinh}, nhóm {best.nhom_bien}, {best.nhan}, cửa sổ ngày 0 đến "
      f"{L_b}; AUC = {best.auc_cv:.3f} [{best.auc_lo:.3f}, {best.auc_hi:.3f}], p = {best.perm_p:.3f}")
pd.DataFrame([dict(mo_hinh=best.mo_hinh, nhom_bien=best.nhom_bien, nhan=best.nhan,
                   cua_so=L_b, auc=best.auc_cv, auc_lo=best.auc_lo, auc_hi=best.auc_hi,
                   perm_p=best.perm_p, nguong=best.nguong)]).to_csv(
    out / "mo_hinh_tot_nhat.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ phân tích độ nhạy
print("\n" + "=" * 78)
print("PHÂN TÍCH ĐỘ NHẠY: ĐẶT CÁC Ô BẤT KHẢ THI THÀNH THIẾU")
print("=" * 78)
daily_s = daily.copy()
mask = plausibility_mask(daily_s)
daily_s = daily_s.mask(mask)
daily_s["day"] = daily["day"].values
daily_s["patient_id"] = daily["patient_id"].values
daily_s["crs_day"] = daily["crs_day"].values
sens = []
for thr in (2, 3):
    for L in (0, 1, 2):
        Xs, ys, inf_s = F.build(pat, daily_s, last_day=L, thr=thr)
        if inf_s["n_event"] < 15:
            continue
        sub = cv[(cv.nhan == f"CRS >= {thr}") & (cv.cua_so == L) & (cv.nhom_bien == "xet_nghiem")]
        if not len(sub):
            continue
        mname = sub.loc[sub.auc_cv.idxmax(), "mo_hinh"]
        Xg = Xs[[c for c in Xs.columns if not any(k in c for k in F.CYTOKINE)]]
        a, sd, _ = M.cv_scores(M.models(SEED)[mname], Xg, ys, seed=SEED)
        sens.append(dict(nhan=f"CRS >= {thr}", cua_so=L, mo_hinh=mname,
                         auc_chinh=float(sub.auc_cv.max()), auc_do_nhay=a,
                         chenh_lech=a - float(sub.auc_cv.max())))
        print(f"  CRS>={thr}, L={L}, {mname}: chính {sub.auc_cv.max():.3f} -> "
              f"độ nhạy {a:.3f} ({a - sub.auc_cv.max():+.3f})")
pd.DataFrame(sens).to_csv(out / "do_nhay_ngoai_lai.csv", index=False, encoding="utf-8-sig")

np.save(out / "oof_best.npy", oof_b)
print("\nĐã ghi xong results/nv4_pccrs/")
