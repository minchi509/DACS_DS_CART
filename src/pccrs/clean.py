"""Làm sạch có kiểm chứng bộ pcCRS (202 bệnh nhân B-ALL, đo hằng ngày ngày 0 đến 17).

Sản phẩm:
    patients   1 dòng/bệnh nhân: đặc điểm nền, nhãn CRS, ngày khởi phát
    daily      1 dòng/bệnh nhân/ngày: 43 chỉ số xét nghiệm, độ CRS trong ngày
    long       dạng dài: patient_id, day, variable, value
    log        nhật ký mọi phát hiện và mọi chỗ sửa, kèm địa chỉ ô gốc
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

# Bốn cột cuối là đặc điểm nền, không đổi theo ngày
BASELINE_COLS = ["problast", "Tumor burden", "dose", "Multiline treatment"]
ID_COLS = ["sex", "age", "Relative date"]

# Tên tiếng Việt rút gọn cho các chỉ số dùng trong mô hình và biểu đồ
LAB_VI = {
    "D-dimer": "D-dimer",
    "Procalcitonin": "Procalcitonin",
    "Type B natriuretic peptide": "BNP",
    "Alpha hydroxybutyrate dehydrogenase": "HBDH",
    "prealbumin": "Prealbumin",
    "Plasma prothrombin time": "PT",
    "Activated partial prothrombin time": "APTT",
    "fibrinogen": "Fibrinogen",
    "red blood cell": "Hồng cầu",
    "hemoglobin": "Hemoglobin",
    "leukocyte": "Bạch cầu",
    "Neutrophil percentage": "Bạch cầu trung tính (tỉ lệ)",
    "Neutrophil count": "Bạch cầu trung tính",
    "Lymphocyte percentage": "Lympho (tỉ lệ)",
    "Lymphocyte count": "Lympho",
    "platelet": "Tiểu cầu",
    "Monocyte percentage": "Mono (tỉ lệ)",
    "Monocyte count": "Mono",
    "sodium": "Natri",
    "potassium": "Kali",
    "chlorine": "Clo",
    "calcium": "Canxi",
    "Uric acid": "Acid uric",
    "glucose": "Glucose",
    "triglyceride": "Triglyceride",
    "albumin": "Albumin",
    "Glutamic pyruvic transaminase": "ALT",
    "Glutamic oxalacetic transaminase": "AST",
    "Alkaline phosphatase": "ALP",
    "gamma glutamyl transpeptidase": "GGT",
    "Lactate dehydrogenase": "LDH",
    "creatinine": "Creatinin",
    "C-reactive protein": "CRP",
    "ferritin": "Ferritin",
    "IL2": "IL-2",
    "IL4": "IL-4",
    "IL6": "IL-6",
    "IL10": "IL-10",
    "TNFα": "TNF-alpha",
    "IFNγ": "IFN-gamma",
    "IL17A": "IL-17A",
}

# Khoảng giá trị khả dĩ về sinh lý, dùng để phát hiện giá trị bất khả thi.
# Nguồn: khoảng tham chiếu thường quy của xét nghiệm huyết học và sinh hoá.
PLAUSIBLE = {
    "hemoglobin": (20, 220),          # g/L
    "red blood cell": (0.5, 8.0),     # 10^12/L
    "leukocyte": (0.0, 400.0),        # 10^9/L
    "platelet": (0.0, 1500.0),        # 10^9/L
    "sodium": (110, 175),             # mmol/L
    "potassium": (1.5, 9.0),          # mmol/L
    "chlorine": (70, 130),            # mmol/L
    "calcium": (1.0, 4.0),            # mmol/L
    "albumin": (10, 60),              # g/L
    "glucose": (1.0, 40.0),           # mmol/L
    "creatinine": (10, 1200),         # µmol/L
    "Neutrophil percentage": (0.0, 1.0),
    "Lymphocyte percentage": (0.0, 1.0),
    "Monocyte percentage": (0.0, 1.0),
    "Lactate dehydrogenase": (80, 20000),   # U/L
    "C-reactive protein": (0.0, 600),       # mg/L
    "ferritin": (5, 500000),                # ng/mL
    "fibrinogen": (0.3, 20),                # g/L
}


def plausibility_mask(daily: pd.DataFrame) -> pd.DataFrame:
    """Mặt nạ True tại những ô nằm ngoài khoảng khả dĩ về sinh lý.

    Dùng cho phân tích độ nhạy: phân tích chính giữ nguyên giá trị như bản gốc để so sánh
    được với công bố, phân tích độ nhạy đặt các ô này thành thiếu.
    """
    m = pd.DataFrame(False, index=daily.index, columns=daily.columns)
    for c, (lo, hi) in PLAUSIBLE.items():
        if c in daily.columns:
            v = pd.to_numeric(daily[c], errors="coerce")
            m[c] = v.notna() & ((v < lo) | (v > hi))
    return m

# Quan hệ số học nội tại: số lượng tuyệt đối = bạch cầu nhân tỉ lệ
ARITHMETIC = [
    ("Neutrophil count", "leukocyte", "Neutrophil percentage"),
    ("Lymphocyte count", "leukocyte", "Lymphocyte percentage"),
    ("Monocyte count", "leukocyte", "Monocyte percentage"),
]

# Biến bị loại khỏi mọi phân tích vì lỗi hệ thống trong bản dữ liệu gốc.
# Lý do cụ thể được ghi trong nhật ký làm sạch và trình bày trong báo cáo.
EXCLUDED = {
    "chlorine": "89 phần trăm số ô nằm ngoài khoảng khả dĩ của ion clo huyết thanh",
    "Neutrophil count": "không nhất quán với tích của bạch cầu và tỉ lệ ở 33 phần trăm số ô",
    "Lymphocyte count": "không nhất quán với tích của bạch cầu và tỉ lệ",
    "Monocyte count": "không nhất quán với tích của bạch cầu và tỉ lệ",
}


def file_digest(path) -> str:
    """Mã băm SHA-256 của file gốc, để bản chạy lại kiểm chứng được dữ liệu đầu vào."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _excel_cell(row_idx: int, col_idx: int) -> str:
    """Địa chỉ ô Excel từ chỉ số dòng (0-based trong bảng dữ liệu) và cột."""
    letters = ""
    n = col_idx + 1
    while n:
        n, rem = divmod(n - 1, 26)
        letters = chr(65 + rem) + letters
    return f"Sheet1!{letters}{row_idx + 3}"   # dòng 1 tiêu đề chung, dòng 2 tên cột


def clean(path):
    """Trả về (patients, daily, long, log, meta)."""
    log = []

    raw = pd.read_excel(path, sheet_name="Sheet1", header=1)
    raw.columns = [str(c).strip() for c in raw.columns]
    n_raw = len(raw)

    # --- 1. Tách bệnh nhân theo mốc ngày trở về 0 -------------------------------
    day = pd.to_numeric(raw["Relative date"], errors="coerce")
    starts = day.diff() <= 0
    starts.iloc[0] = True
    pid_num = starts.cumsum()
    d = raw.copy()
    d["patient_id"] = ["P" + str(i).zfill(3) for i in pid_num]
    d["day"] = day.values
    d["row_excel"] = [_excel_cell(i, 0)[:-len(str(i + 3))] + str(i + 3) for i in range(len(d))]

    log.append(dict(muc="tach_benh_nhan", chi_tiet=(
        f"Bảng gốc {n_raw} dòng, không có cột định danh bệnh nhân. Ranh giới bệnh nhân xác định "
        f"tại các dòng có cột Relative date trở về giá trị nhỏ hơn hoặc bằng dòng trước, "
        f"cho {pid_num.max()} bệnh nhân."), o_excel="Sheet1!C3:C1498"))

    # --- 2. Kiểm tra tính đơn điệu của ngày đo trong từng bệnh nhân --------------
    bad_day = []
    for pid, sub in d.groupby("patient_id"):
        if not sub["day"].is_monotonic_increasing:
            bad_day.append(pid)
    log.append(dict(muc="don_dieu_ngay_do",
                    chi_tiet=f"Số bệnh nhân có ngày đo không tăng đơn điệu: {len(bad_day)}",
                    o_excel="Sheet1!C"))

    # --- 3. Đặc điểm nền phải hằng định trong từng bệnh nhân ---------------------
    for c in BASELINE_COLS + ["age", "sex"]:
        v = pd.to_numeric(d[c], errors="coerce") if c != "sex" else d[c]
        nun = v.groupby(d["patient_id"]).nunique(dropna=True)
        n_bad = int((nun > 1).sum())
        log.append(dict(muc="hang_dinh_dac_diem_nen",
                        chi_tiet=(f"Cột {c}: số bệnh nhân có giá trị không hằng định = {n_bad}. "
                                  f"Giá trị đại diện lấy theo yếu vị của từng bệnh nhân."),
                        o_excel=f"Sheet1!{_excel_cell(0, d.columns.get_loc(c))[7:-1]}"))

    # --- 4. Dòng trùng lặp hoàn toàn --------------------------------------------
    lab_cols = [c for c in LAB_VI if c in d.columns]
    dup = d.duplicated(subset=["patient_id", "day"], keep=False)
    log.append(dict(muc="trung_lap",
                    chi_tiet=f"Số dòng trùng cặp (bệnh nhân, ngày): {int(dup.sum())}",
                    o_excel="Sheet1!A3:AW1498"))

    # --- 5. Giá trị bất khả thi về sinh lý ---------------------------------------
    impossible = []
    for c, (lo, hi) in PLAUSIBLE.items():
        if c not in d.columns:
            continue
        v = pd.to_numeric(d[c], errors="coerce")
        m = v.notna() & ((v < lo) | (v > hi))
        for i in np.where(m.values)[0]:
            impossible.append(dict(patient_id=d["patient_id"].iloc[i], day=d["day"].iloc[i],
                                   variable=c, value=float(v.iloc[i]), khoang=f"[{lo}, {hi}]",
                                   o_excel=_excel_cell(i, d.columns.get_loc(c))))
    imp = pd.DataFrame(impossible)
    log.append(dict(muc="gia_tri_bat_kha_thi",
                    chi_tiet=(f"Số ô nằm ngoài khoảng khả dĩ về sinh lý: {len(imp)}"
                              + (f"; tập trung ở {imp.variable.value_counts().index[0]} "
                                 f"({imp.variable.value_counts().iloc[0]} ô)" if len(imp) else "")),
                    o_excel="nhiều ô, xem pccrs_impossible.csv"))

    # --- 6. Nhất quán số học -----------------------------------------------------
    for out_c, wbc_c, pct_c in ARITHMETIC:
        if not all(x in d.columns for x in (out_c, wbc_c, pct_c)):
            continue
        a = pd.to_numeric(d[out_c], errors="coerce")
        b = pd.to_numeric(d[wbc_c], errors="coerce") * pd.to_numeric(d[pct_c], errors="coerce")
        ok = (a - b).abs() <= (0.05 * b.abs() + 0.01)
        n_chk = int((a.notna() & b.notna()).sum())
        log.append(dict(muc="nhat_quan_so_hoc",
                        chi_tiet=(f"{out_c} = {wbc_c} x {pct_c}: khớp {int(ok.sum())}/{n_chk} ô "
                                  f"với dung sai 5 phần trăm"),
                        o_excel=f"Sheet1!{_excel_cell(0, d.columns.get_loc(out_c))[7:-1]}"))

    # --- 7. Nhãn CRS --------------------------------------------------------------
    d["crs_day"] = pd.to_numeric(d["CRS"], errors="coerce")
    g = d.groupby("patient_id")

    def _onset(sub, thr):
        s = sub.loc[sub["crs_day"] >= thr, "day"]
        return float(s.min()) if len(s) else np.nan

    def _mode(col, numeric=True):
        s = pd.to_numeric(d[col], errors="coerce") if numeric else d[col]
        return s.groupby(d["patient_id"]).agg(
            lambda x: x.mode().iloc[0] if len(x.mode()) else np.nan)

    pat = pd.DataFrame({
        "sex_male": (_mode("sex", numeric=False) == "male").astype(float),
        "age": _mode("age"),
        "problast": _mode("problast"),
        "tumor_burden": _mode("Tumor burden"),
        "dose": _mode("dose"),
        "prior_lines": _mode("Multiline treatment"),
        "n_day": g.size(),
        "day_min": g["day"].min(),
        "day_max": g["day"].max(),
        "crs_max": g["crs_day"].max(),
    })
    pat["crs_any"] = (pat["crs_max"] >= 1).astype(float)
    pat["crs_ge2"] = (pat["crs_max"] >= 2).astype(float)
    pat["crs_ge3"] = (pat["crs_max"] >= 3).astype(float)
    for thr in (1, 2, 3):
        pat[f"onset_ge{thr}"] = [_onset(d[d.patient_id == p], thr) for p in pat.index]
    pat["child"] = (pat["age"] < 18).astype(float)

    log.append(dict(muc="nhan_crs", chi_tiet=(
        f"CRS bất kỳ {int(pat.crs_any.sum())}/{len(pat)}; độ ≥2 {int(pat.crs_ge2.sum())}; "
        f"độ ≥3 {int(pat.crs_ge3.sum())}. Ngày khởi phát độ ≥2 trung vị "
        f"{pat.onset_ge2.median():.0f}."), o_excel="Sheet1!AW3:AW1498"))

    # --- 8. Bảng ngày và bảng dài ---------------------------------------------------
    for c, ly_do in EXCLUDED.items():
        if c in lab_cols:
            lab_cols.remove(c)
            log.append(dict(muc="loai_bien", chi_tiet=f"Loại biến {c}: {ly_do}",
                            o_excel=f"Sheet1!{_excel_cell(0, d.columns.get_loc(c))[7:-1]}"))

    daily = d[["patient_id", "day", "crs_day"] + lab_cols].copy()
    for c in lab_cols:
        daily[c] = pd.to_numeric(daily[c], errors="coerce")
    n_impl = int(plausibility_mask(daily).values.sum())
    log.append(dict(muc="gia_tri_bat_kha_thi_sau_loai", chi_tiet=(
        f"Sau khi loại các biến hỏng, còn {n_impl} ô nằm ngoài khoảng khả dĩ "
        f"({100 * n_impl / daily[lab_cols].notna().values.sum():.2f} phần trăm số ô có giá trị). "
        f"Phân tích chính giữ nguyên các ô này để so sánh được với công bố gốc; phân tích độ "
        f"nhạy đặt chúng thành thiếu."), o_excel="nhiều ô"))
    long = daily.melt(id_vars=["patient_id", "day", "crs_day"], value_vars=lab_cols,
                      var_name="variable", value_name="value").dropna(subset=["value"])
    long["variable_vi"] = long["variable"].map(LAB_VI)

    meta = dict(n_row_raw=n_raw, n_patient=int(len(pat)), n_lab=len(lab_cols),
                sha256=file_digest(path), n_impossible=len(imp))
    return pat, daily, long, pd.DataFrame(log), imp, meta
