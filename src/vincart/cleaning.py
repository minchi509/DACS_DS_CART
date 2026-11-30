"""Làm sạch dữ liệu VinCART từ file Excel gốc (4 sheet).

Nguyên tắc
----------
1. Đọc từng ô bằng openpyxl, mỗi giá trị đầu ra đều ghi lại sheet + ô gốc.
2. Ưu tiên dữ liệu Excel; chỉ dùng bài báo [1] khi Excel sai chắc chắn hoặc không có số liệu.
3. Không bao giờ điền 0 vào chỗ thiếu; phân biệt "thiếu" và "không áp dụng".
4. Giá trị dưới ngưỡng phát hiện ("< 1.50") được lưu = ngưỡng, kèm cờ ``censored = 1``.
5. Loại bỏ thông tin định danh (mã hồ sơ bệnh viện, tên viết tắt, ngày tháng cụ thể)
   khỏi các file kết quả; chỉ giữ "số ngày kể từ ngày truyền".

Đầu ra
------
- ``patients``: bảng 1 dòng / bệnh nhân (đặc điểm nền, sản phẩm, biến chứng, kết cục).
- ``long``: bảng dạng dài, 1 dòng / 1 lần đo (patient_id, day, variable, value, ...).
- ``issues``: nhật ký mọi chỗ sửa / mâu thuẫn phát hiện được.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

import numpy as np
import openpyxl
import pandas as pd

from .config import RAW_XLSX, PB_TIMEPOINTS, PATIENTS, ALL_IDS, DATA_LOCK

# ---------------------------------------------------------------------------
# Số liệu sản xuất CAR-T: KHÔNG có trong Excel -> lấy từ Bảng 2 bài báo [1]
# (cột: số ngày nuôi cấy, %CD3+, %CAR+, liều triệu tế bào/kg, %sống, nội độc tố EU/kg,
#  VCN bản sao/tế bào, hiệu lực % tại E:T = 5:1)
# ---------------------------------------------------------------------------
PRODUCT_TABLE2 = {
    #        culture CD3    CAR    dose  viab   endotox  VCN   potency
    "BN01": (12, 99.17, 52.82, 2.09, 90.22, "<0.05", 2.46, 99.99),
    "BN03": (12, 99.49, 67.92, 1.84, 95.45, "<0.05", 2.25, 99.80),
    "BN06": (8, 99.21, 37.95, 1.75, 99.00, "<0.05", 1.82, 99.78),
    "BN07": (8, 99.22, 34.50, 1.33, 91.44, "0.086", 1.69, 99.97),
    "BN09": (8, 99.33, 41.96, 2.09, 98.33, "<0.05", 2.01, 99.99),
    "BN10": (8, 99.24, 49.64, 1.61, 98.47, "<0.05", 2.14, 99.95),
    "BN12": (8, 99.23, 43.34, 1.97, 97.91, "<0.05", 1.82, 99.97),
    "BN17": (8, 99.21, 33.76, 2.05, 98.64, "<0.1", 1.96, 99.91),
    "BN05": (8, 99.39, 43.25, 1.85, 97.46, "<0.05", 1.80, 99.90),
    "BN08": (8, 98.70, 20.20, 0.83, 92.17, "<0.05", 1.87, 99.96),
    "BN11": (8, 99.49, 40.12, 1.81, 98.41, "<0.05", 1.82, 99.96),
    "BN13": (8, 99.40, 25.28, 2.09, 98.14, "<0.05", 1.73, 99.93),
    "BN14": (8, 99.17, 41.13, 1.60, 95.25, "<0.05", 1.78, 99.94),
    "BN15": (8, 99.71, 17.24, 2.17, 96.29, "<0.05", 3.44, 99.83),
    "BN16": (8, 99.36, 42.98, 2.00, 98.18, "<0.05", 2.10, 99.94),
    "BN18": (8, 99.16, 32.80, 1.94, 98.46, "<0.053", 2.04, 99.66),
}
PRODUCT_COLS = ["culture_days", "cd3_pct", "car_pct", "dose_paper", "viability_pct",
                "endotoxin_raw", "vcn", "potency_pct"]


@dataclass
class Log:
    rows: list = field(default_factory=list)

    def add(self, patient, sheet, cell, issue, action, severity="info"):
        self.rows.append(dict(patient_id=patient, sheet=sheet, cell=cell,
                              issue=issue, action=action, severity=severity))

    def frame(self):
        return pd.DataFrame(self.rows)


# ---------------------------------------------------------------------------
# Tiện ích đọc ô
# ---------------------------------------------------------------------------
_LT = re.compile(r"^\s*<\s*([0-9]*[.,]?[0-9]+)\s*$")


def isnull(v):
    return v is None or (not isinstance(v, str) and pd.isna(v))


def parse_number(v):
    """Trả về (value, censored, raw_text).

    - số -> (float, 0, None)
    - "< 1.50" -> (1.5, 1, "< 1.50")   (giá trị thật nằm trong [0, 1.5))
    - chuỗi khác / rỗng -> (nan, 0, raw)
    """
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return np.nan, 0, None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v), 0, None
    s = str(v).strip()
    m = _LT.match(s)
    if m:
        return float(m.group(1).replace(",", ".")), 1, s
    try:
        return float(s.replace(",", ".")), 0, None
    except ValueError:
        return np.nan, 0, s


def parse_date(v):
    """Đọc ngày từ ô Excel: datetime giữ nguyên, chuỗi đọc theo dd/mm/yyyy (hoặc yy)."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, pd.Timestamp):
        return v.date()
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    s = str(v).strip()
    m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})", s)
    if not m:
        return None
    d, mth, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if y < 100:
        y += 2000
    return dt.date(y, mth, d)


def swapped(d):
    """Hoán đổi ngày <-> tháng (lỗi Excel đọc dd/mm thành mm/dd)."""
    if d is None or d.day > 12:
        return None
    return dt.date(d.year, d.day, d.month)


# ---------------------------------------------------------------------------
# Đọc 4 sheet
# ---------------------------------------------------------------------------
def load_workbook(path=RAW_XLSX):
    # data_only=False: giữ công thức để biết ô nào là công thức (DATEDIF ...),
    # các giá trị suy ra từ công thức sẽ được tính lại trong Python.
    return openpyxl.load_workbook(path, data_only=False)


def read_patient_info(wb, log: Log):
    ws = wb["Patient info"]
    rows = []
    for r in range(5, 21):
        pid_bn = ws.cell(r, 4).value
        rows.append(dict(patient_id=pid_bn, hosp_pid=ws.cell(r, 3).value,
                         initials=ws.cell(r, 5).value, diagnosis=ws.cell(r, 6).value,
                         infusion_raw=ws.cell(r, 7).value, infusion_cell=f"G{r}",
                         age_pi=ws.cell(r, 8).value, sex=ws.cell(r, 9).value,
                         age_cell=f"H{r}"))
    return pd.DataFrame(rows)


def read_clinical(wb):
    ws = wb["Clinical Raw data"]
    hdr = {c.column_letter: c.value for c in ws[1]}
    out = []
    for r in range(2, 18):
        rec = {"row": r}
        for col in hdr:
            rec[col] = ws[f"{col}{r}"].value
        out.append(rec)
    return pd.DataFrame(out), hdr


def read_survival(wb):
    ws = wb["Hiệu quảSurvival"]
    hdr = {c.column_letter: c.value for c in ws[2]}
    out = []
    for r in range(3, 19):
        rec = {"row": r}
        for col in hdr:
            rec[col] = ws[f"{col}{r}"].value
        out.append(rec)
    lock = ws["B2"].value.date()
    return pd.DataFrame(out), hdr, lock


# Cột của sheet "CART and B cell follow up"
CART_BLOCKS = {
    # (biến, vị trí, cột đầu, cột cuối, đơn vị gốc)
    "bcell_count_PB": ("PB", "E", "P", "cells/mL"),
    "bcell_pct_PB": ("PB", "Q", "AB", "%"),
    "cart_count_PB": ("PB", "AC", "AL", "cells/µL"),
    "cart_pct_PB": ("PB", "AM", "AV", "%"),
    "bcell_count_BM": ("BM", "AW", "AZ", "cells/mL"),
    "bcell_pct_BM": ("BM", "BA", "BD", "%"),
    "cart_count_BM": ("BM", "BE", "BG", "cells/µL"),
    "cart_pct_BM": ("BM", "BH", "BJ", "%"),
}
TP_DAY = {lab: (day, win) for lab, day, win in PB_TIMEPOINTS}
TP_DAY.update({"Prior apheresis": (None, "trước gạn tách"),
               "Before CAR T infusion": (0, "trước truyền"),
               "Last visit": (None, "lần khám cuối")})


def read_cart_sheet(wb):
    ws = wb["CART and B cell follow up"]
    from openpyxl.utils import column_index_from_string as ci, get_column_letter as gl
    rows = []
    for r in range(6, 25):
        pid = ws.cell(r, 3).value
        label = ws.cell(r, 1).value
        for var, (site, c0, c1, unit) in CART_BLOCKS.items():
            for c in range(ci(c0), ci(c1) + 1):
                col = gl(c)
                tp = ws[f"{col}5"].value
                v = ws[f"{col}{r}"].value
                rows.append(dict(sheet_row=r, row_label=label, hosp_pid=pid,
                                 initials=ws.cell(r, 2).value, diag_sheet=ws.cell(r, 4).value,
                                 variable=var, site=site, timepoint=tp, raw=v,
                                 unit_raw=unit, cell=f"{col}{r}"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Chương trình chính
# ---------------------------------------------------------------------------
def days_between(a, b):
    if a is None or b is None:
        return np.nan
    return (b - a).days


def clean(path=RAW_XLSX):
    log = Log()
    wb = load_workbook(path)
    pinfo = read_patient_info(wb, log)
    clin, chdr = read_clinical(wb)
    surv, shdr, lock = read_survival(wb)
    assert str(lock) == DATA_LOCK

    # ---------- 1. Sửa mã bệnh nhân BN02 -> BN03 ----------
    for df, sheet, col, rowcol in ((clin, "Clinical Raw data", "C", "row"),
                                   (surv, "Hiệu quảSurvival", "C", "row")):
        m = df[col] == "BN02"
        for _, rr in df[m].iterrows():
            log.add("BN03", sheet, f"{col}{rr[rowcol]}",
                    "Mã BN ghi 'BN02' nhưng tên viết tắt, ngày truyền, liều 1,84 và mã hồ sơ "
                    "trùng với BN03 ở sheet Patient info và Bảng 2 của [1]",
                    "Đổi thành BN03", "error")
        df.loc[m, col] = "BN03"

    pinfo = pinfo.set_index("patient_id")
    clin = clin.set_index("C")
    surv = surv.set_index("C")
    assert set(pinfo.index) == set(clin.index) == set(surv.index) == set(PATIENTS)

    # ---------- 2. Ngày truyền ----------
    inf = {}
    for p in PATIENTS:
        d_clin = parse_date(clin.loc[p, "J"])
        d_surv = parse_date(surv.loc[p, "H"])
        d_pi = parse_date(pinfo.loc[p, "infusion_raw"])
        if d_clin != d_surv:
            log.add(p, "Clinical/Survival", "J/H", f"Ngày truyền lệch {d_clin} vs {d_surv}",
                    "Giữ Clinical Raw data (cột J)", "warning")
        if d_pi != d_clin:
            if swapped(d_pi) == d_clin:
                log.add(p, "Patient info", pinfo.loc[p, "infusion_cell"],
                        f"Ngày truyền {d_pi} là ngày {d_clin} bị Excel đảo ngày/tháng",
                        "Lấy ngày ở Clinical Raw data, đã khớp với sheet Survival", "error")
            else:
                log.add(p, "Patient info", pinfo.loc[p, "infusion_cell"],
                        f"Ngày truyền {d_pi} khác {d_clin} (lệch {days_between(d_clin, d_pi)} ngày)",
                        "Lấy ngày ở Clinical Raw data (2 sheet thống nhất)", "warning")
        inf[p] = d_clin

    # ---------- 3. Bảng bệnh nhân ----------
    P = []
    for p in PATIENTS:
        c = clin.loc[p]
        s = surv.loc[p]
        rec = dict(patient_id=p, diagnosis=pinfo.loc[p, "diagnosis"],
                   sex=pinfo.loc[p, "sex"])
        # tuổi: Patient info vs Clinical (AA)
        a_pi, a_cl = pinfo.loc[p, "age_pi"], c["AA"]
        rec["age"] = a_pi
        if a_pi != a_cl:
            log.add(p, "Patient info / Clinical Raw data", f"{pinfo.loc[p,'age_cell']} / AA{c['row']}",
                    f"Tuổi lệch: {a_pi} (Patient info) vs {a_cl} (Clinical)",
                    f"Giữ {a_pi}: trùng bảng tổng hợp sheet Survival và Bảng 1 bài báo (khoảng 5-50)",
                    "warning")
        # số phác đồ trước
        line_raw = c["O"]
        line = int(str(line_raw).split()[0])
        if str(line_raw) != str(line):
            log.add(p, "Clinical Raw data", f"O{c['row']}", f"Ô số phác đồ ghi '{line_raw}'",
                    f"Lấy số {line}, ghi chú 'sau ghép tế bào gốc'", "info")
        if line != s["G"]:
            log.add(p, "Survival", f"G{s['row']}", f"Line lệch {line} vs {s['G']}", "Giữ Clinical")
        rec["prior_lines"] = line
        rec["prior_hsct"] = int("HSTC" in str(line_raw) or "HSCT" in str(line_raw))
        st = str(c["P"]).replace(" ", "")
        rec["disease_status"] = {"relap": "relapsed", "refact": "refractory",
                                 "relap/refac": "relapsed_refractory"}[st]
        rec["refractory"] = int("refac" in st)
        rec["dose_excel"] = float(s["I"])
        # sản phẩm (bài báo)
        prod = dict(zip(PRODUCT_COLS, PRODUCT_TABLE2[p]))
        rec.update(prod)
        if abs(prod["dose_paper"] - rec["dose_excel"]) > 1e-9:
            log.add(p, "Survival", f"I{s['row']}", "Liều lệch với bài báo", "Kiểm tra", "error")
        rec["endotoxin"], rec["endotoxin_censored"], _ = parse_number(prod["endotoxin_raw"])

        # ---------- CRS / ICANS / IL-6 / điều trị ----------
        rec["crs_grade"] = int(c["AB"])
        rec["crs_any"] = int(rec["crs_grade"] >= 1)
        rec["crs_ge2"] = int(rec["crs_grade"] >= 2)
        rec["crs_ge3"] = int(rec["crs_grade"] >= 3)
        rec["crs_onset_day"] = float(c["AD"]) if not isnull(c["AD"]) else np.nan
        if not isnull(c["AC"]) and f"D{int(c['AD'])}" != str(c["AC"]).strip():
            log.add(p, "Clinical", f"AC{c['row']}", "Ngày CRS ở AC và AD không khớp", "Giữ AD")
        dur = c["AE"]
        rec["crs_duration_days"] = float(re.match(r"(\d+)", dur).group(1)) if not isnull(dur) else np.nan
        rec["icans_grade"] = int(c["AL"])
        rec["temp_max"] = float(c["AK"]) if not isnull(c["AK"]) else np.nan
        rec["tocilizumab"] = int(str(c["AM"]).strip().lower() == "có")
        rec["toci_doses"] = float(c["AN"]) if not isnull(c["AN"]) else (0.0 if not rec["tocilizumab"] else np.nan)
        rec["toci_hours_after_crs"] = float(c["AO"]) if not isnull(c["AO"]) else np.nan
        rec["steroid"] = int(str(c["AR"]).strip().lower() == "có")
        for key, col in (("il6_pre", "AF"), ("il6_crs_onset", "AG"), ("il6_pre_toci", "AH"),
                         ("il6_peak", "AI"), ("il6_crs_end", "AJ")):
            v, cens, raw = parse_number(c[col])
            rec[key] = v
            rec[key + "_censored"] = cens
        # thời gian nằm viện
        rec["los_total_days"] = days_between(parse_date(c["H"]), parse_date(c["K"]))
        rec["los_post_infusion_days"] = days_between(inf[p], parse_date(c["K"]))

        # ---------- Đáp ứng & sống còn ----------
        def resp(v):
            if v is None:
                return None
            t = str(v).replace("\x08", "").replace("_x0008_", "").strip().lower()
            if t == "na":
                return "NA"
            if t == "cr":
                return "CR"
            if "tái phát" in t:
                return "relapse"
            if "no response" in t:
                return "no_response"
            if "tử vong" in t:
                return "death"
            return t
        rec["resp_d30"] = resp(s["J"])
        rec["resp_d90"] = resp(s["K"])
        rec["resp_d180"] = resp(s["L"])
        for col in ("K", "L"):
            if "_x0008_" in str(s[col]) or "\x08" in str(s[col]):
                log.add(p, "Survival", f"{col}{s['row']}", "Ô chứa ký tự điều khiển '_x0008_'",
                        "Xóa ký tự lạ", "info")
        relapse = parse_date(s["N"])
        death = parse_date(s["R"])
        rec["relapse_day"] = days_between(inf[p], relapse)
        rec["death_day"] = days_between(inf[p], death)
        rec["death_cause_raw"] = s["M"] if death else None
        lock_d = lock
        last = death if death else lock_d
        rec["followup_days"] = days_between(inf[p], last)
        rec["os_event"] = int(death is not None)
        rec["os_days"] = rec["followup_days"]
        # PFS: tái phát / tiến triển / tử vong; BN05 không đáp ứng -> tiến triển tại D90 (đánh giá PET-CT)
        if relapse is not None:
            rec["pfs_event"], rec["pfs_days"] = 1, rec["relapse_day"]
        elif rec["resp_d90"] == "no_response":
            rec["pfs_event"], rec["pfs_days"] = 1, 90
            log.add(p, "Survival", f"K{s['row']}",
                    "Không có ngày tiến triển; bệnh nhân không đáp ứng (PET-CT D90)",
                    "PFS: sự kiện tại ngày đánh giá D90 (giả định, ghi rõ trong báo cáo)", "warning")
        elif death is not None:
            rec["pfs_event"], rec["pfs_days"] = 1, rec["death_day"]
        else:
            rec["pfs_event"], rec["pfs_days"] = 0, rec["followup_days"]
        # nhóm kết cục (theo bài báo: duy trì CR tại D180 vs tái phát/kháng trị)
        if rec["resp_d90"] == "no_response":
            rec["outcome_group"] = "refractory"
        elif relapse is not None:
            rec["outcome_group"] = "relapse"
        else:
            rec["outcome_group"] = "durable_CR"
        rec["rr_group"] = int(rec["outcome_group"] != "durable_CR")

        # kiểm tra mâu thuẫn ngày tử vong trong ô chữ
        mtxt = str(s["M"])
        mm = re.search(r"(\d{1,2})-([A-Za-z]{3})-(\d{4})", mtxt)
        if mm and death:
            d_txt = dt.datetime.strptime(mm.group(0), "%d-%b-%Y").date()
            if d_txt != death:
                log.add(p, "Survival", f"M{s['row']} / R{s['row']}",
                        f"Ô chữ ghi tử vong {d_txt}, ô ngày ghi {death}",
                        "Giữ ô ngày R (khớp với ngày tái phát và bài báo)", "warning")
        if "covid" in mtxt.lower():
            log.add(p, "Survival", f"M{s['row']}", "Excel ghi tử vong 'do covid'; bài báo [1] ghi "
                    "tử vong do bệnh tiến triển ngày 221", "Giữ ngày tử vong; ghi nhận nguyên nhân mâu thuẫn",
                    "warning")
        # ngày tái phát ở Clinical (AU) để đối chiếu
        au = parse_date(c["AU"]) if not isnull(c["AU"]) else None
        if au is not None and relapse is not None and au != relapse:
            if swapped(au) == relapse:
                log.add(p, "Clinical", f"AU{c['row']}", f"Ngày tái phát {au} bị đảo ngày/tháng",
                        f"Giữ {relapse} (sheet Survival)", "info")
            else:
                log.add(p, "Clinical", f"AU{c['row']}",
                        f"Ngày tái phát {au} (ngày {days_between(inf[p], au)}) khác Survival {relapse} "
                        f"(ngày {rec['relapse_day']})", "Giữ sheet Survival (có công thức tính số ngày)",
                        "warning")
        # baseline IgG
        rec["igg_baseline"] = float(s["AA"])
        # blast tủy trước điều trị (Clinical W, dạng tỉ lệ) -> %
        if p in ALL_IDS:
            b, _, _ = parse_number(c["W"])
            rec["bm_blast_pre_pct"] = b * 100
            bs, _, _ = parse_number(s["AF"])
            if abs(bs - b) > 1e-12:
                log.add(p, "Survival", f"AF{s['row']}", "Blast trước điều trị lệch", "Giữ Clinical")
        else:
            rec["bm_blast_pre_pct"] = np.nan
        rec["bulky"] = int(p == "BN05")
        P.append(rec)
    patients = pd.DataFrame(P).set_index("patient_id")

    # ghi chú mâu thuẫn với bài báo về blast của BN03/BN07
    log.add("BN03/BN07", "Clinical Raw data", "W3, W5",
            "Excel: blast trước điều trị BN03 = 10%, BN07 = 4%; bài báo ghi BN03 4%, BN07 10%",
            "Giữ Excel; ghi chú mâu thuẫn", "warning")
    log.add("ALL", "Survival", "G11:G18",
            "Số phác đồ trước tính từ Excel có trung vị 2,5 ở cả 2 nhóm; Bảng 1 bài báo ghi 3",
            "Giữ Excel; ghi chú mâu thuẫn", "warning")

    # ---------- 4. Dạng dài ----------
    L = []

    def add(p, var, day, value, unit, cens=0, raw=None, src_sheet="", cell="", site="",
            tp_label="", window="", day_source="nominal", note=""):
        L.append(dict(patient_id=p, diagnosis=patients.loc[p, "diagnosis"], variable=var,
                      site=site, timepoint=tp_label, day=day, day_window=window,
                      day_source=day_source, value=value, unit=unit, censored=cens,
                      raw_value=raw, source_sheet=src_sheet, source_cell=cell, note=note))

    # 4a. CAR-T & B cell
    cs = read_cart_sheet(wb)
    pid2bn = {int(v): k for k, v in pinfo["hosp_pid"].items()}
    excl = cs[~cs["hosp_pid"].map(lambda x: x in pid2bn if isinstance(x, (int, float)) else False)]
    for (r, lab, ini), _ in excl.groupby(["sheet_row", "row_label", "initials"]):
        reason = "mẫu sản xuất thử (SXTN)" if str(lab).startswith("SXTN") else \
            "bệnh nhân có sản phẩm không đạt tiêu chuẩn, không thuộc 16 BN phân tích"
        log.add("-", "CART and B cell follow up", f"hàng {r}", f"Dòng '{lab}' ({reason})",
                "Loại khỏi phân tích", "info")
    cs = cs[cs["hosp_pid"].isin(list(pid2bn))].copy()
    cs["patient_id"] = cs["hosp_pid"].map(pid2bn)
    # kiểm tra chẩn đoán
    for p, g in cs.groupby("patient_id"):
        assert g["diag_sheet"].iloc[0] == patients.loc[p, "diagnosis"], p
    for _, rr in cs.iterrows():
        if isnull(rr["raw"]):
            continue
        p = rr["patient_id"]
        v, cens, raw = parse_number(rr["raw"])
        var, unit, note = rr["variable"], rr["unit_raw"], ""
        day, win = TP_DAY[rr["timepoint"]]
        if rr["timepoint"] == "Prior apheresis":
            day_source = "before_apheresis"
            day = np.nan
        elif rr["timepoint"] == "Last visit":
            day_source = "last_visit_unknown_day"
            day = np.nan
        else:
            day_source = "nominal"
        if var.startswith("bcell_count"):
            # đổi tế bào/mL -> tế bào/µL (chia 1000) cho cùng đơn vị với CAR-T
            v, unit = v / 1000.0, "cells/µL"
            note = "đổi từ cells/mL"
        if v == 0 and var.startswith(("bcell", "cart")):
            cens, note = 1, (note + "; " if note else "") + "0 = không phát hiện (dưới ngưỡng)"
        add(p, var, day, v, unit, cens, rr["raw"] if cens else None,
            "CART and B cell follow up", rr["cell"], rr["site"], rr["timepoint"], win,
            day_source, note)

    # 4b. IL-6 theo sự kiện CRS (Clinical AF..AJ)
    for p in PATIENTS:
        c = clin.loc[p]
        on = patients.loc[p, "crs_onset_day"]
        durd = patients.loc[p, "crs_duration_days"]
        th = patients.loc[p, "toci_hours_after_crs"]
        events = [("AF", "pre_infusion", 0.0, "trước truyền (ngày ≤0)", "event_pre"),
                  ("AG", "crs_onset", on, "ngày khởi phát CRS", "event_onset"),
                  ("AH", "pre_tocilizumab", on + th / 24 if not np.isnan(th) else np.nan,
                   "khởi phát CRS + số giờ đến liều toci đầu", "event_toci"),
                  ("AI", "peak", np.nan, "giá trị cao nhất, không ghi ngày", "event_peak"),
                  ("AJ", "crs_end", on + durd if not np.isnan(durd) else np.nan,
                   "khởi phát CRS + thời gian CRS", "event_end")]
        for col, ev, day, how, src in events:
            if isnull(c[col]):
                continue
            v, cens, raw = parse_number(c[col])
            add(p, "il6", day, v, "pg/mL", cens, raw, "Clinical Raw data", f"{col}{c['row']}",
                "plasma", ev, "", src, how)
    # 4c. IgG: baseline + chuỗi "dd/mm/yyyy: giá trị"
    for p in PATIENTS:
        s = surv.loc[p]
        add(p, "igg", 0.0, float(s["AA"]), "mg/dL", 0, None, "Hiệu quảSurvival", f"AA{s['row']}",
            "serum", "baseline", "", "baseline_undated", "giá trị ban đầu, không ghi ngày đo")
        txt = "" if isnull(s["AB"]) else s["AB"]
        for line in str(txt).split("\n"):
            line = line.strip()
            if not line:
                continue
            m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{3,4})\s*:?\s*(.*)$", line)
            d_, m_, y_, val = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4).strip()
            if len(y_) == 3:
                log.add(p, "Survival", f"AB{s['row']}", f"Năm ghi '{y_}' trong '{line}'",
                        "Sửa thành 2024 (nằm giữa 2 lần đo năm 2024)", "warning")
                y_ = "2024"
            dd = dt.date(int(y_), m_, d_)
            if not val:
                log.add(p, "Survival", f"AB{s['row']}", f"Dòng '{line}' không có giá trị",
                        "Bỏ qua (không điền)", "info")
                continue
            v, cens, raw = parse_number(val)
            add(p, "igg", float(days_between(inf[p], dd)), v, "mg/dL", cens, raw,
                "Hiệu quảSurvival", f"AB{s['row']}", "serum", "follow_up", "", "exact_date",
                "ngày đo thực tế")
    # 4d. MRD (ALL) và blast tủy (ALL)
    for p in ALL_IDS:
        c = clin.loc[p]
        for col, day, lab in (("S", 0.0, "pre"), ("T", 30.0, "1 tháng"), ("U", 90.0, "3 tháng"),
                              ("V", 180.0, "6 tháng")):
            raw = c[col]
            if isnull(raw):
                continue
            v, cens, txt = parse_number(raw)
            note = "đơn vị gốc chưa rõ (giữ nguyên số)"
            if np.isnan(v):
                note = f"ô ghi chữ: '{txt}'"
                log.add(p, "Clinical Raw data", f"{col}{c['row']}", f"MRD ghi chữ '{txt}'",
                        "Giữ chuỗi gốc, value = NaN", "info")
            add(p, "mrd", day, v, "unknown", cens, txt, "Clinical Raw data", f"{col}{c['row']}",
                "BM", lab, "", "nominal", note)
        for col, day, lab in (("W", 0.0, "pre"), ("X", 30.0, "1 tháng"), ("Y", 90.0, "3 tháng"),
                              ("Z", 180.0, "6 tháng")):
            raw = c[col]
            if isnull(raw):
                continue
            v, cens, txt = parse_number(raw)
            add(p, "bm_blast", day, v * 100, "%", 0, None, "Clinical Raw data", f"{col}{c['row']}",
                "BM", lab, "", "nominal", "đổi tỉ lệ -> %")
    # 4e. Đặc điểm sản phẩm (ngày 0): Excel thiếu -> Bảng 2 bài báo; liều lấy Excel
    for p in PATIENTS:
        s = surv.loc[p]
        add(p, "dose", 0.0, float(s["I"]), "10^6 cells/kg", 0, None, "Hiệu quảSurvival",
            f"I{s['row']}", "product", "infusion", "", "nominal", "khớp Bảng 2 [1]")
        for var, unit in (("culture_days", "ngày"), ("cd3_pct", "%"), ("car_pct", "%"),
                          ("viability_pct", "%"), ("endotoxin", "EU/kg"), ("vcn", "copies/cell"),
                          ("potency_pct", "%"), ("culture_day_slide", "ngày")):
            if var == "culture_day_slide":
                continue
            raw = patients.loc[p, "endotoxin_raw"] if var == "endotoxin" else patients.loc[p, var]
            v, cens, txt = parse_number(raw)
            add(p, var, 0.0, v, unit, cens, txt, "Bài báo [1] Bảng 2", "-", "product",
                "infusion", "", "nominal", "Excel không có; lấy từ bài báo")
    long = pd.DataFrame(L)
    long = long.sort_values(["patient_id", "variable", "site", "day"], na_position="last")
    long = long.reset_index(drop=True)

    # ---------- 5. Đỉnh CAR-T và đặc trưng tổng hợp ----------
    pb = long[(long.variable == "cart_count_PB") & (long.day_source == "nominal")]
    for p in PATIENTS:
        g = pb[pb.patient_id == p].set_index("day")["value"]
        patients.loc[p, "cart_peak"] = g.max()
        patients.loc[p, "cart_peak_day"] = g.idxmax()
        g30 = g[g.index <= 30].sort_index()
        # diện tích dưới đường cong log10 (quy tắc hình thang, ngày 3-30)
        patients.loc[p, "cart_auc0_30_log"] = np.trapezoid(np.log10(g30.values), g30.index.values)
        patients.loc[p, "cart_auc0_30"] = np.trapezoid(g30.values, g30.index.values)
        for d in (3, 7, 60, 90, 180):
            patients.loc[p, f"cart_d{d}"] = g.get(float(d), np.nan)
    bb = long[(long.variable == "bcell_count_PB")]
    for p in PATIENTS:
        g = bb[bb.patient_id == p]
        pre = g[g.timepoint == "Before CAR T infusion"]["value"]
        aph = g[g.timepoint == "Prior apheresis"]["value"]
        patients.loc[p, "bcell_pre_infusion"] = pre.iloc[0] if len(pre) else np.nan
        patients.loc[p, "bcell_apheresis"] = aph.iloc[0] if len(aph) else np.nan
        gn = g[g.day_source == "nominal"].sort_values("day")
        rec = gn[(gn.day > 0) & (gn.value >= 50)]
        patients.loc[p, "bcell_recovery_day"] = rec["day"].min() if len(rec) else np.nan
        patients.loc[p, "bcell_recovered_by_d180"] = int(len(rec) > 0)
        patients.loc[p, "bcell_aplasia_last_day"] = gn[(gn.day > 0) & (gn.value < 50)]["day"].max()

    issues = log.frame()
    return patients, long, issues


def drop_identifiers(patients: pd.DataFrame) -> pd.DataFrame:
    """Không có cột định danh nào trong bảng; hàm giữ để kiểm tra lại."""
    bad = [c for c in patients.columns if c in ("hosp_pid", "initials", "name")]
    return patients.drop(columns=bad)
