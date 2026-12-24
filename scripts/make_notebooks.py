"""Tạo 2 notebook nộp theo đề bài từ cùng mã nguồn đã kiểm thử:
    notebooks/01_data_cleaning.ipynb
    notebooks/02_exploratory_data_analysis.ipynb
Chạy:  python scripts/make_notebooks.py        (thêm --check để chạy thử mọi ô code)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SETUP = """import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50)
from vincart.cleaning import clean
from vincart.validate import run_checks
P, L, issues = clean(ROOT / "data" / "cart_raw.xlsx")
print(P.shape, L.shape, issues.shape)"""

NB1 = [
    ("md", "# 01 - Làm sạch dữ liệu VinCART \n\nNotebook gọi các hàm trong `src/vincart/cleaning.py`. "
           "Mỗi giá trị đầu ra đều ghi lại **sheet và ô Excel gốc** (cột `source_sheet`, `source_cell`)."),
    ("code", SETUP),
    ("md", "## 1. Nhật ký các chỗ sửa / mâu thuẫn\nMức `error`: sai chắc chắn đã sửa; `warning`: mâu thuẫn, đã chọn nguồn có nhiều bằng chứng hơn; `info`: chuẩn hóa định dạng."),
    ("code", "issues[['patient_id','sheet','cell','issue','action','severity']]"),
    ("md", "## 2. Dữ liệu bị thiếu (2.1)\nSo sánh số lần đo thực tế với lịch theo dõi. Thiếu ở D180 là do bệnh nhân đã tử vong/tái phát (không ngẫu nhiên) nên **không điền thay thế**."),
    ("code", "pb = L[(L.variable=='cart_count_PB') & (L.day_source=='nominal')]\n"
             "pb.pivot_table(index='patient_id', columns='day', values='value', aggfunc='size').fillna(0).astype(int)"),
    ("code", "L.groupby(['variable','site']).agg(so_dong=('value','size'), duoi_nguong=('censored','sum'),\n"
             "                                  thieu_gia_tri=('value', lambda s: s.isna().sum()))"),
    ("md", "## 3. Sai kiểu dữ liệu (2.2): giá trị dưới ngưỡng phát hiện\n`'< 1.50'` được lưu `value = 1.5`, `censored = 1`, giữ chuỗi gốc ở `raw_value`."),
    ("code", "L[L.censored==1][['patient_id','variable','timepoint','value','raw_value','source_cell','note']].head(12)"),
    ("md", "## 4. Dạng dài (2.3): (patient, day, variable, value)"),
    ("code", "L[['patient_id','day','variable','site','value','unit','censored','day_source','source_cell']].head(15)"),
    ("code", "# bảng rộng kiểu đề bài: Patient | Day | CAR-T | B-cell\n"
             "w = L[L.variable.isin(['cart_count_PB','bcell_count_PB']) & (L.day_source=='nominal')]\n"
             "w.pivot_table(index=['patient_id','day'], columns='variable', values='value').head(12)"),
    ("md", "## 5. Kiểm chứng: tính lại số liệu đã công bố trong bài báo\nNếu mã BN nhầm, ngày đảo hay đơn vị sai thì các số này sẽ lệch; `run_checks` dừng chương trình nếu có chỉ tiêu lệch."),
    ("code", "run_checks(P, L, strict=True)"),
]

NB2 = [
    ("md", "# 02 - Phân tích khám phá : \"Nhìn thấy bệnh nhân\"\n\nChỉ dùng Python + pandas + Matplotlib + thống kê, không dùng AI. "
           "Câu hỏi chính: *Can you find a difference between patients who remained in CR and patients who relapsed?*"),
    ("code", SETUP + "\nfrom vincart import eda\nfrom IPython.display import Image, display\nFIG = ROOT/'results'/'task3'/'figures'"),
    ("md", "## 1. Quỹ đạo CAR-T $C_i(t)$: tự phát hiện đỉnh ngày 10-14 từ dữ liệu"),
    ("code", "display(Image(eda.fig_cart_trajectories(L, P, FIG/'01_cart_trajectory.png')))\neda.peak_day_table(P)"),
    ("md", "## 2. Quỹ đạo tế bào B $B_i(t)$ và ngưỡng bất sản 50 tế bào/µL"),
    ("code", "display(Image(eda.fig_bcell(L, P, FIG/'02_bcell_trajectory.png')))"),
    ("md", "## 3. IL-6 $I_i(t)$: dữ liệu chỉ có theo sự kiện CRS, không đo hằng ngày"),
    ("code", "display(Image(eda.fig_il6(L, P, FIG/'03_il6_events.png')))\neda.il6_paired(P)  # (n, trung vị trước, trung vị khởi phát, p Wilcoxon)"),
    ("md", "## 4. Nhiệt độ $T_i(t)$: chỉ có nhiệt độ cao nhất (13 BN có CRS), nên vẽ theo mức CRS"),
    ("code", "display(Image(eda.fig_temp_by_grade(P, FIG/'04_temp_by_crs_grade.png')))"),
    ("md", "## 5-6. CR bền vững vs tái phát/không đáp ứng: đỉnh, AUC và CAR-T muộn"),
    ("code", "display(Image(eda.fig_peak_outcome(P, FIG/'05_peak_auc_by_outcome.png')))\n"
             "display(Image(eda.fig_late_cart(L, P, FIG/'06_cart_d60_d90_d180_by_outcome.png')))"),
    ("code", "eda.compare_table(P)"),
    ("code", "eda.compare_table(P, P.diagnosis=='ALL')   # chỉ ALL: 5 CR vs 3 tái phát"),
    ("md", "## 7. Biểu đồ bơi: bất sản tế bào B, tái phát, tử vong"),
    ("code", "display(Image(eda.fig_swimmer(L, P, FIG/'07_swimmer_bcell_relapse.png')))\neda.bcell_recovery_fisher(P)"),
    ("md", "## 8. IgG theo thời gian"),
    ("code", "display(Image(eda.fig_igg(L, P, FIG/'08_igg_trajectory.png')))"),
    ("md", "## 9. Ma trận tương quan Spearman"),
    ("code", "display(Image(eda.fig_corr(P, FIG/'09_spearman_matrix.png')))"),
    ("md", "## 10. Kaplan-Meier OS / PFS"),
    ("code", "display(Image(eda.fig_km(P, FIG/'10_kaplan_meier.png')))\neda.km_summary(P)"),
]


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {},
             "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def check(cells):
    """Chạy tuần tự mọi ô code (thay display/Image bằng hàm rỗng) để chắc notebook không lỗi."""
    ns = {}
    for kind, src in cells:
        if kind == "code":
            src = src.replace("from IPython.display import Image, display",
                              "Image = lambda p: p; display = lambda *a, **k: None")
            exec(compile(src, "<cell>", "exec"), ns)


if __name__ == "__main__":
    (ROOT / "notebooks").mkdir(exist_ok=True)
    for name, cells in (("01_data_cleaning.ipynb", NB1), ("02_exploratory_data_analysis.ipynb", NB2)):
        json.dump(nb(cells), open(ROOT / "notebooks" / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if "--check" in sys.argv:
            import os
            os.chdir(ROOT / "notebooks")
            check(cells)
            print("chạy thử OK:", name)
        print("đã tạo", name)
