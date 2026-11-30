"""Latent ODE-LSTM - Dự báo CAR-T ngày 60/90 từ dữ liệu đến ngày 30 (LOPO, 16 BN).

ĐẦU VÀO: file đã làm sạch results/task2/cart_cleaned.csv (mặc định). Dùng một bản làm sạch độc lập:
    python scripts/group2_cart_forecast.py --input duong_dan/cart_cleaned_nhom.csv
Phần mở rộng (IL-6 nền, kênh tế bào B, bệnh nhân ảo theo Stein et al. 2019):
    python scripts/group2_cart_forecast.py --extension

Chạy như trong báo cáo (3 seed, ~40 phút CPU):
    python scripts/group2_cart_forecast.py
Thí nghiệm thiếu dữ liệu (xóa ngẫu nhiên 2/5 điểm D3-D21 ở BN kiểm tra, dropout 30% khi huấn luyện):
    python scripts/group2_cart_forecast.py --missing
Khuyến nghị trên PC: --seeds 0 1 2 3 4 5 6 7 8 9  (10 seed để đánh giá độ ổn định)

Ngưỡng gradient clipping = 30: bằng trung vị chuẩn gradient của các lần chạy KHÔNG cắt
(29-35), đúng cách chọn ngưỡng theo Pascanu et al. 2013 / Coelho et al. 2024.
"""
import argparse
import json

import common  # noqa: F401
import numpy as np
import pandas as pd
from scipy import stats

from odelstm.cart_forecast import CONFIGS, EXTENSION, lopo, summarize
from vincart.config import OUT_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--input", default=str(OUT_DIR / "task2" / "cart_cleaned.csv"),
                help="file dạng dài đã làm sạch (định dạng của dự án hoặc bản làm sạch độc lập)")
ap.add_argument("--patients", default=str(OUT_DIR / "task2" / "cart_patients.csv"),
                help="bảng 1 dòng/BN (biến nền: chẩn đoán, liều, %CAR+, tuổi, IL-6)")
ap.add_argument("--extension", action="store_true",
                help="chạy phần mở rộng: + IL-6 nền, + kênh tế bào B, + bệnh nhân ảo (Stein 2019)")
ap.add_argument("--tag", default=None, help="hậu tố tên file kết quả")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--niters", type=int, default=400)
ap.add_argument("--missing", action="store_true")
ap.add_argument("--configs", nargs="+", default=None)
ap.add_argument("--train-dropout", type=float, default=0.3,
                help="tỉ lệ xóa ngẫu nhiên điểm đầu vào khi huấn luyện (chỉ dùng với --missing)")
a = ap.parse_args()

out = OUT_DIR / "group2"
out.mkdir(parents=True, exist_ok=True)
tag = ("missing" if a.train_dropout > 0 else "missing_nodropout") if a.missing else "full"
cfgs = a.configs
if a.extension:
    tag = "extension"
    cfgs = cfgs or EXTENSION
if a.tag:
    tag = a.tag
if a.missing and cfgs is None:
    cfgs = ["GRU", "Latent ODE-RNN", "Latent ODE-LSTM", "Latent ODE-LSTM + nền"]
df, drops, kin = lopo(a.input, a.patients, configs=cfgs, seeds=tuple(a.seeds), niters=a.niters,
                 drop_test=2 if a.missing else None, input_dropout=a.train_dropout if a.missing else 0.0)
df.to_csv(out / f"cart_forecast_predictions_{tag}.csv", index=False, encoding="utf-8-sig")
S = summarize(df)
# so sánh cặp với LOCF: sai số tuyệt đối từng BN (trung bình các seed), Wilcoxon ký hạng
per_pat = df.groupby(["model", "patient_id"]).ae.mean().unstack(0)
ref = per_pat["LOCF (giữ D30)"]
S["wilcoxon_p_vs_LOCF"] = [np.nan if m == "LOCF (giữ D30)" else
                           stats.wilcoxon(per_pat[m], ref).pvalue for m in S.index]
S["so_BN_tot_hon_LOCF"] = [(per_pat[m] < ref).sum() for m in S.index]
S.round(4).to_csv(out / f"cart_forecast_summary_{tag}.csv", encoding="utf-8-sig")
kin.to_csv(out / f"kinetic_params_{tag}.csv", index=False, encoding="utf-8-sig")
json.dump(drops, open(out / f"cart_forecast_dropped_points_{tag}.json", "w"), indent=1)
pd.set_option("display.width", 250)
print(S.round(3).to_string())
