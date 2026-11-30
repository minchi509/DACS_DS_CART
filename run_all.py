"""Chạy lại TOÀN BỘ đồ án theo thứ tự.

    python run_all.py            # cấu hình nhanh, giống hệt kết quả trong báo cáo (khoảng 3-5 giờ CPU)
    python run_all.py --full     # cấu hình khuyến nghị để kiểm chứng (nhiều seed/vòng hơn, lâu hơn)
    python run_all.py --only 1 2 3     # chỉ chạy một số bước

Các bước:
  0  kiểm tra gradient của bộ autodiff NumPy (tests/test_autograd.py)
  1  từ điển dữ liệu
  2  làm sạch dữ liệu + kiểm chứng với số liệu công bố
  3  phân tích khám phá (10 biểu đồ)
  4  dự đoán CRS + giải thích SHAP
  5  Latent ODE-LSTM: spiral (Latent ODE-RNN vs Latent ODE-LSTM ± GC)
  6  Latent ODE-LSTM: dự báo CAR-T ngày 60/90 (đủ dữ liệu)
  7  Latent ODE-LSTM: dự báo CAR-T khi thiếu dữ liệu (huấn luyện có dropout 30%)
  8  Latent ODE-LSTM: thiếu dữ liệu khi kiểm tra, huấn luyện KHÔNG dropout
  12 Latent ODE-LSTM mở rộng: nền IL-6, kênh tế bào B, bệnh nhân ảo (mô hình động học Stein 2019)
  9  Latent ODE-LSTM: phân tích, so sánh cặp, vẽ hình
  10 bổ sung: SHAP cho nhãn CRS >= 2 (chạy ngay sau bước 4)
  11 tạo lại 2 notebook
  13 chép các hình tổng hợp sang figures/ (dùng trong README)

Bước 6, 7, 8, 12 (Latent ODE) đọc file đã làm sạch results/task2/cart_cleaned.csv và cart_patients.csv (đầu ra bước 2).
Bước 3, 4, 10 gọi lại đúng hàm làm sạch vincart.cleaning.clean() trong bộ nhớ (cùng dữ liệu với file CSV).
Muốn kiểm tra bằng một bản làm sạch độc lập (cùng định dạng):
    python scripts/group2_cart_forecast.py --input <file_nhom.csv> --tag nhom_check
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = ROOT / "scripts"

QUICK = {
    0: [S.parent / "tests" / "test_autograd.py"],
    1: [S / "task1_data_dictionary.py"],
    2: [S / "task2_clean.py"],
    3: [S / "task3_eda.py"],
    4: [S / "task4_5_crs_shap.py", "--n-perm", "50", "--seeds", "0", "1", "2"],
    10: [S / "task5_shap_crs_ge2.py"],
    5: [S / "group2_spiral_numpy.py", "--all", "--seeds", "0", "1", "--niters", "750", "--nspiral", "200"],
    6: [S / "group2_cart_forecast.py", "--seeds", "0", "1", "2"],
    7: [S / "group2_cart_forecast.py", "--missing", "--seeds", "0", "1", "2"],
    8: [S / "group2_cart_forecast.py", "--missing", "--train-dropout", "0", "--seeds", "0", "1", "2"],
    12: [S / "group2_cart_forecast.py", "--extension", "--seeds", "0", "1", "2"],
    9: [S / "group2_analyze.py"],
    11: [S / "make_notebooks.py"],
    13: [S / "collect_figures.py"],
}
TEN = [str(i) for i in range(10)]
FULL = dict(QUICK)
FULL[4] = [S / "task4_5_crs_shap.py", "--n-perm", "500", "--seeds", *TEN]
FULL[5] = [S / "group2_spiral_numpy.py", "--all", "--seeds", "0", "1", "2", "--niters", "750", "--nspiral", "200"]
FULL[6] = [S / "group2_cart_forecast.py", "--seeds", *TEN]
FULL[7] = [S / "group2_cart_forecast.py", "--missing", "--seeds", *TEN]
FULL[8] = [S / "group2_cart_forecast.py", "--missing", "--train-dropout", "0", "--seeds", *TEN]
FULL[12] = [S / "group2_cart_forecast.py", "--extension", "--seeds", *TEN]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--only", type=int, nargs="+")
    a = ap.parse_args()
    plan = FULL if a.full else QUICK
    if not (ROOT / "data" / "cart_raw.xlsx").exists():
        sys.exit("Thiếu file dữ liệu: hãy chép file Excel gốc vào data/cart_raw.xlsx (xem data/README.md)")
    for k, cmd in plan.items():
        if a.only and k not in a.only:
            continue
        print(f"\n=== Bước {k}: {' '.join(str(c) for c in cmd)}", flush=True)
        t = time.time()
        subprocess.run([sys.executable, *map(str, cmd)], check=True, cwd=ROOT)
        print(f"=== Bước {k} xong sau {(time.time()-t)/60:.1f} phút", flush=True)
