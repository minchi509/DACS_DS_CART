"""Chạy lại toàn bộ đồ án và ghi nhật ký chính xác số vòng lặp của từng bước.

    python scripts/run_manifest.py            # chạy tất cả
    python scripts/run_manifest.py --only 1 2 # chỉ một số bước

Kết quả: results/run_manifest/manifest.json và manifest.csv, ghi cho từng bước:
thời gian chạy, mã thoát, số vòng lặp, số seed, số lần hoán vị, số lần bootstrap.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "run_manifest"

# Mỗi bước: (số thứ tự, tên, lệnh, mô tả tham số lặp)
STEPS = [
    (0, "Kiểm tra đạo hàm bộ autodiff",
     [sys.executable, "-m", "pytest", "tests/test_autograd.py", "-q"],
     dict(mo_ta="5 phép kiểm tra gradient bằng sai phân hữu hạn", vong_lap="-")),

    (1, "NV2: làm sạch dữ liệu",
     [sys.executable, "scripts/task2_clean.py"],
     dict(mo_ta="đọc Excel theo từng ô, kiểm chứng 22 chỉ tiêu", vong_lap="-")),

    (2, "NV1: từ điển dữ liệu",
     [sys.executable, "scripts/task1_data_dictionary.py"],
     dict(mo_ta="sinh 77 biến, 7 nhóm", vong_lap="-")),

    (3, "NV3: phân tích khám phá",
     [sys.executable, "scripts/task3_eda.py"],
     dict(mo_ta="10 biểu đồ, 12 kiểm định Mann-Whitney", vong_lap="-")),

    (4, "Phân tích riêng dữ liệu Vin",
     [sys.executable, "scripts/vin_core_run.py"],
     dict(mo_ta="so khớp máu với tủy, 5 giả thuyết nêu trước, bảng cỡ mẫu",
          vong_lap="bootstrap theo cụm 2.000 lần; mô phỏng lực kiểm định 4.000 lần")),

    (5, "CIBMTR: mô hình nguy cơ CRS",
     [sys.executable, "scripts/cibmtr_crs.py"],
     dict(mo_ta="469 BN, kiểm định ngoài theo thời gian",
          vong_lap="5-fold lặp 10 lần; hoán vị 200 lần; bootstrap 1.000 lần; "
                   "nền Shapley 12 mẫu")),

    (6, "CIBMTR: áp mô hình sang Vin",
     [sys.executable, "scripts/cibmtr_apply_vin.py"],
     dict(mo_ta="áp mô hình lên 8 BN ALL của Vin", vong_lap="-")),

    (7, "Kiểm toán quan sát trên kỳ vọng",
     [sys.executable, "scripts/vin_audit.py"],
     dict(mo_ta="tỉ số O/E, phân bố độ CRS, bảng lực kiểm định",
          vong_lap="mô phỏng Poisson-nhị thức 200.000 lần")),

    (8, "CIBMTR: phân tích bổ sung",
     [sys.executable, "scripts/cibmtr_extras.py"],
     dict(mo_ta="mô hình thứ bậc, đường cong quyết định, giá trị từng biến",
          vong_lap="5-fold lặp 10 lần")),

    (9, "Latent ODE-LSTM: dự báo CAR-T",
     [sys.executable, "scripts/transfer_forecast.py",
      str(ROOT / "results/stanford/stanford_patients.csv"),
      str(ROOT / "results/stanford/stanford_cart_long.csv"),
      str(ROOT / "results/forecast_bench/rerun_predictions.csv")],
     dict(mo_ta="4 bối cảnh: Stanford 5-fold, zero-shot, Vin LOPO, Vin tinh chỉnh",
          vong_lap="400 vòng Adam mỗi lần khớp; tinh chỉnh thêm 100 vòng; 3 seed")),

    (10, "So sánh các mô hình dự báo",
     [sys.executable, "scripts/forecast_bench_run.py"],
     dict(mo_ta="9 mô hình, so sánh cặp có hiệu chỉnh Holm",
          vong_lap="bootstrap 4.000 lần; hoán vị dấu 4.000 lần")),

    (11, "NV4 và NV5: dự đoán CRS và SHAP trên Vin",
     [sys.executable, "scripts/task4_5_crs_shap.py"],
     dict(mo_ta="4 mô hình, LOO và LPO, Shapley chính xác",
          vong_lap="hoán vị 200 lần; Shapley duyệt đủ 2^8 = 256 tập con")),

    (12, "NV5 bổ sung: SHAP cho nhãn CRS >= 2",
     [sys.executable, "scripts/task5_shap_crs_ge2.py"],
     dict(mo_ta="SHAP cho nhãn hiếm", vong_lap="Shapley 256 tập con")),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="+", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    env = {**os.environ, "PYTHONPATH": f"{ROOT}:{ROOT}/src:{ROOT}/scripts",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "LOKY_MAX_CPU_COUNT": "1"}
    env.pop("PYTHONSAFEPATH", None)

    rows = []
    t_all = time.time()
    for num, ten, cmd, meta in STEPS:
        if a.only and num not in a.only:
            continue
        print(f"\n{'='*70}\n[{num}] {ten}\n{'='*70}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
        dt = time.time() - t0
        tail = (r.stdout or "")[-1200:]
        print(tail, flush=True)
        if r.returncode:
            print("LỖI:", (r.stderr or "")[-1500:], flush=True)
        rows.append(dict(buoc=num, ten=ten, giay=round(dt, 1), ma_thoat=r.returncode,
                         **meta))
        print(f"-> {dt:.1f}s, mã thoát {r.returncode}", flush=True)

    tong = time.time() - t_all
    man = dict(
        may=dict(he_dieu_hanh=platform.platform(), python=platform.python_version(),
                 so_loi_cpu=os.cpu_count()),
        tong_thoi_gian_giay=round(tong, 1),
        cac_buoc=rows,
        tham_so_chung={
            "Random Forest": "300 cây, độ sâu tối đa 3 (Vin) và 4 (CIBMTR)",
            "XGBoost": "100 cây, độ sâu 2, tốc độ học 0,1, lấy mẫu 0,8",
            "Logistic Regression": "tối đa 5.000 vòng lặp tối ưu",
            "Decision Tree": "độ sâu tối đa 2",
            "Latent ODE": "400 vòng Adam, tốc độ học 0,01, không gian ẩn 4 chiều",
            "Spiral": "750 vòng Adam",
            "Bộ giải ODE": "Runge-Kutta bậc 4",
        })
    (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    import pandas as pd
    pd.DataFrame(rows).to_csv(OUT / "manifest.csv", index=False)

    print(f"\n{'='*70}\nTỔNG: {tong/60:.1f} phút")
    print(f"Số bước chạy: {len(rows)}, lỗi: {sum(1 for x in rows if x['ma_thoat'])}")
    print(f"Đã ghi {OUT}/manifest.json và manifest.csv")


if __name__ == "__main__":
    main()
