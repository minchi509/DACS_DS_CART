"""Chạy toàn bộ phần Stanford + CIBMTR + kiểm tra VinCART trên máy của bạn, theo cấu hình config.json.

Cách dùng (từ thư mục gốc của repo):
    python pc_run/run_pc.py                      # chạy mọi bước có đủ dữ liệu
    python pc_run/run_pc.py --steps cibmtr       # chỉ chạy một bước
    python pc_run/run_pc.py --config pc_run/config_fast.json
Mỗi bước thiếu file dữ liệu sẽ được bỏ qua kèm thông báo, không làm hỏng các bước khác.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd, log):
    t0 = time.time()
    print("\n>>>", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    dt = time.time() - t0
    log.append(dict(cmd=" ".join(str(c) for c in cmd), seconds=round(dt, 1), ok=r.returncode == 0))
    if r.returncode != 0:
        print(f"!!! bước lỗi (mã {r.returncode}); xem thông báo ở trên", flush=True)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "pc_run" / "config.json"))
    ap.add_argument("--steps", nargs="+",
                    default=["stanford_clean", "stanford_crs", "cibmtr", "cibmtr_vin", "audit", "extras",
                             "forecast", "iterations", "check"])
    a = ap.parse_args()
    c = json.load(open(a.config, encoding="utf-8"))
    d = {k: ROOT / v for k, v in c["data"].items()}
    res = ROOT / c["results_dir"]
    res.mkdir(parents=True, exist_ok=True)
    stan = res / "stanford"
    cib = res / "cibmtr_private"
    log = []
    vin_ok = d["vin_long"].exists() and d["vin_patients"].exists()
    stan_raw_ok = d["stanford_discovery"].exists() and d["stanford_validation"].exists()

    if "stanford_clean" in a.steps:
        if stan_raw_ok:
            run([PY, "scripts/stanford_clean.py", d["stanford_discovery"], d["stanford_validation"],
                 d["stanford_qpcr"] if d["stanford_qpcr"].exists() else "-", stan], log)
        else:
            print("Bỏ qua stanford_clean: thiếu file Yescarta trong data/stanford/")
    if "stanford_crs" in a.steps and (stan / "stanford_patients.csv").exists():
        run([PY, "scripts/stanford_crs.py", stan / "stanford_patients.csv", stan / "crs_icans_external_validation.csv"], log)
    if "cibmtr" in a.steps:
        if d["cibmtr"].exists():
            run([PY, "scripts/cibmtr_crs.py", "--cibmtr", d["cibmtr"], "--out", cib, "--reps", c["cibmtr"]["cv_repeats"],
                 "--n_perm", c["cibmtr"]["n_perm"], "--n_boot", c["cibmtr"]["n_boot"],
                 "--shap_background", c["cibmtr"]["shap_background"]], log)
        else:
            print("Bỏ qua cibmtr: thiếu data/cibmtr/in2001b_all.sas7bdat")
    if "cibmtr_vin" in a.steps and d["cibmtr"].exists() and d["vin_patients"].exists():
        run([PY, "scripts/cibmtr_apply_vin.py", "--cibmtr", d["cibmtr"], "--vin_patients", d["vin_patients"], "--out", cib], log)
    if "audit" in a.steps and d["cibmtr"].exists() and d["vin_patients"].exists():
        run([PY, "scripts/vin_audit.py", "--cibmtr", d["cibmtr"], "--vin_patients", d["vin_patients"],
             "--out", cib], log)
    if "extras" in a.steps and d["cibmtr"].exists():
        run([PY, "scripts/cibmtr_extras.py", "--cibmtr", d["cibmtr"], "--out", cib,
             "--reps", c["cibmtr"]["cv_repeats"]], log)
    if "forecast" in a.steps and vin_ok and (stan / "stanford_patients.csv").exists():
        f = c["forecast"]
        run([PY, "scripts/transfer_forecast.py", stan / "stanford_patients.csv", stan / "stanford_cart_long.csv",
             stan / "forecast_transfer_predictions.csv", "--niters", f["niters"], "--ft_iters", f["ft_iters"],
             "--seeds", *f["seeds"], "--vin_long", d["vin_long"], "--vin_patients", d["vin_patients"]], log)
    if "iterations" in a.steps and vin_ok:
        it = c["iteration_study"]
        run([PY, "scripts/forecast_iterations.py", "--iters", *it["iters"], "--seeds", *it["seeds"],
             "--vin_long", d["vin_long"], "--vin_patients", d["vin_patients"],
             "--stanford_patients", stan / "stanford_patients.csv", "--stanford_long", stan / "stanford_cart_long.csv",
             "--out", res / "forecast_iterations_PRIVATE.csv"], log)
    if "check" in a.steps and vin_ok and (ROOT / "results/group2/cart_forecast_predictions_full.csv").exists():
        run([PY, "scripts/transfer_check_adapter.py", res / "adapter_check_vincart.csv"], log)
    json.dump(log, open(res / "pc_run_log.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\nTóm tắt:")
    for r in log:
        print(f"  [{'OK ' if r['ok'] else 'LỖI'}] {r['seconds']:>8.1f}s  {r['cmd'][:110]}")


if __name__ == "__main__":
    main()
