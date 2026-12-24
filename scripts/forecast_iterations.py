"""Đo ảnh hưởng của số vòng huấn luyện lên Latent ODE-LSTM.

Hai bài toán:
  vin_d60_d90 : bài toán của bài báo Nhóm 2 trên VinCART: đầu vào D3..D30, dự báo D60, D90,
                leave-one-patient-out (15 BN học, 1 BN kiểm tra), giống cart_forecast.lopo.
  stanford_cv : Stanford, đầu vào D7, D14, dự báo D21, D28, 5-fold theo bệnh nhân (chia như transfer_forecast.py).
Mỗi bài toán chạy với từng số vòng trong --iters và từng seed trong --seeds.
Chạy: python scripts/forecast_iterations.py --iters 400 1000 2000 --seeds 0 1 2 --out results/forecast_iterations.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from odelstm import cart_forecast as cf  # noqa: E402
from transfer import forecast as tf, stanford as st  # noqa: E402

S_IN, S_OUT = np.array([7.0, 14.0]), np.array([21.0, 28.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, nargs="+", default=[400, 1000, 2000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tasks", nargs="+", default=["vin_d60_d90", "stanford_cv"])
    ap.add_argument("--config", default="Latent ODE-LSTM")
    ap.add_argument("--vin_long", default=str(ROOT / "results/task2/cart_cleaned.csv"))
    ap.add_argument("--vin_patients", default=str(ROOT / "results/task2/cart_patients.csv"))
    ap.add_argument("--stanford_patients", default=str(ROOT / "results/stanford/stanford_patients.csv"))
    ap.add_argument("--stanford_long", default=str(ROOT / "results/stanford/stanford_cart_long.csv"))
    ap.add_argument("--out", default=str(ROOT / "results/forecast_iterations.csv"))
    a = ap.parse_args()
    cfg = cf.CONFIGS[a.config]
    rows, t0 = [], time.time()
    if "vin_d60_d90" in a.tasks:
        ids, Yall, Sdf, _ = cf.build_dataset(a.vin_long, a.vin_patients)
        Y = Yall[:, :8, :1]
        S = Sdf[cf.STATIC_COLS].values.astype(float)
        for it in a.iters:
            for sd in a.seeds:
                t1 = time.time()
                for i, p in enumerate(ids):
                    tr = np.arange(len(ids)) != i
                    pr, _ = cf.train_predict(cfg, Y[tr], S[tr], Y[i, :6], S[i], seed=sd, niters=it)
                    rows.append(dict(task="vin_d60_d90", iters=it, seed=sd, patient_id=p, pred1=pr[0], pred2=pr[1],
                                     true1=Y[i, 6, 0], true2=Y[i, 7, 0]))
                print(f"vin it={it} seed={sd} {time.time() - t1:.0f}s", flush=True)
    if "stanford_cv" in a.tasks:
        SP = pd.read_csv(a.stanford_patients, index_col=0)
        M = st.cart_matrix(pd.read_csv(a.stanford_long), SP.index)
        keep = (~np.isnan(M[:, :2])).any(1) & (~np.isnan(M[:, 2:])).any(1)
        S_ids, SY = SP.index[keep].tolist(), M[keep]
        fold = np.random.default_rng(0).permutation(np.arange(len(S_ids)) % 5)
        for it in a.iters:
            for sd in a.seeds:
                t1 = time.time()
                for k in range(5):
                    te, tr = np.where(fold == k)[0], np.where(fold != k)[0]
                    mdl, sc, _ = tf.fit(cfg, SY[tr], S_IN, S_OUT, seed=sd, niters=it)
                    pr = tf.predict(mdl, cfg, SY[te, :2], S_IN, S_OUT, sc)
                    for j, i in enumerate(te):
                        rows.append(dict(task="stanford_cv", iters=it, seed=sd, patient_id=S_ids[i], pred1=pr[j, 0],
                                         pred2=pr[j, 1], true1=SY[i, 2], true2=SY[i, 3]))
                print(f"stanford it={it} seed={sd} {time.time() - t1:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df["ae"] = df[["pred1", "pred2"]].sub(df[["true1", "true2"]].values).abs().mean(1, skipna=True)
    df.to_csv(a.out, index=False)
    s = df.groupby(["task", "iters", "seed"]).ae.mean().groupby(["task", "iters"]).agg(["mean", "std"])
    print(s.round(4).to_string())
    print(f"tổng thời gian {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
