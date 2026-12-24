"""Dự báo CAR-T: học trên Stanford (D7, D14 -> D21, D28), kiểm tra trên VinCART (D7, D14 -> D21, D30).

Ba thiết lập ghi vào cùng một file kết quả (cột `setting`):
  stanford_cv   : 5-fold theo bệnh nhân trong Stanford.
  vin_zeroshot  : mô hình học trên toàn bộ Stanford, dự báo 16 BN VinCART (không học thêm).
  vin_only      : chỉ học trên VinCART, leave-one-patient-out (15 BN học, 1 BN kiểm tra).
  vin_finetune  : học trên Stanford rồi học tiếp 100 vòng trên 15 BN VinCART, kiểm tra BN còn lại.
Dùng: python scripts/transfer_forecast.py <stanford_patients.csv> <stanford_cart_long.csv> <out.csv>
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from odelstm import cart_forecast as cf, kinetics  # noqa: E402
from transfer import forecast as tf, stanford as st  # noqa: E402

SEEDS = (0, 1, 2)
NITERS, FT_ITERS = 400, 100
CONFIGS = ["GRU", "Latent ODE-RNN", "Latent ODE-LSTM", "Latent ODE-LSTM + GC"]
S_IN, S_OUT = np.array([7.0, 14.0]), np.array([21.0, 28.0])
V_OUT = np.array([21.0, 30.0])


def rows_for(setting, name, seed, pids, pred, truth):
    out = []
    for k, p in enumerate(pids):
        out.append(dict(setting=setting, model=name, seed=seed, patient_id=p, pred1=pred[k, 0], pred2=pred[k, 1],
                        true1=truth[k, 0], true2=truth[k, 1]))
    return out


def baselines_and_stein(setting, Ytr, Xte, Tte, pids, in_days, out_days, out_pred):
    rows = []
    preds = {}
    for k in range(len(Xte)):
        for name, pr in tf.baseline_preds(Ytr, Xte[k], in_days, out_days, out_pred).items():
            preds.setdefault(name, []).append(pr)
    pop = kinetics.population(np.r_[in_days, out_days], Ytr)
    st_pred = []
    for k in range(len(Xte)):
        ok = ~np.isnan(Xte[k])
        st_pred.append(kinetics.predict_map(pop, in_days[ok], Xte[k][ok], out_pred)[0])
    preds["Mô hình động học (Stein 2019)"] = st_pred
    for name, pr in preds.items():
        rows += rows_for(setting, name, "-", pids, np.array(pr), Tte)
    return rows


def main():
    global SEEDS, NITERS, FT_ITERS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stanford_patients")
    ap.add_argument("stanford_long")
    ap.add_argument("out")
    ap.add_argument("--niters", type=int, default=NITERS, help="số vòng Adam khi học (mặc định 400)")
    ap.add_argument("--ft_iters", type=int, default=FT_ITERS, help="số vòng tinh chỉnh trên VinCART (mặc định 100)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--vin_long", default=str(ROOT / "results/task2/cart_cleaned.csv"))
    ap.add_argument("--vin_patients", default=str(ROOT / "results/task2/cart_patients.csv"))
    a = ap.parse_args()
    sp, sl, out = a.stanford_patients, a.stanford_long, a.out
    SEEDS, NITERS, FT_ITERS = tuple(a.seeds), a.niters, a.ft_iters
    SP = pd.read_csv(sp, index_col=0)
    SL = pd.read_csv(sl)
    M = st.cart_matrix(SL, SP.index)                       # (68, 4) D7, D14, D21, D28
    keep = (~np.isnan(M[:, :2])).any(1) & (~np.isnan(M[:, 2:])).any(1)
    S_ids, SY = SP.index[keep].tolist(), M[keep]
    print(f"Stanford: {len(S_ids)}/68 BN có >=1 điểm đầu vào và >=1 điểm đích", flush=True)
    ids, Yall, _, _ = cf.build_dataset(a.vin_long, a.vin_patients)
    col = {d: j for j, d in enumerate(cf.ALL_DAYS)}
    VY = Yall[:, [col[7.0], col[14.0], col[21.0], col[30.0]], 0]
    rows = []
    t0 = time.time()
    # ---- 1. Stanford 5-fold
    fold = np.random.default_rng(0).permutation(np.arange(len(S_ids)) % 5)
    for k in range(5):
        te, tr = np.where(fold == k)[0], np.where(fold != k)[0]
        pids = [S_ids[i] for i in te]
        rows += baselines_and_stein("stanford_cv", SY[tr], SY[te, :2], SY[te, 2:], pids, S_IN, S_OUT, S_OUT)
        for name in CONFIGS:
            cfg = cf.CONFIGS[name]
            for sd in SEEDS:
                mdl, sc, _ = tf.fit(cfg, SY[tr], S_IN, S_OUT, seed=sd, niters=NITERS)
                rows += rows_for("stanford_cv", name, sd, pids, tf.predict(mdl, cfg, SY[te, :2], S_IN, S_OUT, sc), SY[te, 2:])
        print(f"stanford fold {k} done {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    # ---- 2. Zero-shot sang VinCART + 4. fine-tune
    rows += baselines_and_stein("vin_zeroshot", SY, VY[:, :2], VY[:, 2:], ids, S_IN, S_OUT, V_OUT)
    pre = {}
    for name in CONFIGS:
        cfg = cf.CONFIGS[name]
        for sd in SEEDS:
            mdl, sc, _ = tf.fit(cfg, SY, S_IN, S_OUT, seed=sd, niters=NITERS)
            pre[(name, sd)] = (mdl, sc)
            rows += rows_for("vin_zeroshot", name, sd, ids, tf.predict(mdl, cfg, VY[:, :2], S_IN, V_OUT, sc), VY[:, 2:])
    print(f"zero-shot done {time.time()-t0:.0f}s", flush=True)
    # ---- 3. VinCART-only LOPO và 4. fine-tune LOPO
    import copy
    for i, p in enumerate(ids):
        tr = np.arange(len(ids)) != i
        rows += baselines_and_stein("vin_only", VY[tr], VY[[i], :2], VY[[i], 2:], [p], S_IN, V_OUT, V_OUT)
        for name in CONFIGS:
            cfg = cf.CONFIGS[name]
            for sd in SEEDS:
                mdl, sc, _ = tf.fit(cfg, VY[tr], S_IN, V_OUT, seed=sd, niters=NITERS)
                rows += rows_for("vin_only", name, sd, [p], tf.predict(mdl, cfg, VY[[i], :2], S_IN, V_OUT, sc), VY[[i], 2:])
                base, sc0 = pre[(name, sd)]
                ft = copy.deepcopy(base)
                ft, _, _ = tf.fit(cfg, VY[tr], S_IN, V_OUT, seed=sd, niters=FT_ITERS, model=ft, scaler=sc0)
                rows += rows_for("vin_finetune", name, sd, [p], tf.predict(ft, cfg, VY[[i], :2], S_IN, V_OUT, sc0), VY[[i], 2:])
        print(f"vin LOPO {p} done {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows)
    df["ae"] = df[["pred1", "pred2"]].sub(df[["true1", "true2"]].values).abs().mean(1, skipna=True)
    df.to_csv(out, index=False)
    print(df.groupby(["setting", "model"]).ae.mean().unstack(0).round(3).to_string())


if __name__ == "__main__":
    main()
