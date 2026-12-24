"""Kiểm tra src/transfer/forecast.py tái lập đúng kết quả cũ trên VinCART (D3..D30 -> D60, D90).

So từng dự báo Latent ODE-LSTM (3 seed, LOPO 16 BN) với results/group2/cart_forecast_predictions_full.csv.
Dùng: python scripts/transfer_check_adapter.py <out.csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from odelstm import cart_forecast as cf  # noqa: E402
from transfer import forecast as tf  # noqa: E402

ids, Yall, _, _ = cf.build_dataset(str(ROOT / "results/task2/cart_cleaned.csv"),
                                   str(ROOT / "results/task2/cart_patients.csv"))
Y = Yall[:, :8, 0]
cfg = cf.CONFIGS["Latent ODE-LSTM"]
rows = []
for i, p in enumerate(ids):
    tr = np.arange(len(ids)) != i
    for sd in (0, 1, 2):
        model, scaler, _ = tf.fit(cfg, Y[tr], cf.IN_DAYS, cf.OUT_DAYS, seed=sd)
        pr = tf.predict(model, cfg, Y[[i], :6], cf.IN_DAYS, cf.OUT_DAYS, scaler)[0]
        rows.append(dict(patient_id=p, seed=sd, new60=pr[0], new90=pr[1], true60=Y[i, 6], true90=Y[i, 7]))
    print("done", p, flush=True)
new = pd.DataFrame(rows)
old = pd.read_csv(ROOT / "results/group2/cart_forecast_predictions_full.csv")
old = old[old.model == "Latent ODE-LSTM"][["patient_id", "seed", "pred60", "pred90"]]
old["seed"] = old.seed.astype(int)
m = new.merge(old, on=["patient_id", "seed"])
m["maxdiff"] = np.maximum((m.new60 - m.pred60).abs(), (m.new90 - m.pred90).abs())
mae_new = (((m.new60 - m.true60).abs() + (m.new90 - m.true90).abs()) / 2).mean()
print(f"matched rows {len(m)}; max |new - old| = {m.maxdiff.max():.2e}; MAE new = {mae_new:.4f}")
m.to_csv(sys.argv[1], index=False)
