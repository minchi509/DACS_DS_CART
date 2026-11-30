"""Latent ODE-LSTM - Thí nghiệm spiral: Latent ODE-RNN vs Latent ODE-LSTM (± gradient clipping), NumPy.

Một lần chạy = 1 cấu hình. Ví dụ:
  python scripts/group2_spiral_numpy.py --encoder lstm_author --clip 2.0 --seed 0
  python scripts/group2_spiral_numpy.py --all          # chạy toàn bộ lưới cấu hình (lâu!)
  python scripts/group2_spiral_numpy.py --summarize    # gom kết quả thành bảng + hình

Tham số mặc định là "bản rút gọn" chạy được trên CPU: 200 chuỗi, 750 vòng (bài báo: 1000 chuỗi,
750 epoch). Trên PC mạnh có thể dùng --nspiral 1000 (cần ~7 GB RAM mỗi tiến trình).
"""
import argparse
import itertools
import json
import subprocess
import sys

import common  # noqa: F401
import numpy as np
import pandas as pd

from odelstm.spiral import run_spiral
from vincart.config import OUT_DIR

OUT = OUT_DIR / "group2" / "spiral"
GRID = {
    # thí nghiệm A: đúng như mã GitHub (chuỗi đều 100 điểm, ô LSTM của tác giả, f dùng chung)
    "A_author": [("rnn", 0), ("lstm_author", 0), ("lstm_author", 2.0)],
    # thí nghiệm B: như mô tả trong bài báo (30 điểm chọn ngẫu nhiên, khoảng thời gian thật, LSTM chuẩn)
    "B_irregular30": [("rnn", 0), ("lstm", 0), ("lstm", 2.0)],
}


def tag(mode, enc, clip, seed):
    return f"{mode}__{enc}__clip{clip:g}__seed{seed}"


def one(args):
    OUT.mkdir(parents=True, exist_ok=True)
    author = args.mode == "A_author"
    res, hist, ex = run_spiral(encoder=args.encoder, clip=args.clip or None, seed=args.seed,
                               niters=args.niters, nspiral=args.nspiral, author_mode=author,
                               n_obs=None if author else 30, lr=args.lr)
    res["mode"] = args.mode
    t = tag(args.mode, args.encoder, args.clip, args.seed)
    json.dump(res, open(OUT / f"{t}.json", "w"), indent=2)
    pd.DataFrame(hist).to_csv(OUT / f"{t}_history.csv", index=False)
    np.savez_compressed(OUT / f"{t}_examples.npz", **ex)
    print(json.dumps(res, indent=2))


def summarize():
    from vincart.plotstyle import C, plt, save, setup
    rows = [json.load(open(f)) for f in sorted(OUT.glob("*.json"))]
    df = pd.DataFrame(rows)
    name = {"rnn": "Latent ODE-RNN", "lstm": "Latent ODE-LSTM", "lstm_author": "Latent ODE-LSTM (ô của tác giả)"}
    df["model"] = df.encoder.map(name) + np.where(df["clip"] > 0, " + GC", "")
    df.to_csv(OUT_DIR / "group2" / "spiral_all_runs.csv", index=False)
    agg = df.groupby(["mode", "model"]).agg(
        n_seeds=("seed", "nunique"), final_loss=("final_loss", "mean"),
        rec_mse=("rec_mse_truth", "mean"), rec_mse_sd=("rec_mse_truth", "std"),
        extrap_mse=("extrap_mse", "mean"), extrap_mse_sd=("extrap_mse", "std"),
        max_gnorm=("max_gnorm", "max"), frac_clipped=("frac_clipped", "mean"),
        diverged=("diverged", "sum")).round(4)
    agg.to_csv(OUT_DIR / "group2" / "spiral_summary.csv")
    print(agg.to_string())
    setup()
    # đường cong huấn luyện + chuẩn gradient
    for mode in df["mode"].unique():
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
        cols = [C["blue"], C["orange"], C["aqua"]]
        for k, mdl in enumerate(sorted(df[df["mode"] == mode].model.unique())):
            sub = df[(df["mode"] == mode) & (df.model == mdl)]
            for j, (_, r) in enumerate(sub.iterrows()):
                h = pd.read_csv(OUT / f"{tag(mode, r.encoder, r['clip'], r.seed)}_history.csv")
                axes[0].plot(h.it, h.loss, color=cols[k], lw=1, alpha=0.8, label=mdl if j == 0 else None)
                axes[1].plot(h.it, h.gnorm, color=cols[k], lw=0.8, alpha=0.7)
        axes[0].set_yscale("log"); axes[1].set_yscale("log")
        axes[0].set_xlabel("Vòng lặp"); axes[1].set_xlabel("Vòng lặp")
        axes[0].set_ylabel("-ELBO (loss)"); axes[1].set_ylabel("Chuẩn gradient (trước khi cắt)")
        fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
        save(fig, OUT_DIR / "group2" / "figures" / f"spiral_training_{mode}.png")
        # ví dụ quỹ đạo
        fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharex=True, sharey=True)
        for ax, mdl in zip(axes, sorted(df[df["mode"] == mode].model.unique())):
            r = df[(df["mode"] == mode) & (df.model == mdl)].sort_values("seed").iloc[0]
            e = np.load(OUT / f"{tag(mode, r.encoder, r['clip'], r.seed)}_examples.npz")
            i = 0
            o = e["orig"][i]
            ax.plot(o[:, 0], o[:, 1], color=C["grid"], lw=3, label="quỹ đạo thật")
            m = e["mask"][i] > 0
            ax.scatter(e["samp"][i][m, 0], e["samp"][i][m, 1], s=5, color=C["ink2"], label="dữ liệu (có nhiễu)")
            ax.plot(e["pred"][i][:, 0], e["pred"][i][:, 1], color=C["blue"], lw=1.6, label="tái tạo")
            ax.plot(e["ext"][i][:, 0], e["ext"][i][:, 1], color=C["orange"], lw=1.6, label="ngoại suy t > 0")
            ax.set_title(f"{mdl}\nMSE tái tạo {r.rec_mse_truth:.2f}, ngoại suy {r.extrap_mse:.2f}", fontsize=7.5)
        axes[0].legend(fontsize=6.5, loc="lower left")
        save(fig, OUT_DIR / "group2" / "figures" / f"spiral_examples_{mode}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="A_author", choices=list(GRID))
    ap.add_argument("--encoder", default="lstm_author", choices=["rnn", "lstm", "lstm_author"])
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--niters", type=int, default=750)
    ap.add_argument("--nspiral", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize()
    elif a.all:
        for mode, cfgs in GRID.items():
            for (enc, clip), sd in itertools.product(cfgs, a.seeds):
                if (OUT / f"{tag(mode, enc, clip, sd)}.json").exists():
                    continue
                subprocess.run([sys.executable, __file__, "--mode", mode, "--encoder", enc, "--clip", str(clip),
                                "--seed", str(sd), "--niters", str(a.niters), "--nspiral", str(a.nspiral)], check=True)
        summarize()
    else:
        one(a)
