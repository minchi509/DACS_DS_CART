"""Tạo bản sao CÓ CHỈNH SỬA TỐI THIỂU của mã spiral gốc (PyTorch) để chạy trên PC.

Mã gốc: https://github.com/CeciliaCoelho/LatentODELSTM  (không sửa file gốc).
Các thay đổi (mỗi thay đổi kiểm tra chuỗi gốc có tồn tại, nếu không sẽ báo lỗi):
  1. thêm tham số --seed, --clip (0 = không cắt), --nspiral, --log (file CSV);
  2. cố định seed cho numpy và torch;
  3. bật torch.nn.utils.clip_grad_norm_(params, clip) khi --clip > 0 (dòng tác giả để comment);
  4. ghi loss và chuẩn gradient mỗi vòng ra CSV để so với bản NumPy.
Không thay đổi kiến trúc, bộ sinh dữ liệu, siêu tham số.

Dùng:
    git clone https://github.com/CeciliaCoelho/LatentODELSTM
    python scripts/pc_pytorch/patch_author_spiral.py LatentODELSTM
    cd LatentODELSTM
    python patched_latentODE_LSTM_workingSpiral.py --niters 750 --seed 0 --clip 0   --log lstm_s0.csv
    python patched_latentODE_LSTM_workingSpiral.py --niters 750 --seed 0 --clip 2.0 --log lstmgc_s0.csv
    python patched_latentODE_RNN_workingSpiral.py  --niters 750 --seed 0 --clip 0   --log rnn_s0.csv
"""
import sys
from pathlib import Path

REPL = [
    ("parser.add_argument('--train_dir', type=str, default=None)",
     "parser.add_argument('--train_dir', type=str, default=None)\n"
     "parser.add_argument('--seed', type=int, default=0)\n"
     "parser.add_argument('--clip', type=float, default=0.0)\n"
     "parser.add_argument('--nspiral', type=int, default=1000)\n"
     "parser.add_argument('--log', type=str, default='train_log.csv')"),
    ("args = parser.parse_args()",
     "args = parser.parse_args()\nnpr.seed(args.seed)\ntorch.manual_seed(args.seed)\n_log = open(args.log, 'w')\n"
     "_log.write('it,loss,grad_norm\\n')"),
    ("    nspiral = 1000\n", "    nspiral = args.nspiral\n"),
    ("            loss.backward()\n",
     "            loss.backward()\n"
     "            _gn = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in params if p.grad is not None)))\n"
     "            if args.clip > 0:\n"
     "                torch.nn.utils.clip_grad_norm_(params, args.clip)\n"),
    ("            loss_meter.update(loss.item())\n",
     "            loss_meter.update(loss.item())\n"
     "            _log.write(f'{itr},{loss.item()},{_gn}\\n'); _log.flush()\n"),
]


def patch(src: Path, dst: Path):
    t = src.read_text(encoding="utf-8")
    for old, new in REPL:
        if old not in t:
            raise SystemExit(f"Không tìm thấy đoạn mã gốc trong {src.name}: {old!r}")
        t = t.replace(old, new, 1)
    dst.write_text(t, encoding="utf-8")
    print("Đã tạo", dst)


if __name__ == "__main__":
    repo = Path(sys.argv[1] if len(sys.argv) > 1 else "LatentODELSTM")
    for name in ("latentODE_LSTM_workingSpiral.py", "latentODE_RNN_workingSpiral.py"):
        patch(repo / name, repo / f"patched_{name}")
