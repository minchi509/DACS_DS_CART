# Rà soát mã nguồn của tác giả (CeciliaCoelho/LatentODELSTM)

Đối chiếu file `latentODE_LSTM_workingSpiral.py`, `latentODE_RNN_workingSpiral.py`, `nnModels.py`
(commit mặc định trên GitHub, tải ngày 30/11/2026) với bài báo Coelho, Costa, Ferrás (2024),
*Applied Mathematics and Computation* 475, 128727 (bản arXiv 2307.05126).

| # | Điểm phát hiện | Trong mã | Trong bài báo | Hệ quả |
|---|---|---|---|---|
| 1 | Ô LSTM dùng **chung một lớp** `i2h` cho cả 4 thành phần | `c_tilde = i = f = o = sigmoid(self.i2h(combined))` | Công thức (12): 4 bộ trọng số riêng, ô ứng viên dùng `tanh` | Các cổng luôn bằng nhau, ô ứng viên chỉ nhận giá trị (0,1): đây không phải LSTM chuẩn. Ta cài cả hai bản (`lstm_author`, `lstm`). |
| 2 | Ô ứng viên dùng `sigmoid` thay vì `tanh` | như trên | (5), (12): `tanh` | Bộ nhớ C chỉ tăng, không giảm được qua ô ứng viên. |
| 3 | Bộ mã hóa và bộ giải mã dùng **chung** hàm ODE `func` | `RecognitionODELSTM.func = func` (biến toàn cục) | Hình 7, Thuật toán 1-2: hai Neural ODE riêng | Ép `rnn_nhidden = latent_dim = 25`; tham số bị chia sẻ ngoài ý định. |
| 4 | Bộ mã hóa tích phân theo **chỉ số** `[t-1, t]`, luôn thuận chiều, không dùng thời gian thật | `torch.Tensor([t-1, t])` | (11): `ODESolve(f, h_{i-1}, (t_{i-1}, t_i))` | Bộ mã hóa không "nhìn thấy" khoảng cách thời gian, trái với lý do dùng ODE-RNN. |
| 5 | Dữ liệu spiral là **đoạn liên tiếp đều** 100 điểm | `samp_traj = orig_traj[t0_idx:t0_idx + nsample]` | Mục 4.1.2: N = 30, 50, 100, 250 điểm **chọn ngẫu nhiên** (không đều) | Mã công khai không tái hiện được thí nghiệm "lấy mẫu không đều". |
| 6 | Gradient clipping **bị comment** | `#a = torch.nn.utils.clip_grad_norm_(params, 2.0)` | Có mô hình "Latent ODE-LSTM + GC" | Muốn chạy bản GC phải tự bỏ comment; ngưỡng 2,0 rất nhỏ so với chuẩn gradient (~10^3) nên GC cắt ở mọi vòng. |
| 7 | Siêu tham số khác bài báo | `latent_dim = 25`, `--niters 2000` | 4.1.1: 750 epoch; 4.2.1: ẩn 4 nơ-ron | Kết quả phụ thuộc vào cấu hình chọn. |
| 8 | Bài báo chỉ đánh giá spiral **bằng mắt** | không có MSE | Mục 4.1 "qualitative" | Ta bổ sung MSE tái tạo và MSE ngoại suy (so với quỹ đạo thật không nhiễu). |
| 9 | `nnModels.py` gọi `.cuda()` cố định trong `log_normal_pdf` | `const = torch.log(const).cuda()` | - | Lỗi khi chạy trên máy không có GPU (file này không được 2 script spiral dùng). |
| 10 | Vòng `visualize` dùng `c` từ vòng huấn luyện cuối, không khởi tạo lại | `out, h, c = rec.forward(obs, h, c, ...)` với `h` mới nhưng `c` cũ | - | Hình minh họa của bản LSTM dùng bộ nhớ C không sạch. |

**Cách xử lý trong đồ án.** Thí nghiệm A tái hiện đúng mã (giữ cả điểm 1-6); thí nghiệm B làm
theo mô tả của bài báo (LSTM chuẩn, hai ODE riêng, thời gian thật, 30 điểm ngẫu nhiên). Script
`scripts/pc_pytorch/patch_author_spiral.py` tạo bản sao mã gốc chỉ thêm seed, cờ `--clip` và
file log, để chạy bằng PyTorch trên PC và so với bản NumPy.
