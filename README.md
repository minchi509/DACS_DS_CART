# Data-driven Analysis and AI Prediction for CAR-T Cell Therapy

Mã nguồn của đồ án cơ sở ngành Khoa học dữ liệu (Trường Đại học Bách Khoa, ĐHQG-HCM), phân tích dữ liệu
thử nghiệm lâm sàng pha I **VinCART**: 16 bệnh nhân bạch cầu cấp dòng lympho B (ALL) và u lympho không Hodgkin
dòng B (NHL) được điều trị bằng tế bào CAR-T nhắm CD19 sản xuất tại chỗ ở Vinmec [1].

```
File Excel gốc → làm sạch, kiểm chứng → phân tích khám phá → dự đoán CRS + SHAP → Latent ODE-LSTM dự báo CAR-T
```

Nội dung chính:

- **Làm sạch có kiểm chứng:** đọc Excel theo từng ô, ghi nhật ký mọi sửa đổi kèm địa chỉ ô gốc; dữ liệu sạch
  phải tính lại khớp 22 chỉ tiêu đã công bố trong [1] thì chương trình mới chạy tiếp.
- **Dự đoán CRS** bằng Logistic Regression, Decision Tree, Random Forest, XGBoost chỉ với 8 biến có trước khi
  truyền; đánh giá bằng leave-one-out, AUC leave-pair-out và kiểm định hoán vị; giá trị Shapley tính chính xác.
- **Latent ODE-LSTM** [2] cài lại trên NumPy (tự viết bộ lấy đạo hàm ngược, kiểm tra bằng sai phân hữu hạn),
  tái hiện thí nghiệm spiral, rồi dự báo số lượng CAR-T ngày 60/90 từ dữ liệu đến ngày 30; so sánh với LOCF,
  GRU, Latent ODE-RNN và mô hình động học của Stein và cộng sự [3]; thử thông tin nền, IL-6, tế bào B và
  bệnh nhân ảo.

> **Dữ liệu không có trong repo.** Đây là dữ liệu thử nghiệm lâm sàng (NCT06027957), chỉ được cung cấp theo
> yêu cầu. Xem [Dữ liệu](#dữ-liệu).


## Dự đoán CRS trên 202 bệnh nhân và kiểm tra trên VinCART (thêm 12/2026)

```bash
python scripts/nv2_quality.py        # hồ sơ chất lượng dữ liệu + hoà hợp 4 nguồn
python scripts/nv3_describe.py       # bảng đặc điểm, phân tích không ngăn, phân cụm
python scripts/nv4_pccrs_crs.py      # mô hình CRS >= 2 và >= 3 (chạy khoảng 17 phút)
python scripts/nv5_pccrs_shap.py     # Shapley chính xác + SHAP + độ ổn định thứ hạng
python scripts/nv6_apply_vin.py      # áp mô hình sang 16 BN VinCART
```

Bộ **pcCRS** (202 BN B-ALL, 1496 ngày đo) là nguồn duy nhất ghi độ CRS theo từng ngày nên tách
được nhãn mức >= 2. Thiết kế cửa sổ quan sát: lấy đặc trưng tới ngày L, dự đoán khởi phát sau
ngày L, loại bệnh nhân đã đạt ngưỡng trong cửa sổ, nên không rò rỉ thời gian.

| Nhãn | Cửa sổ | Nhóm biến | Mô hình | AUC (KTC 95%) |
|---|---|---|---|---|
| CRS >= 2 | N0 | Lâm sàng | Rừng ngẫu nhiên | 0,811 (0,748-0,871) |
| CRS >= 3 | N0-N2 | Đầy đủ | Rừng ngẫu nhiên | **0,859 (0,802-0,916)** |

Nhóm **lâm sàng** chỉ gồm 7 biến mà hồ sơ VinCART đã có sẵn, nên áp được sang Vin ngay. Khi áp
sang 16 BN VinCART (không dòng nào tham gia huấn luyện), AUC giữ được 0,821 cho nhãn CRS >= 2
(p = 0,058; lực kiểm định của cỡ mẫu 16 chỉ là 0,330).

Bổ sung LDH, CRP, tiểu cầu, ferritin chỉ có ích cho nhãn CRS >= 3 (+0,079, p = 0,030), không có
ích cho nhãn >= 2.

**Năm lỗi hệ thống** phát hiện trong bản pcCRS gốc, đáng kể nhất là thứ tự bản ghi mã hoá chính
nhãn cần dự đoán (Spearman 0,714 với nhãn >= 3; sáu phần mười đầu file không có ca nặng nào). Chi
tiết: `results/nv2/pccrs_cleaning_log.csv`.

![Hồ sơ chất lượng dữ liệu](figures/fig_nv2_chatluong.png)

![Kết quả mô hình CRS trên bộ pcCRS](figures/fig_nv4_crs.png)

## Kiểm định ngoài và học chuyển giao cho mô hình dự báo (thêm 12/2026)

```bash
python scripts/nv7_forecast_external.py   # 23 BN dCAR-T, kiểm định ngoài thứ hạng
python scripts/nv8_transfer_forecast.py   # tiền huấn luyện 263 đường cong rồi tinh chỉnh
```

Thứ tự xếp hạng các mô hình ở bài toán chuỗi ngắn lặp lại gần như nguyên vẹn trên đoàn hệ độc lập:
tương quan hạng Spearman giữa hai đoàn hệ **rho = 0,905, p = 0,002** trên 8 mô hình chung, bốn vị
trí đầu trùng khớp theo đúng thứ tự.

Học chuyển giao từ 263 đường cong (40 Stanford + 23 dCAR-T + 200 bệnh nhân ảo), gấp hơn 16 lần dữ
liệu VinCART, **không** cải thiện mô hình Latent ODE nào có ý nghĩa sau hiệu chỉnh Holm. Giới hạn
nằm ở cấu trúc bài toán chứ không ở lượng dữ liệu.

![Kết quả học chuyển giao](figures/fig_nv8_transfer.png)

![Mô tả và khám phá](figures/fig_nv3_mota.png)

## Phân tích lấy dữ liệu Vin làm trung tâm (thêm 12/2026)

Module `src/vincart/vin_core.py` và script `scripts/vin_core_run.py` trả lời những câu hỏi mà
16 bệnh nhân **có đủ sức** trả lời, và nói rõ những câu hỏi mà 16 bệnh nhân **không đủ sức** trả lời.

```bash
python scripts/vin_core_run.py        # ghi vào results/vin_core/
```

Nội dung:

1. **Cửa sổ khởi phát CRS.** 10/13 ca khởi phát trong 48 giờ đầu, trong khi lần đo đầu tiên là
   ngày 3-4. Dùng số liệu ngày 3-7 để "dự đoán" CRS là rò rỉ dữ liệu.
2. **Máu ngoại vi so với tủy xương.** CAR-T: rho = 0,86 (KTC95% 0,69-0,95, bootstrap theo cụm
   bệnh nhân, 30 cặp trên 16 BN). Tế bào B: rho = 0,56, không thay thế được.
3. **Năm giả thuyết nêu trước** về chất lượng sản phẩm, hiệu chỉnh Holm. Tất cả âm tính.
4. **Lui bệnh bền so với tái phát, có hiệu chỉnh Holm.** Bảng cũ trong NV3 báo p thô cho 12
   phép so sánh; sau hiệu chỉnh không biến nào còn ý nghĩa.
5. **Bảng cỡ mẫu.** Cần khoảng 50 ca cho câu hỏi tương quan, 150 ca để kiểm định tỉ lệ CRS nặng.

Trang demo tự chứa: `web/demo.html` (mở trực tiếp bằng trình duyệt). Trang này **có chứa số đo
bệnh nhân**, là tài liệu nội bộ, không tải lên mạng.

Chi tiết rà soát và các lỗi đã sửa: [`BAO_CAO_RA_SOAT.md`](BAO_CAO_RA_SOAT.md).


## So sánh công bằng các mô hình dự báo động học (thêm 12/2026)

```bash
python scripts/forecast_bench_run.py      # ghi vào results/forecast_bench/
```

Bài toán: từ số đo ngày 7 và ngày 14, dự báo CAR-T ngày 21 và ngày 30; leave-one-patient-out
trên 16 BN. Đây là bài toán chuỗi đầu vào ngắn. Bài toán tầm xa (từ 6 mốc tới ngày 30, dự báo
ngày 60 và 90) cho thứ tự xếp hạng ngược lại và được trình bày trong báo cáo.

| Mô hình | Sai số (log10) | KTC 95% |
|---|---|---|
| Tỉ lệ trung bình | **0,2195** | 0,149-0,304 |
| Động học Stein 2019 | 0,2387 | 0,175-0,311 |
| Latent ODE-RNN | 0,2970 | 0,209-0,399 |
| Latent ODE-LSTM | 0,3010 | 0,205-0,407 |
| GRU | 0,4253 | 0,287-0,592 |

Latent ODE-LSTM **không hơn** Latent ODE-RNN (chênh +0,004, p = 0,85), đúng như Bảng 3 của chính
bài báo gợi ý: kiến trúc LSTM chỉ có lợi khi chuỗi dài 365 điểm, còn VinCART chỉ có 9 mốc đo
mỗi bệnh nhân.

Bảng đánh giá 8 nguồn dữ liệu động học CAR-T đã xét: `results/forecast_bench/data_sources.csv`.
Chi tiết: [`BAO_CAO_DUBAO_DONGHOC.md`](BAO_CAO_DUBAO_DONGHOC.md).

## Mục lục

1. [Kết quả chính](#kết-quả-chính)
2. [Cấu trúc repo](#cấu-trúc-repo)
3. [Cài đặt](#cài-đặt)
4. [Dữ liệu](#dữ-liệu)
5. [Chạy lại kết quả](#chạy-lại-kết-quả)
6. [Kiểm tra tính tái lập](#kiểm-tra-tính-tái-lập)
7. [Chạy mã PyTorch gốc của tác giả Latent ODE-LSTM](#chạy-mã-pytorch-gốc-của-tác-giả-latent-ode-lstm)
8. [Tài liệu tham khảo](#tài-liệu-tham-khảo)

## Kết quả chính

**Dự đoán CRS** (13 có, 3 không; 8 biến trước truyền). Không mô hình nào tốt hơn mô hình luôn đoán "có CRS".

| Mô hình | Accuracy | F1 | AUC leave-pair-out | p hoán vị |
|---|---|---|---|---|
| Luôn đoán "có CRS" | 0,812 | 0,897 | 0,500 | - |
| Logistic Regression | 0,688 | 0,815 | 0,051 | 0,98 |
| Decision Tree | 0,562 | 0,719 | 0,368 | 0,77 |
| Random Forest | 0,812 | 0,897 | 0,128 | 0,90 |
| Gradient Boosting (thay XGBoost) | 0,750 | 0,857 | 0,231 | 0,88 |

**Dự báo log10 CAR-T ngày 60/90** (leave-one-patient-out, 16 bệnh nhân, 3 seed). MAE 0,32 nghĩa là sai trung bình khoảng 2 lần.

| Mô hình | MAE (± SD qua seed) |
|---|---|
| LOCF (giữ giá trị ngày 30) | 0,807 |
| Tỉ lệ trung bình | 0,407 |
| Mô hình động học Stein (6 tham số) | 0,325 |
| GRU | 0,499 ± 0,071 |
| Latent ODE-RNN | 0,362 ± 0,047 |
| Latent ODE-RNN + gradient clipping | 0,302 ± 0,012 |
| Latent ODE-LSTM | 0,322 ± 0,002 |
| Latent ODE-LSTM + 300 bệnh nhân ảo | 0,317 ± 0,029 |

- Mọi mô hình Latent ODE tốt hơn LOCF có ý nghĩa (Wilcoxon p ≤ 0,005), nhưng chưa khác "tỉ lệ trung bình"
  có ý nghĩa với 16 bệnh nhân.
- Gradient clipping loại bỏ các lần bùng nổ gradient của ODE-RNN (2/48 lần chạy, chuẩn gradient tới 2,4 × 10⁷);
  ODE-LSTM không bùng nổ (chuẩn lớn nhất 336) và gần như không đổi khi mất 2/5 điểm đầu vào.
- Thêm IL-6 vào thông tin nền hoặc tế bào B làm kênh thứ hai làm kết quả kém đi (MAE 0,39).

| | |
|---|---|
| ![MAE dự báo CAR-T](figures/cart_forecast_mae.png) | ![Chuẩn gradient](figures/cart_forecast_gradnorm.png) |
| MAE theo mô hình, chấm đen là từng seed | Chuẩn gradient lớn nhất mỗi lần huấn luyện |
| ![Spiral](figures/spiral_irregular30.png) | ![So sánh mô hình CRS](figures/crs_model_comparison.png) |
| Spiral 30 điểm không đều: tái tạo và ngoại suy | So sánh 4 mô hình dự đoán CRS |

## Cấu trúc repo

```
DACS_DS_CART/
├── README.md               hướng dẫn này
├── requirements.txt        thư viện cần cài
├── run_all.py              chạy lại toàn bộ theo thứ tự
├── data/README.md          cách đặt file dữ liệu (dữ liệu KHÔNG có trong repo)
├── src/
│   ├── vincart/            làm sạch, kiểm chứng, từ điển dữ liệu, thống kê, EDA, mô hình CRS, Shapley
│   ├── pccrs/              làm sạch bộ pcCRS, xây đặc trưng theo cửa sổ, mô hình CRS, đọc bộ dCAR-T
│   ├── dataqual/           hồ sơ chất lượng dữ liệu, hoà hợp nguồn, công cụ mô tả (dùng chung mọi nguồn)
│   ├── transfer/           CIBMTR, Stanford, dự báo tổng quát hoá theo mốc ngày
│   └── odelstm/            autodiff NumPy, Latent ODE-RNN/LSTM, GRU, spiral, mô hình động học, dự báo CAR-T
├── scripts/                một script cho mỗi bước (xem bảng ở mục Chạy lại kết quả)
│   └── pc_pytorch/         bản vá tối thiểu để chạy mã PyTorch gốc của tác giả
├── notebooks/              01 làm sạch dữ liệu, 02 phân tích khám phá
├── tests/                  kiểm tra đạo hàm bằng sai phân hữu hạn
├── docs/                   rà soát mã nguồn công khai của Latent ODE-LSTM so với bài báo
└── figures/                hình tổng hợp dùng trong README
```

Khi chạy, mọi bảng, hình và log được ghi vào thư mục `results/` (thư mục này không đưa lên GitHub vì chứa số
liệu từng bệnh nhân).

## Cài đặt

Cần **Python 3.10 trở lên**. Không cần GPU, không cần PyTorch.

**Windows (cho người mới):**

1. Cài Python từ <https://www.python.org/downloads/>. Khi cài, **đánh dấu ô "Add python.exe to PATH"**.
2. Tải mã nguồn: bấm nút **Code → Download ZIP** trên trang GitHub rồi giải nén, ví dụ vào `D:\DACS_DS_CART`.
   Nếu đã cài Git: `git clone https://github.com/minchi509/DACS_DS_CART.git`.
3. Mở thư mục đó trong File Explorer, bấm vào thanh địa chỉ, gõ `cmd` rồi Enter để mở cửa sổ dòng lệnh đúng thư mục.
4. Gõ lần lượt từng dòng, mỗi dòng Enter một lần:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
git clone https://github.com/minchi509/DACS_DS_CART.git
cd DACS_DS_CART
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tùy chọn, để đối chiếu với thư viện chuẩn: `pip install xgboost shap jupyter pytest`. Khi có `xgboost`, mô hình
thứ tư dùng XGBoost thật; khi không có, chương trình dùng `GradientBoostingClassifier` với cùng siêu tham số.

Kiểm tra cài đặt (phải in 5 dòng `OK`):

```bash
python tests/test_autograd.py
```

## Dữ liệu

Chép file Excel gốc của nhóm nghiên cứu VinCART (4 sheet, khóa số liệu 14/05/2025) vào thư mục `data/` và đặt
tên là **`cart_raw.xlsx`**. Xem `data/README.md`. File dữ liệu và thư mục `results/` đã được chặn trong
`.gitignore`; nếu tải lên GitHub bằng cách kéo thả trên trình duyệt thì `.gitignore` không có tác dụng, nên
không kéo thả các thư mục này.

## Chạy lại kết quả

Chạy toàn bộ với cấu hình như báo cáo (khoảng 3-5 giờ trên máy 4 nhân):

```bash
python run_all.py
```

Chạy cấu hình kiểm chứng với 500 lần hoán vị và 10 seed (khoảng 8-12 giờ, nên chạy qua đêm):

```bash
python run_all.py --full
```

Chạy riêng một số bước, ví dụ làm sạch và phân tích khám phá: `python run_all.py --only 2 3`.

| Bước | Nội dung | Script | Thời gian ước tính |
|---|---|---|---|
| 0 | Kiểm tra đạo hàm của bộ autodiff | `tests/test_autograd.py` | < 1 phút |
| 1 | Từ điển dữ liệu (77 biến) | `scripts/task1_data_dictionary.py` | < 1 phút |
| 2 | Làm sạch + kiểm chứng 22 chỉ tiêu | `scripts/task2_clean.py` | < 1 phút |
| 3 | Phân tích khám phá (10 biểu đồ, kiểm định) | `scripts/task3_eda.py` | 1-2 phút |
| 4 | Dự đoán CRS + SHAP | `scripts/task4_5_crs_shap.py` | 10-30 phút |
| 10 | SHAP cho nhãn CRS mức ≥ 2 | `scripts/task5_shap_crs_ge2.py` | < 1 phút |
| 11 | Hồ sơ chất lượng dữ liệu + hoà hợp 4 nguồn | `scripts/nv2_quality.py` | < 1 phút |
| 12 | Bảng đặc điểm, phân tích không ngăn, phân cụm | `scripts/nv3_describe.py` | < 1 phút |
| 13 | Mô hình CRS ≥ 2 và ≥ 3 trên bộ pcCRS | `scripts/nv4_pccrs_crs.py` | 15-20 phút |
| 14 | Shapley chính xác + SHAP + độ ổn định thứ hạng | `scripts/nv5_pccrs_shap.py` | 1-2 phút |
| 15 | Áp mô hình pcCRS sang 16 BN VinCART | `scripts/nv6_apply_vin.py` | 1-2 phút |
| 16 | Kiểm định ngoài trên 23 BN dCAR-T | `scripts/nv7_forecast_external.py` | 6-8 phút |
| 17 | Học chuyển giao từ 263 đường cong | `scripts/nv8_transfer_forecast.py` | 9-12 phút |
| 18 | Vẽ hình cho các phần mới | `scripts/make_figures_new.py` | < 1 phút |
| 5 | Spiral: Latent ODE-RNN và Latent ODE-LSTM ± gradient clipping | `scripts/group2_spiral_numpy.py` | 60-80 phút |
| 6 | Dự báo CAR-T ngày 60/90, đủ dữ liệu | `scripts/group2_cart_forecast.py` | 40-50 phút |
| 7, 8 | Dự báo khi thiếu dữ liệu (huấn luyện có và không che điểm) | `scripts/group2_cart_forecast.py --missing` | 2 × 15-20 phút |
| 12 | Mở rộng: IL-6, tế bào B, bệnh nhân ảo | `scripts/group2_cart_forecast.py --extension` | 30-45 phút |
| 9 | So sánh cặp, khoảng tin cậy bootstrap, vẽ hình | `scripts/group2_analyze.py` | < 1 phút |
| 11 | Tạo lại 2 notebook | `scripts/make_notebooks.py` | < 1 phút |
| 13 | Chép hình tổng hợp sang `figures/` | `scripts/collect_figures.py` | < 1 phút |

Phần dự báo CAR-T đọc **file đã làm sạch** `results/task2/cart_cleaned.csv` và `results/task2/cart_patients.csv`
(đầu ra của bước 2), không đọc lại Excel. Có thể thay bằng một bản làm sạch khác cùng định dạng:

```bash
python scripts/group2_cart_forecast.py --input duong_dan/cart_cleaned.csv --tag kiem_tra
python scripts/group2_analyze.py
```

Mở notebook: `jupyter notebook`, chọn thư mục `notebooks`.

**Số vòng khuyến nghị:**

| Phần | Cấu hình mặc định | Khuyến nghị để kiểm chứng | Lý do |
|---|---|---|---|
| Kiểm định hoán vị (dự đoán CRS) | 50 lần, 3 seed | 500 lần, 10 seed | p nhỏ nhất đo được là 1/(số lần + 1) |
| Spiral | 200 chuỗi, 750 vòng, 2 seed | 3 seed; 1000 chuỗi nếu RAM ≥ 16 GB | 1000 chuỗi cần khoảng 7 GB RAM cho mỗi tiến trình |
| Dự báo CAR-T | 400 vòng, 3 seed | 400 vòng, 10 seed | đo độ ổn định huấn luyện qua nhiều lần chạy |
| Bản mở rộng | 3 seed, 300 bệnh nhân ảo | 10 seed | bệnh nhân ảo làm kết quả dao động giữa các seed hơn |

## Kiểm tra tính tái lập

- Làm sạch, phân tích khám phá và các mô hình đơn giản không có ngẫu nhiên nên phải trùng khớp tuyệt đối.
- Logistic Regression, Decision Tree trùng khớp; Random Forest, boosting trùng khớp khi cùng phiên bản
  scikit-learn (đã chạy với 1.9.1).
- Mạng nơ-ron NumPy: cùng seed và cùng phiên bản NumPy cho cùng kết quả; khác phiên bản hoặc CPU có thể lệch ở
  chữ số thập phân thứ 3. Nên so trung bình và độ lệch chuẩn qua các seed.

## Chạy mã PyTorch gốc của tác giả Latent ODE-LSTM

```bash
pip install torch torchdiffeq
git clone https://github.com/CeciliaCoelho/LatentODELSTM
python scripts/pc_pytorch/patch_author_spiral.py LatentODELSTM
```

Script tạo bản sao mã gốc chỉ thêm seed, cờ `--clip` và file log, rồi in ra các lệnh chạy. Kết quả PyTorch
không trùng số với bản NumPy (khác bộ sinh số ngẫu nhiên, khác số chuỗi), chỉ nên so xu hướng. Các điểm khác
nhau giữa mã công khai và bài báo được ghi trong `docs/author_code_review.md`.

## Tài liệu tham khảo

1. L. T. Nguyen et al., "Outcomes of point-of-care manufactured CAR T cell therapy for B cell acute lymphoblastic
   leukemia and non-Hodgkin lymphoma in Vietnam," *Molecular Therapy: Oncology*, 34, 201156, 2026.
   doi:10.1016/j.omton.2026.201156
2. C. Coelho, M. F. P. Costa, L. L. Ferrás, "Enhancing continuous time series modelling with a latent ODE-LSTM
   approach," *Applied Mathematics and Computation*, 475, 128727, 2024. doi:10.1016/j.amc.2024.128727
3. A. M. Stein et al., "Tisagenlecleucel model-based cellular kinetic analysis of chimeric antigen receptor-T
   cells," *CPT: Pharmacometrics & Systems Pharmacology*, 8(5), 285-295, 2019. doi:10.1002/psp4.12388
4. Y. Rubanova, R. T. Q. Chen, D. Duvenaud, "Latent ordinary differential equations for irregularly-sampled time
   series," *NeurIPS*, 2019.
5. A. Airola et al., "An experimental comparison of cross-validation techniques for estimating the area under the
   ROC curve," *Computational Statistics & Data Analysis*, 55(4), 1828-1844, 2011.

## Tác giả

Nguyễn Minh Trí, Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa, ĐHQG-HCM.
Giảng viên hướng dẫn: GS. Phan Thành An; đồng hướng dẫn: TS. Hoàng Thanh Vân.
