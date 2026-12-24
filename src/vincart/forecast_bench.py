"""So sánh công bằng các mô hình dự báo động học CAR-T trên dữ liệu VinCART.

Bối cảnh
--------
Bài báo nhóm dùng (Coelho, Costa, Ferrás, arXiv 2307.05126) đề xuất Latent ODE-LSTM và
kiểm chứng trên hai bộ dữ liệu thật: chuỗi khí hậu Delhi (1462 điểm, một giá trị mỗi ngày)
và chuỗi cổ phiếu DJIA (3019 điểm). Cả hai đều là MỘT chuỗi dài, lấy mẫu dày và đều.

Bảng 3 của chính bài báo cho thấy Latent ODE-RNN **tốt hơn** Latent ODE-LSTM ở mọi độ dài
chuỗi đầu vào, trừ trường hợp dài nhất (365 điểm). Nói cách khác, kiến trúc LSTM chỉ có lợi
khi chuỗi đủ dài.

Dữ liệu VinCART có tối đa 9 mốc đo mỗi bệnh nhân (ngày 3, 7, 10, 14, 21, 30, 60, 90, 180)
trên 16 bệnh nhân. Stanford có 31 bệnh nhân nhưng chỉ 4 mốc (ngày 7, 14, 21, 28). Cả hai
đều nằm xa dưới ngưỡng mà bài báo chứng minh là có lợi.

Dự đoán nêu TRƯỚC khi chạy, suy ra từ Bảng 3 của bài báo:
  (a) Latent ODE-LSTM sẽ KHÔNG tốt hơn Latent ODE-RNN trên dữ liệu này;
  (b) các mô hình đơn giản và mô hình cơ chế sẽ không thua, thậm chí tốt hơn.

Module này kiểm định hai dự đoán đó bằng so sánh cặp trên cùng bệnh nhân, với khoảng tin cậy
bootstrap lấy mẫu lại theo bệnh nhân và hiệu chỉnh Holm cho họ kiểm định.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Mô hình đơn giản hoặc có cơ chế rõ ràng, không phải mạng nơ-ron
SIMPLE = {"LOCF (giữ điểm cuối)", "Tỉ lệ trung bình", "Trung bình quần thể",
          "Ngoại suy log-tuyến tính", "Mô hình động học (Stein 2019)"}
NEURAL = {"Latent ODE-LSTM", "Latent ODE-LSTM + GC", "Latent ODE-RNN", "GRU"}


def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def _agg(df):
    """Sai số tuyệt đối trung bình của mỗi bệnh nhân, gộp các seed."""
    return df.groupby(["model", "patient_id"]).ae.mean().reset_index()


def mae_table(pred, setting="vin_only", n_boot=4000, seed=0):
    """MAE từng mô hình kèm khoảng tin cậy bootstrap lấy mẫu lại theo bệnh nhân."""
    d = _agg(pred[pred.setting == setting])
    rng = np.random.default_rng(seed)
    ids = np.sort(d.patient_id.unique())
    wide = d.pivot(index="patient_id", columns="model", values="ae").reindex(ids)
    rows = []
    idx = np.arange(len(ids))
    boots = rng.choice(idx, (n_boot, len(ids)), replace=True)
    for m in wide.columns:
        v = wide[m].values
        ok = ~np.isnan(v)
        bs = [np.nanmean(v[b]) for b in boots if ok[b].any()]
        rows.append(dict(mo_hinh=m, n_bn=int(ok.sum()), MAE=float(np.nanmean(v)),
                         lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                         loai="đơn giản / cơ chế" if m in SIMPLE else "mạng nơ-ron"))
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True), wide


def paired(wide, a, b, n_boot=4000, seed=0):
    """Chênh lệch MAE theo cặp trên cùng bệnh nhân: dương nghĩa là a tệ hơn b."""
    if a not in wide.columns or b not in wide.columns:
        return None
    d = (wide[a] - wide[b]).dropna()
    if len(d) < 3:
        return None
    rng = np.random.default_rng(seed)
    bs = rng.choice(d.values, (n_boot, len(d)), replace=True).mean(1)
    # giá trị p hai phía từ hoán vị dấu (kiểm định dấu-hạng dạng bootstrap)
    rs = np.random.default_rng(seed + 1)
    signs = rs.choice([-1.0, 1.0], (n_boot, len(d)))
    null = (signs * d.values).mean(1)
    p = (1 + np.sum(np.abs(null) >= abs(d.mean()))) / (n_boot + 1)
    return dict(a=a, b=b, n_bn=len(d), chenh_lech=float(d.mean()),
                lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float(p))


def test_paper_claims(wide, n_boot=4000, seed=0):
    """Kiểm định hai dự đoán nêu trước, hiệu chỉnh Holm."""
    best_simple = min((m for m in wide.columns if m in SIMPLE),
                      key=lambda m: np.nanmean(wide[m].values))
    tests = [
        ("Dự đoán (a): LSTM không hơn RNN", "Latent ODE-LSTM", "Latent ODE-RNN"),
        ("Dự đoán (b): LSTM không hơn mô hình đơn giản nhất", "Latent ODE-LSTM", best_simple),
        ("Phụ: LSTM+GC so với LSTM", "Latent ODE-LSTM + GC", "Latent ODE-LSTM"),
        ("Phụ: GRU so với mô hình đơn giản nhất", "GRU", best_simple),
    ]
    rows = []
    for ten, a, b in tests:
        r = paired(wide, a, b, n_boot, seed)
        if r:
            r["kiem_dinh"] = ten
            rows.append(r)
    R = pd.DataFrame(rows)
    if len(R):
        R["p_Holm"] = holm(R.p.values)
        R["ket_luan"] = np.where(R.p_Holm >= 0.05, "không khác biệt",
                                 np.where(R.chenh_lech > 0, "a TỆ HƠN b", "a tốt hơn b"))
        R = R[["kiem_dinh", "a", "b", "n_bn", "chenh_lech", "lo", "hi", "p", "p_Holm", "ket_luan"]]
    return R, best_simple


def complexity_vs_error(mae):
    """Gộp theo loại mô hình: mạng nơ-ron có đáng công sức không?"""
    g = mae.groupby("loai").agg(so_mo_hinh=("mo_hinh", "size"), MAE_tot_nhat=("MAE", "min"),
                                MAE_trung_binh=("MAE", "mean")).reset_index()
    return g


# ------------------------------------------------------------------ nguồn dữ liệu

DATA_SOURCES = [
    dict(nguon="VinCART", benh_nhan=16, moc_do_moi_bn="9 (ngày 3-180), cả máu và tủy",
         tiep_can="Đã có", phu_hop="Dùng chính",
         ly_do="Bộ duy nhất có đo song song máu và tủy, có hồ sơ sản xuất từng lô."),
    dict(nguon="Stanford Yescarta (qPCR)", benh_nhan=31, moc_do_moi_bn="4 (ngày 7, 14, 21, 28)",
         tiep_can="Công khai, giấy phép ODC PDDL", phu_hop="Dùng, kiểm định ngoài",
         ly_do="Sản phẩm axi-cel khác loại với Vin, chỉ 4 mốc, nhưng là bộ động học công khai tốt nhất."),
    dict(nguon="Stein 2019, bộ mô phỏng S1", benh_nhan="mô phỏng từ 90 BN thật",
         moc_do_moi_bn="theo mô hình", tiep_can="Công khai, phụ lục bài báo",
         phu_hop="Dùng làm mô hình cơ chế",
         ly_do="Đúng loại sản phẩm tisa-cel như Vin. Dữ liệu từng bệnh nhân thật không công bố."),
    dict(nguon="CIBMTR P-6094", benh_nhan=469, moc_do_moi_bn="0",
         tiep_can="Đã có", phu_hop="Không dùng cho động học",
         ly_do="Không có số đo CAR-T theo thời gian. Chỉ dùng cho bài toán nguy cơ CRS."),
    dict(nguon="ddPCR 141 bệnh nhân (IJMS 2024)", benh_nhan=141,
         moc_do_moi_bn="chỉ công bố phần nhỏ", tiep_can="Phụ lục công khai", phu_hop="Loại",
         ly_do="Phụ lục chỉ chứa dữ liệu thẩm định xét nghiệm (4 BN, 51 mẫu), không phải cả nhóm."),
    dict(nguon="ImmunoCAR Atlas", benh_nhan="43 + 16 bộ gộp", moc_do_moi_bn="không theo thời gian",
         tiep_can="Chưa mở tải", phu_hop="Loại",
         ly_do="Giải trình tự RNA đơn bào, không có số đo lặp theo ngày, không có độ CRS."),
    dict(nguon="ELIANA / ENSIGN qua Vivli và CSDR", benh_nhan="79-97",
         moc_do_moi_bn="nhiều, đúng tisa-cel", tiep_can="Phải xin duyệt, mất nhiều tháng",
         phu_hop="Ghi nhận cho sau này",
         ly_do="Đúng loại sản phẩm nhất, nhưng phân tích chạy trong môi trường bảo mật của họ."),
    dict(nguon="MIMIC-III, PhysioNet", benh_nhan=33798, moc_do_moi_bn="dày",
         tiep_can="Cần đăng ký", phu_hop="Loại",
         ly_do="Dữ liệu hồi sức cấp cứu, không liên quan CAR-T."),
]


def data_source_table():
    return pd.DataFrame(DATA_SOURCES)


# Bảng 3 của bài báo gốc, chép lại để đối chiếu
PAPER_TABLE3 = pd.DataFrame([
    dict(chuoi="7 điểm vào / 7 điểm ra", ODE_RNN=0.025, ODE_LSTM=0.044, ODE_LSTM_GC=0.077),
    dict(chuoi="15 / 15", ODE_RNN=0.030, ODE_LSTM=0.069, ODE_LSTM_GC=0.125),
    dict(chuoi="30 / 30", ODE_RNN=0.096, ODE_LSTM=0.161, ODE_LSTM_GC=0.198),
    dict(chuoi="365 / 60", ODE_RNN=0.245, ODE_LSTM=0.232, ODE_LSTM_GC=0.233),
])
