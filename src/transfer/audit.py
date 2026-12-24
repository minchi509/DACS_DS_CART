"""Kiểm toán trung tâm: so số ca CRS quan sát được với số ca kỳ vọng theo mô hình CIBMTR.

Khác với bài toán xếp hạng (discrimination) cần 500+ bệnh nhân, bài toán này chỉ so TỔNG số ca
nên cỡ mẫu cần nhỏ hơn nhiều. Dùng để trả lời câu hỏi "trung tâm mình có khác chuẩn quốc tế không".
"""
import numpy as np
from scipy import stats


def oe_ratio(y, p, alpha=0.05):
    """Tỉ số quan sát / kỳ vọng với khoảng tin cậy Poisson chính xác cho số ca quan sát.

    y: nhãn thật (0/1) của từng bệnh nhân; p: nguy cơ mô hình dự đoán cho từng bệnh nhân.
    Trả về dict: O, E, oe, lo, hi, p_value (hai phía, theo phân phối Poisson-nhị thức chính xác).
    """
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    O, E = int(y.sum()), float(p.sum())
    lo_o = stats.chi2.ppf(alpha / 2, 2 * O) / 2 if O > 0 else 0.0
    hi_o = stats.chi2.ppf(1 - alpha / 2, 2 * (O + 1)) / 2
    return dict(n=len(y), O=O, E=E, oe=O / E if E > 0 else np.nan,
                lo=lo_o / E if E > 0 else np.nan, hi=hi_o / E if E > 0 else np.nan,
                p_value=poisson_binomial_p(O, p))


def poisson_binomial_p(O, p, n_sim=200000, seed=0):
    """p hai phía: xác suất thấy số ca xa kỳ vọng ít nhất bằng O, khi mỗi BN có nguy cơ riêng p_i.

    Dùng phân phối Poisson-nhị thức (tổng các Bernoulli khác nhau), tính bằng mô phỏng.
    """
    p = np.asarray(p, float)
    rng = np.random.default_rng(seed)
    sim = (rng.random((n_sim, len(p))) < p).sum(1)
    E = p.sum()
    return float(np.mean(np.abs(sim - E) >= abs(O - E)))


def grade_distribution_test(obs, pi, n_sim=200000, seed=0):
    """So cả phân bố độ CRS (không CRS / độ 1-2 / độ >=3) với phân bố tham chiếu pi.

    Dùng nhiều thông tin hơn một ngưỡng nhị phân. Kiểm định tỉ số hợp lý, p tính bằng Monte Carlo.
    LƯU Ý: phép này KHÔNG hiệu chỉnh theo đặc điểm bệnh nhân; nếu nhóm BN nhẹ hơn tham chiếu thì
    khác biệt một phần là do cơ cấu bệnh nhân. Hãy đọc kèm oe_ratio (đã hiệu chỉnh).
    """
    obs = np.asarray(obs, float)
    pi = np.asarray(pi, float) / np.sum(pi)
    n = obs.sum()
    rng = np.random.default_rng(seed)

    def llr(x):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.nansum(np.where(x > 0, x * np.log(x / (n * pi)), 0), axis=-1)

    sim = rng.multinomial(int(n), pi, size=n_sim)
    return dict(n=int(n), observed=obs.astype(int).tolist(), expected=(n * pi).round(2).tolist(),
                p_value=float((llr(sim) >= llr(obs)).mean()))


def power_curve(rate, oe_target, ns, n_sim=20000, alpha=0.05, seed=0):
    """Công suất phát hiện O/E = oe_target, một phía, khi tỉ lệ kỳ vọng là `rate`.

    Trả về list dict(n, expected, power). Dùng để trả lời "trung tâm cần bao nhiêu bệnh nhân".
    """
    rng = np.random.default_rng(seed)
    out = []
    for n in ns:
        E = n * rate
        O = rng.binomial(n, rate * oe_target, n_sim)
        pv = stats.poisson.cdf(O, E) if oe_target < 1 else 1 - stats.poisson.cdf(O - 1, E)
        out.append(dict(n=int(n), expected=round(E, 2), power=float(np.mean(pv < alpha))))
    return out


def net_benefit(y, p, thresholds):
    """Phân tích đường quyết định (decision curve analysis, Vickers & Elkin 2006).

    Lợi ích ròng tại ngưỡng t = (TP - FP * t/(1-t)) / n. So với hai chiến lược mốc:
    can thiệp cho tất cả, và không can thiệp cho ai (lợi ích ròng 0).
    Trả về list dict(threshold, model, treat_all).
    """
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    n = len(y)
    prev = y.mean()
    out = []
    for t in thresholds:
        w = t / (1 - t)
        tp = int(((p >= t) & (y == 1)).sum())
        fp = int(((p >= t) & (y == 0)).sum())
        out.append(dict(threshold=float(t), model=(tp - fp * w) / n,
                        treat_all=prev - (1 - prev) * w, treat_none=0.0))
    return out
