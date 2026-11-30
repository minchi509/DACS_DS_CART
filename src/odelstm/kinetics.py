"""Mô hình động học tế bào CAR-T của Stein et al. (2019) và sinh bệnh nhân ảo.

Tài liệu: A. M. Stein et al., "Tisagenlecleucel model-based cellular kinetic analysis of
chimeric antigen receptor-T cells", CPT Pharmacometrics Syst. Pharmacol. 8(5):285-295, 2019,
doi:10.1002/psp4.12388.  Phương trình (1) của bài báo:

    t <  Tmax :  f(t) = Cmax * exp(-rho * (Tmax - t))                     (giai đoạn nhân lên)
    t >= Tmax :  f(t) = Cmax * [ (1 - FB) exp(-alpha (t - Tmax)) + FB exp(-beta (t - Tmax)) ]
                                                                         (co lại + tồn tại)

Tham số được ước lượng trên thang biến đổi theta = [log10 Cmax, log rho, log Tmax, log alpha,
logit FB, log beta]. Phân phối tiên nghiệm (prior) lấy từ Bảng 1 của Stein et al. (giá trị điển
hình và độ biến thiên giữa các cá thể), dùng để ổn định ước lượng khi mỗi BN chỉ có 6-10 điểm đo.

Quy tắc chống rò rỉ: mọi bước ước lượng quần thể và sinh bệnh nhân ảo CHỈ dùng các bệnh nhân
huấn luyện của từng vòng LOPO.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

LN10 = np.log(10.0)
# Bảng 1, Stein et al. 2019: Tmax 9,3 ngày; alpha 0,16/ngày; FB 0,0079; beta 0,0032/ngày;
# rho = ln(fold)/Tmax với fold = 3900 -> 0,89/ngày.  Độ lệch chuẩn giữa cá thể (thang log)
# lấy theo bảng (Tmax 0,38; alpha 0,91; FB 0,8; beta 0,86; fold 2,4 -> rho ~0,5).
PRIOR_MEAN = np.array([np.nan, np.log(0.89), np.log(9.3), np.log(0.16),
                       np.log(0.0079 / (1 - 0.0079)), np.log(0.0032)])
PRIOR_SD = np.array([np.inf, 0.5, 0.38, 0.91, 0.8, 0.86])
NAMES = ["log10_Cmax", "log_rho", "log_Tmax", "log_alpha", "logit_FB", "log_beta"]


def unpack(theta):
    lc, lr, lt, la, lf, lb = theta
    return 10 ** lc, np.exp(lr), np.exp(lt), np.exp(la), 1 / (1 + np.exp(-lf)), np.exp(lb)


def log10_curve(theta, t):
    """log10 f(t) theo phương trình (1) của Stein et al."""
    Cmax, rho, Tmax, alpha, FB, beta = unpack(theta)
    t = np.asarray(t, float)
    up = np.log10(Cmax) - rho * (Tmax - t) / LN10
    s = np.maximum(t - Tmax, 0.0)
    down = np.log10(Cmax) + np.log10((1 - FB) * np.exp(-alpha * s) + FB * np.exp(-beta * s))
    return np.where(t < Tmax, up, down)


def fit_patient(t, y, prior_mean, prior_sd, sigma=0.3):
    """Ước lượng MAP cho 1 BN: tổng bình phương sai số (thang log10) / sigma^2 + phạt lệch prior."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    ok = ~np.isnan(y)
    t, y = t[ok], y[ok]
    pm = prior_mean.copy()
    if np.isnan(pm[0]):
        pm[0] = y.max()
    psd = prior_sd.copy()
    if not np.isfinite(psd[0]):
        psd[0] = 1.0

    def res(th):
        return np.r_[(log10_curve(th, t) - y) / sigma, (th - pm) / psd]
    th0 = pm.copy()
    th0[0] = y.max()
    th0[2] = np.log(t[np.argmax(y)])
    r = least_squares(res, th0, method="trf", max_nfev=4000)
    return r.x, float(np.sqrt(np.mean((log10_curve(r.x, t) - y) ** 2)))


def population(T, Y):
    """Ước lượng tham số từng BN huấn luyện (prior Stein), rồi tóm tắt quần thể:
    trung bình và hiệp phương sai (co về đường chéo để ổn định khi n = 15)."""
    thetas, rmses = [], []
    for y in Y:
        th, r = fit_patient(T, y, PRIOR_MEAN, PRIOR_SD)
        thetas.append(th)
        rmses.append(r)
    Th = np.array(thetas)
    mu = Th.mean(0)
    C = np.cov(Th.T)
    C = 0.5 * C + 0.5 * np.diag(np.diag(C))           # co hiệp phương sai (shrinkage)
    sigma = float(np.sqrt(np.mean(np.square(rmses))))
    return dict(thetas=Th, mu=mu, cov=C, sigma=max(sigma, 0.05))


def predict_map(pop, t_obs, y_obs, t_new):
    """Dự báo cơ học cho BN kiểm tra: MAP với prior = phân phối quần thể của tập huấn luyện."""
    sd = np.sqrt(np.diag(pop["cov"])) + 1e-3
    th, _ = fit_patient(t_obs, y_obs, pop["mu"], sd, sigma=pop["sigma"])
    return log10_curve(th, t_new), th


def virtual_patients(pop, t, n, rng):
    """Sinh n bệnh nhân ảo: tham số ~ N(mu, cov) rồi cộng nhiễu đo Gauss (thang log10)."""
    Th = rng.multivariate_normal(pop["mu"], pop["cov"], size=n)
    Y = np.array([log10_curve(th, t) for th in Th])
    return Y + rng.normal(0, pop["sigma"], Y.shape), Th
