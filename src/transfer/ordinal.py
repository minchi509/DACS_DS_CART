"""Hồi quy logistic thứ bậc (proportional odds / ordinal logistic regression).

Độ CRS là biến thứ bậc 3 mức (0 = không CRS, 1 = độ 1-2, 2 = độ >=3). Cắt nhị phân ở một ngưỡng
làm mất thông tin của các mức còn lại. Mô hình thứ bậc dùng cả 3 mức với MỘT bộ hệ số chung,
nên ước lượng ổn định hơn khi số ca nặng ít.

Giả định tỉ lệ odds không đổi (proportional odds): ảnh hưởng của mỗi biến lên "ít nhất độ 1-2"
và lên "độ >=3" là như nhau trên thang log-odds. Hàm score_test_po() kiểm tra giả định này.
"""
import numpy as np
from scipy import optimize, stats


def _nll(params, X, y, K):
    """Âm log-hợp-lý. params = [K-1 ngưỡng (dạng tăng dần qua softplus), p hệ số]."""
    n, p = X.shape
    a0 = params[0]
    steps = np.exp(params[1:K - 1]) if K > 2 else np.array([])
    cuts = np.concatenate([[a0], a0 + np.cumsum(steps)])        # ngưỡng tăng dần
    beta = params[K - 1:]
    eta = X @ beta
    # P(y <= k) = sigmoid(cut_k - eta)
    cum = 1.0 / (1.0 + np.exp(-(cuts[None, :] - eta[:, None])))  # (n, K-1)
    cum = np.clip(cum, 1e-12, 1 - 1e-12)
    full = np.concatenate([np.zeros((n, 1)), cum, np.ones((n, 1))], axis=1)
    prob = full[np.arange(n), y + 1] - full[np.arange(n), y]
    return -np.sum(np.log(np.clip(prob, 1e-12, None)))


class OrdinalLogistic:
    """Khớp bằng hợp lý cực đại; API giống sklearn ở mức cần dùng."""

    def __init__(self, K=3, l2=1e-3):
        self.K, self.l2 = K, l2

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, int)
        n, p = X.shape
        self.mean_, self.scale_ = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mean_) / self.scale_
        x0 = np.concatenate([[0.0], np.zeros(self.K - 2), np.zeros(p)])

        def obj(t):
            return _nll(t, Z, y, self.K) + self.l2 * np.sum(t[self.K - 1:] ** 2)

        r = optimize.minimize(obj, x0, method="L-BFGS-B")
        self.params_, self.converged_, self.nll_ = r.x, bool(r.success), float(r.fun)
        a0 = r.x[0]
        self.cuts_ = np.concatenate([[a0], a0 + np.cumsum(np.exp(r.x[1:self.K - 1]))])
        self.coef_scaled_ = r.x[self.K - 1:]
        self.coef_ = self.coef_scaled_ / self.scale_            # hệ số trên thang gốc
        return self

    def predict_proba(self, X):
        Z = (np.asarray(X, float) - self.mean_) / self.scale_
        eta = Z @ self.coef_scaled_
        cum = 1.0 / (1.0 + np.exp(-(self.cuts_[None, :] - eta[:, None])))
        full = np.concatenate([np.zeros((len(Z), 1)), cum, np.ones((len(Z), 1))], axis=1)
        return np.diff(full, axis=1)

    def predict_ge(self, X, k):
        """P(độ >= k), k = 1 hoặc 2."""
        return self.predict_proba(X)[:, k:].sum(1)


def lr_test_po(X, y, K=3, l2=1e-3):
    """Kiểm định giả định tỉ lệ odds không đổi: so mô hình thứ bậc với hai mô hình nhị phân rời.

    Trả về dict(stat, df, p_value). p nhỏ nghĩa là giả định bị vi phạm.
    """
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, float)
    y = np.asarray(y, int)
    m = OrdinalLogistic(K=K, l2=l2).fit(X, y)
    ll_po = -m.nll_
    # mô hình rời: mỗi ngưỡng một bộ hệ số riêng (mô hình bão hoà hơn)
    ll_sep = 0.0
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    cum_prev = np.ones(len(y))
    for k in range(1, K):
        yk = (y >= k).astype(int)
        if yk.sum() in (0, len(yk)):
            continue
        f = LogisticRegression(C=1 / (2 * l2 * len(yk)), max_iter=2000).fit(Z, yk)
        pk = np.clip(f.predict_proba(Z)[:, 1], 1e-12, 1 - 1e-12)
        ll_sep += np.sum(yk * np.log(pk) + (1 - yk) * np.log(1 - pk))
    # so sánh gần đúng: hai mô hình nhị phân rời có thêm p tham số
    stat = max(2 * (ll_sep - ll_po), 0.0)
    df = X.shape[1]
    return dict(stat=float(stat), df=int(df), p_value=float(stats.chi2.sf(stat, df)),
                note="p nhỏ: giả định tỉ lệ odds không đổi bị vi phạm; so sánh gần đúng")
