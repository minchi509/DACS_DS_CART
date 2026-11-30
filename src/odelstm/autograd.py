"""Bộ tự động lấy đạo hàm (reverse-mode autodiff) tối giản bằng NumPy.

Vì sao tự viết?  Môi trường chạy thử không cài được PyTorch, nên toàn bộ Latent ODE-RNN,
Latent ODE-LSTM và GRU được cài đặt lại trên NumPy. Mỗi phép toán lưu hàm lan truyền
ngược của nó; ``backward()`` duyệt đồ thị theo thứ tự topo ngược và cộng dồn gradient.
Tính đúng đắn được kiểm tra bằng sai phân hữu hạn trong ``tests/test_autograd.py``.

Giải ODE theo kiểu "rời rạc hóa rồi tối ưu" (lan truyền ngược qua các bước Runge-Kutta),
tương đương ``torchdiffeq.odeint`` (không dùng adjoint) với phương pháp bước cố định.
"""
from __future__ import annotations

import numpy as np

DTYPE = np.float64


def _unbroadcast(g, shape):
    """Cộng gradient về đúng hình dạng gốc sau khi NumPy broadcast."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


class Tensor:
    __slots__ = ("data", "grad", "_back", "_parents", "requires_grad", "name")

    def __init__(self, data, requires_grad=False, parents=(), back=None, name=""):
        self.data = np.asarray(data, dtype=DTYPE)
        self.grad = None
        self.requires_grad = requires_grad or any(p.requires_grad for p in parents)
        self._parents = parents if self.requires_grad else ()
        self._back = back if self.requires_grad else None
        self.name = name

    # ------------------------------------------------------------ tiện ích
    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, requires_grad={self.requires_grad})"

    def numpy(self):
        return self.data

    def zero_grad(self):
        self.grad = None

    # ------------------------------------------------------------ lan truyền ngược
    def backward(self, grad=None):
        if grad is None:
            grad = np.ones_like(self.data)
        order, seen, stack = [], set(), [(self, False)]
        while stack:                       # DFS không đệ quy (đồ thị rất sâu khi giải ODE)
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if p.requires_grad and id(p) not in seen:
                    stack.append((p, False))
        grads = {id(self): grad}
        for node in reversed(order):
            g = grads.pop(id(node), None)
            if g is None:
                continue
            if node._back is None:         # lá (tham số)
                node.grad = g if node.grad is None else node.grad + g
                continue
            for p, gp in zip(node._parents, node._back(g)):
                if gp is None or not p.requires_grad:
                    continue
                k = id(p)
                grads[k] = gp if k not in grads else grads[k] + gp

    # ------------------------------------------------------------ phép toán
    def __add__(self, o):
        o = o if isinstance(o, Tensor) else Tensor(o)
        a, b = self.shape, o.shape
        return Tensor(self.data + o.data, parents=(self, o),
                      back=lambda g: (_unbroadcast(g, a), _unbroadcast(g, b)))

    __radd__ = __add__

    def __neg__(self):
        return Tensor(-self.data, parents=(self,), back=lambda g: (-g,))

    def __sub__(self, o):
        return self + (-(o if isinstance(o, Tensor) else Tensor(o)))

    def __rsub__(self, o):
        return Tensor(o) - self

    def __mul__(self, o):
        o = o if isinstance(o, Tensor) else Tensor(o)
        a, b, x, y = self.shape, o.shape, self.data, o.data
        return Tensor(x * y, parents=(self, o),
                      back=lambda g: (_unbroadcast(g * y, a), _unbroadcast(g * x, b)))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = o if isinstance(o, Tensor) else Tensor(o)
        return self * o.pow(-1.0)

    def pow(self, k):
        x = self.data
        return Tensor(x ** k, parents=(self,), back=lambda g: (g * k * x ** (k - 1),))

    def __matmul__(self, W):
        x, w = self.data, W.data
        return Tensor(x @ w, parents=(self, W),
                      back=lambda g: (g @ w.T, _unbroadcast(x.reshape(-1, x.shape[-1]).T @
                                                             g.reshape(-1, g.shape[-1]), w.shape)))

    def tanh(self):
        y = np.tanh(self.data)
        return Tensor(y, parents=(self,), back=lambda g: (g * (1 - y * y),))

    def sigmoid(self):
        y = 1.0 / (1.0 + np.exp(-np.clip(self.data, -60, 60)))
        return Tensor(y, parents=(self,), back=lambda g: (g * y * (1 - y),))

    def relu(self):
        m = self.data > 0
        return Tensor(self.data * m, parents=(self,), back=lambda g: (g * m,))

    def elu(self):
        x = self.data
        e = np.exp(np.minimum(x, 0))
        y = np.where(x > 0, x, e - 1)
        d = np.where(x > 0, 1.0, e)
        return Tensor(y, parents=(self,), back=lambda g: (g * d,))

    def exp(self):
        y = np.exp(np.clip(self.data, -60, 60))
        return Tensor(y, parents=(self,), back=lambda g: (g * y,))

    def log(self):
        x = self.data
        return Tensor(np.log(x), parents=(self,), back=lambda g: (g / x,))

    def abs(self):
        s = np.sign(self.data)
        return Tensor(np.abs(self.data), parents=(self,), back=lambda g: (g * s,))

    def sum(self, axis=None, keepdims=False):
        shp = self.shape

        def back(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, shp).copy(),)
        return Tensor(self.data.sum(axis=axis, keepdims=keepdims), parents=(self,), back=back)

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis, keepdims) * (1.0 / n)

    def __getitem__(self, idx):
        shp = self.shape

        def back(g):
            out = np.zeros(shp, dtype=DTYPE)
            np.add.at(out, idx, g)
            return (out,)
        return Tensor(self.data[idx], parents=(self,), back=back)


def concat(ts, axis=-1):
    sizes = [t.shape[axis] for t in ts]
    cuts = np.cumsum(sizes)[:-1]

    def back(g):
        return tuple(np.split(g, cuts, axis=axis))
    return Tensor(np.concatenate([t.data for t in ts], axis=axis), parents=tuple(ts), back=back)


def stack(ts, axis=0):
    def back(g):
        return tuple(np.take(g, i, axis=axis) for i in range(len(ts)))
    return Tensor(np.stack([t.data for t in ts], axis=axis), parents=tuple(ts), back=back)


def where(mask, a, b):
    """mask là mảng hằng (0/1); trả về mask*a + (1-mask)*b."""
    m = np.asarray(mask, dtype=DTYPE)
    return a * Tensor(m) + b * Tensor(1.0 - m)


# ---------------------------------------------------------------- lớp mạng
class Module:
    def parameters(self):
        out = []
        for v in self.__dict__.values():
            if isinstance(v, Tensor) and v.requires_grad:
                out.append(v)
            elif isinstance(v, Module):
                out += v.parameters()
            elif isinstance(v, (list, tuple)):
                for u in v:
                    if isinstance(u, Module):
                        out += u.parameters()
        return out

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None


class Linear(Module):
    def __init__(self, n_in, n_out, rng, bias=True):
        # khởi tạo giống torch.nn.Linear: U(-1/sqrt(n_in), 1/sqrt(n_in))
        k = 1.0 / np.sqrt(n_in)
        self.W = Tensor(rng.uniform(-k, k, (n_in, n_out)), requires_grad=True)
        self.b = Tensor(rng.uniform(-k, k, (n_out,)), requires_grad=True) if bias else None

    def __call__(self, x):
        y = x @ self.W
        return y + self.b if self.b is not None else y


class Adam:
    def __init__(self, params, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.p, self.lr, self.b1, self.b2, self.eps, self.wd = params, lr, *betas, eps, weight_decay
        self.m = [np.zeros_like(q.data) for q in params]
        self.v = [np.zeros_like(q.data) for q in params]
        self.t = 0

    def step(self):
        self.t += 1
        for i, q in enumerate(self.p):
            if q.grad is None:
                continue
            g = q.grad + self.wd * q.data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            q.data -= self.lr * mh / (np.sqrt(vh) + self.eps)

    def zero_grad(self):
        for q in self.p:
            q.grad = None


def grad_norm(params):
    return float(np.sqrt(sum(float((q.grad ** 2).sum()) for q in params if q.grad is not None)))


def clip_grad_norm(params, max_norm):
    """Norm gradient clipping (Pascanu et al. 2013), giống torch.nn.utils.clip_grad_norm_.

    Trả về chuẩn gradient TRƯỚC khi cắt."""
    total = grad_norm(params)
    if np.isfinite(total) and total > max_norm:
        s = max_norm / (total + 1e-6)
        for q in params:
            if q.grad is not None:
                q.grad = q.grad * s
    return total
