"""esn: the echo state network (library module, imported by seedscan.py and exp1-3).

Contents:
  make_W_res                     symmetric Erdos-Renyi reservoir matrix, weights uniform in [-1, 1], spectral norm rho
  ESN.drive, ESN.train           r_t = tanh(W_res r_{t-1} + W_in x_t + b); W_out by least squares on the pairs
                                 (r_t, x_{t+1}), t >= T0
  ESN.G, ESN.DG, ESN.run         autonomous map G(r) = tanh((W_res + W_in W_out) r + b), its Jacobian, and the
                                 outputs W_out G^k(r)
  ESN.sync_error                 ESP diagnostic: two copies driven by the same input, from r_0 = 0 and a random r_0'
  ESN.cond_lyap                  ESP diagnostic: largest conditional Lyapunov exponent
  ESN.const_state                reservoir state after a constant input (used at the true fixed points)
Run:  none (imported)
"""
import numpy as np


def make_W_res(rng, dim_r, sparsity, rho):
    """Symmetric Erdos-Renyi reservoir matrix, nonzero entries uniform in [-1, 1], rescaled to spectral norm rho.
    A graph with no edges has spectral norm 0, so the rescaling is undefined: such a draw is repeated."""
    iu = np.triu_indices(dim_r, k=1)
    while True:
        W = np.zeros((dim_r, dim_r))
        keep = rng.random(len(iu[0])) < (1 - sparsity)
        if keep.any():
            break
    W[iu[0][keep], iu[1][keep]] = rng.uniform(-1.0, 1.0, size=keep.sum())
    W = W + W.T
    return W * (rho / np.linalg.norm(W, 2))


class ESN:
    """r_t = tanh(W_res r_{t-1} + W_in x_t + b), y_t = W_out r_t. Inputs x have shape (T, dim_x), states (T, dim_r)."""
    def __init__(self, dim_x, dim_r, rho, sparsity, sigma, bias, seed=0):
        rng = np.random.default_rng(seed)
        self.dim_x, self.dim_r = dim_x, dim_r
        self.W_in = rng.uniform(-sigma, sigma, size=(dim_r, dim_x))
        self.W_res = make_W_res(rng, dim_r, sparsity, rho)
        self.b = bias * np.ones(dim_r)

    def drive(self, x, r0=None):
        """States R[i] = F(R[i-1], x[i]), started from r0 (default 0)."""
        r = np.zeros(self.dim_r) if r0 is None else r0
        U = x @ self.W_in.T + self.b
        R = np.empty((len(x), self.dim_r))
        for i in range(len(x)):
            r = np.tanh(self.W_res @ r + U[i])
            R[i] = r
        return R

    def train(self, x, T0):
        """Fit W_out by least squares on the pairs (r_t, x_{t+1}), t >= T0 (warm-up discarded)."""
        R = self.drive(x)
        R_train, Y = R[T0 - 1:len(x) - 1], x[T0:]
        self.W_out = np.linalg.lstsq(R_train, Y, rcond=None)[0].T
        self.A = self.W_res + self.W_in @ self.W_out
        self.train_resid = R_train @ self.W_out.T - Y                  # one-step training residuals (ESN coordinates)
        self.train_rmse = np.sqrt(np.mean(np.sum(self.train_resid ** 2, axis=1)))
        return self

    def G(self, r):
        """Autonomous map G(r) = tanh((W_res + W_in W_out) r + b)."""
        return np.tanh(r @ self.A.T + self.b)

    def DG(self, r):
        """Jacobian of G at states r of shape (N, dim_r); returns shape (N, dim_r, dim_r)."""
        return (1 - self.G(r) ** 2)[:, :, None] * self.A[None, :, :]

    def run(self, r0, n):
        """Autonomous run from states r0 (N, dim_r): outputs W_out G^k(r0), k = 0..n-1."""
        r = np.atleast_2d(r0)
        X = np.empty((len(r), n, self.dim_x))
        for k in range(n):
            X[:, k] = r @ self.W_out.T
            r = self.G(r)
        return X

    def cond_lyap(self, x, T_trans=1000):
        """Largest conditional Lyapunov exponent: one tangent vector renormalised every step, growth rates
        averaged over steps after the T_trans transient."""
        n_steps = len(x) - 1 - T_trans
        assert T_trans >= 0 and n_steps > 0, "T_trans must satisfy 0 <= T_trans < len(x) - 1"
        R = self.drive(x)
        xi = np.random.default_rng(0).standard_normal(self.dim_r)
        xi /= np.linalg.norm(xi)
        s = 0.0
        for t in range(1, len(x)):
            xi = (1 - R[t] ** 2) * (self.W_res @ xi)       # D_r F(r_{t-1}, x_t) = diag(1 - r_t^2) W_res
            nrm = np.linalg.norm(xi)
            xi /= nrm
            if t > T_trans:
                s += np.log(nrm)
        return s / n_steps

    def sync_error(self, x, seed=0):
        """||r_t - r_t'|| for two copies driven by x, from r_0 = 0 and from a random r_0' in [-1, 1]^dim_r."""
        r0 = np.random.default_rng(seed).uniform(-1, 1, self.dim_r)
        return np.linalg.norm(self.drive(x) - self.drive(x, r0), axis=1)

    def const_state(self, x, steps=400):
        """State after `steps` updates with the constant input x, from r_0 = 0."""
        return self.drive(np.tile(x, (steps, 1)))[-1]
