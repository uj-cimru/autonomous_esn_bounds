"""system: the three test systems and the settings shared by seedscan.py and exp1-3 (library module).

Contents:
  System                         map f and Jacobian Df on batches; domain K (bounding box of a long orbit, inflated
                                 by `margin`), L = sup_K ||Df||_2, largest Lyapunov exponent, segment constants
                                 ell_k (exact if convex_jac)
  LOGISTIC, HENON, LORENZ        logistic r = 3.91, Henon a = 1.4, b = 0.3, Lorenz-63 time-H map (RK4, H = T / 16)
  SETUP, HP                      warm-up / training / lead lengths and reservoir hyperparameters per system
  PP_NS, ORDERS, CLOSED_CURVE_ORDERS       periodic orders for exp2 and exp3; Lorenz n = 16 is a closed curve of fixed
                                 points of f^n
  true_points                    fixed points of f^n in K by multistart root finding (with fn_and_jac, solve_root, dedupe)
  closed_orbit_sample            sample of a closed curve of fixed points of f^n (orders in CLOSED_CURVE_ORDERS)
  ell_pairs                      local Lipschitz constants ell_k on the segments between true and predicted states
  seed_info                      entry of out/seeds.json for a system (written by seedscan.py)
Run:  none (imported)
"""
import json, os
import numpy as np
from itertools import product
from scipy.optimize import root

OUT_REL = "out"                                                                                 # results folder, next to src/
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), OUT_REL)   # absolute path, independent of the working directory


class System:
    """Discrete-time system x_{t+1} = f(x_t); f and Df take batches of shape (N, dim) and (N, dim, dim).
    K is the bounding box of a long orbit inflated by `margin`; L = sup_K ||Df||_2 and the segment constants
    ell_k are exact if convex_jac, otherwise sampled."""
    def __init__(self, name, dim, f, Df, x0, convex_jac=True, margin=0.05, to_norm=None, to_phys=None, title=None):
        self.to_norm = to_norm or (lambda x: x)       # map into the coordinates the ESN sees (identity unless given)
        self.to_phys = to_phys or (lambda z: z)       # and back; errors and bounds are in physical coordinates
        self.title = title or name                    # figure label (mathtext allowed); name keys HP, SETUP, seeds.json
        self.name, self.dim, self.f, self.Df, self.x0, self.convex_jac = name, dim, f, Df, np.asarray(x0, dtype=float), convex_jac
        x = self.trajectory(20000, burn=1000)
        lo, hi = x.min(axis=0), x.max(axis=0)
        self.lo, self.hi = lo - margin * (hi - lo), hi + margin * (hi - lo)
        self.diam = np.linalg.norm(self.hi - self.lo)
        pts = np.array(list(product(*zip(self.lo, self.hi))))                           # vertices of K, shape (2^dim, dim)
        if not convex_jac:
            pts = np.vstack([pts, np.random.default_rng(0).uniform(self.lo, self.hi, size=(20000, dim))])
        self.L = np.linalg.norm(self.Df(pts), ord=2, axis=(1, 2)).max()                 # sup of ||Df||_2 over K
        Q, s = np.eye(dim), 0.0                                                         # largest Lyapunov exponent (Benettin, QR)
        for J in self.Df(x[:-1]):
            Q, R = np.linalg.qr(J @ Q)
            s += np.log(np.abs(R[0, 0]))
        self.lam = s / (len(x) - 1)

    def trajectory(self, n, perturbation=None, burn=0):
        """n points of the orbit from x0 (plus `perturbation` if given), after discarding `burn` steps. Shape (n, dim)."""
        x = self.x0.copy()
        if perturbation is not None:
            x = x + np.asarray(perturbation, dtype=float)
        x = x[None, :]                                                                  # shape (1, dim): f acts on batches
        for _ in range(burn):
            x = self.f(x)
        out = np.empty((n, self.dim))
        for i in range(n):
            out[i] = x[0]
            x = self.f(x)
        return out

    def ell(self, a, b, n_seg=6):
        """sup of ||Df||_2 over the segments [a_i, b_i] for batches a, b of shape (N, dim)."""
        t = [0.0, 1.0] if self.convex_jac else np.linspace(0, 1, n_seg + 2)
        return np.max([np.linalg.norm(self.Df((1 - u) * a + u * b), ord=2, axis=(1, 2)) for u in t], axis=0)

    def in_K(self, x):
        """x of shape (N, dim) -> boolean array of shape (N,)."""
        return np.all((x >= self.lo) & (x <= self.hi), axis=1)


# ---------------------------------------------------------------- logistic
R_LOG = 3.91
f_log = lambda x: R_LOG * x * (1 - x)                                   # x: (N, 1)
Df_log = lambda x: (R_LOG * (1 - 2 * x))[:, :, None]                    # (N, 1, 1)
LOGISTIC = System(f"Logistic (r={R_LOG})", 1, f_log, Df_log, x0=[0.63], title=rf"Logistic ($r={R_LOG}$)")

# ---------------------------------------------------------------- Henon
A_HEN, B_HEN = 1.4, 0.3
f_hen = lambda x: np.stack([1 - A_HEN * x[:, 0] ** 2 + x[:, 1], B_HEN * x[:, 0]], axis=1)   # x: (N, 2)
def Df_hen(x):
    J = np.zeros((len(x), 2, 2))
    J[:, 0, 0], J[:, 0, 1], J[:, 1, 0] = -2 * A_HEN * x[:, 0], 1.0, B_HEN
    return J
HENON = System(f"Henon (a={A_HEN}, b={B_HEN})", 2, f_hen, Df_hen, x0=[0.0, 0.0], title=rf"Hénon ($a={A_HEN}$, $b={B_HEN}$)")

# ---------------------------------------------------------------- Lorenz-63 time-H map
# f is RK4 (NSUB substeps) of the Lorenz flow over time H; Df is RK4 on the variational equation, exact for
# this numerical map. The ESN sees normalised coordinates (to_norm / to_phys); K, L, errors and bounds are
# physical. H = T / 16 with T the period of the shortest periodic orbit, a period-16 orbit of f.
SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
C = np.array([0.0, 0.0, 24.0])                  # centre of the attractor (physical units)
S = np.array([20.0, 28.0, 24.0])                # scale per coordinate (physical units)
H, NSUB = 0.09741577160869708, 20

to_phys = lambda z: z * S + C                   # normalized -> physical
to_norm = lambda x: (x - C) / S                 # physical -> normalized


def lorenz_field(x):
    """Lorenz vector field at physical states x of shape (N, 3); returns shape (N, 3)."""
    return np.stack([SIGMA * (x[:, 1] - x[:, 0]),
                     x[:, 0] * (RHO - x[:, 2]) - x[:, 1],
                     x[:, 0] * x[:, 1] - BETA * x[:, 2]], axis=1)


def lorenz_field_jac(x):
    """Jacobian of the Lorenz vector field at physical states x of shape (N, 3); returns shape (N, 3, 3)."""
    J = np.zeros((len(x), 3, 3))
    J[:, 0, 0], J[:, 0, 1] = -SIGMA, SIGMA
    J[:, 1, 0], J[:, 1, 1], J[:, 1, 2] = RHO - x[:, 2], -1.0, -x[:, 0]
    J[:, 2, 0], J[:, 2, 1], J[:, 2, 2] = x[:, 1], x[:, 0], -BETA
    return J


def lorenz_flow(x, with_jac):
    """RK4 flow over time H from physical states x of shape (N, 3).
    Returns (x_new, Df) with shapes (N, 3), (N, 3, 3) if with_jac, else (x_new, None)."""
    if with_jac:
        P = np.tile(np.eye(3), (len(x), 1, 1))  # variational matrices, shape (N, 3, 3)
        rhs = lambda x, P: (lorenz_field(x), lorenz_field_jac(x) @ P)
    else:
        P = 0.0                                 # placeholder: same RK4 loop without the variational part
        rhs = lambda x, P: (lorenz_field(x), 0.0)
    dt = H / NSUB
    for _ in range(NSUB):
        k1, K1 = rhs(x, P)
        k2, K2 = rhs(x + dt / 2 * k1, P + dt / 2 * K1)
        k3, K3 = rhs(x + dt / 2 * k2, P + dt / 2 * K2)
        k4, K4 = rhs(x + dt * k3, P + dt * K3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        P = P + dt / 6 * (K1 + 2 * K2 + 2 * K3 + K4)
    return x, (P if with_jac else None)


f_lor = lambda x: lorenz_flow(x, with_jac=False)[0]
Df_lor = lambda x: lorenz_flow(x, with_jac=True)[1]
LORENZ = System(f"Lorenz (h={H:.4f})", 3, f_lor, Df_lor, x0=to_phys(np.array([0.05, 0.05, 0.2])), convex_jac=False,
                to_norm=to_norm, to_phys=to_phys,
                title=r"Lorenz ($\sigma_{\mathrm{L}}{=}10,\ \rho_{\mathrm{L}}{=}28,\ \beta_{\mathrm{L}}{=}8/3,\ h{=}" + f"{H:.4f}" + "$)")

SYSTEMS = [LOGISTIC, HENON, LORENZ]

# ---------------------------------------------------------------- experiment settings
# T0: warm-up; training pairs (r_t, x_{t+1}) for T0 <= t < T1; n_lead: autonomous leads after training.
# One orbit per system; forecasts start at the pairs (x_t, r_t) just after the training segment.
SETUP = {
    LOGISTIC.name: dict(T0=50, T1=100, n_lead=70),
    HENON.name:    dict(T0=50, T1=150, n_lead=110),
    LORENZ.name:   dict(T0=50, T1=350, n_lead=230),
}

# Reservoir hyperparameters (dim_r: reservoir size).
HP = {
    LOGISTIC.name: dict(dim_r=30,  rho=0.9491003072336582, sparsity=0.987, sigma=2.291716793108812, bias=9.82285158135535e-05),
    HENON.name:    dict(dim_r=50,  rho=0.9393444640378177, sparsity=0.9971, sigma=0.03972440210357811, bias=0.7082107864030838),
    LORENZ.name:   dict(dim_r=100, rho=0.9429962701935458, sparsity=0.998, sigma=1.1137173954268642, bias=0.07154312197661555),
}


# ---------------------------------------------------------------- periodic-point helpers (physical coordinates)
# Orders n for the true periodic points (exp2) and the reservoir cycles G^n(r) = r (exp3).
# For Lorenz every point of the shortest periodic orbit is a fixed point of f^16: a closed curve (orders in
# CLOSED_CURVE_ORDERS), compared cycle-wise in exp3 instead of point-matched.
PP_NS = {LOGISTIC.name: [1, 2, 3, 4], HENON.name: [1, 2, 3, 4], LORENZ.name: [1, 16]}
ORDERS = {LOGISTIC.name: [1, 2, 3, 4], HENON.name: [1, 2, 3, 4], LORENZ.name: [1, 16]}
CLOSED_CURVE_ORDERS = {LORENZ.name: {16}}


def closed_orbit_sample(S, pts, n, per_step=NSUB):
    """Sample of Fix(f^n) when it is a closed curve (orders in CLOSED_CURVE_ORDERS): follow the RK4 sub-step map (dt = H / NSUB)
    from one true fixed point; every visited point is again a fixed point of f^n. per_step = points kept per step of
    f (1: one cycle of f, NSUB: all). Shape (m, dim); points outside K dropped."""
    x = next(p for p in pts if np.linalg.norm(S.f(p[None])[0] - p) > 1e-6)[None]
    dt, out = H / NSUB, []
    for i in range(n * NSUB):
        if i % (NSUB // per_step) == 0:
            out.append(x[0])
        k1 = lorenz_field(x); k2 = lorenz_field(x + dt / 2 * k1); k3 = lorenz_field(x + dt / 2 * k2); k4 = lorenz_field(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    P = np.array(out)
    return P[S.in_K(P)]


def fn_and_jac(S, x, n):
    """f^n(x) and its Jacobian for a batch x of shape (N, dim): returns (N, dim), (N, dim, dim). Chain rule."""
    J = np.tile(np.eye(S.dim), (len(x), 1, 1))
    for _ in range(n):
        J = S.Df(x) @ J
        x = S.f(x)
    return x, J


def solve_root(F, x0, tol=1e-10):
    """Root of F(x) = 0 by scipy's hybrid method; F(x) returns (value, jacobian).
    Returns (x, converged), with converged = (||F(x)|| <= tol) checked here."""
    try:
        x = root(F, np.array(x0, dtype=float), jac=True, method="hybr", tol=tol).x
        nv = np.linalg.norm(F(x)[0])
        return x, bool(np.isfinite(nv) and nv <= tol)
    except Exception:
        return np.array(x0, dtype=float), False


def dedupe(P, tol):
    """Rows of P (m, d) with near-duplicates (distance < tol) removed, first occurrence kept."""
    keep = []
    for p in P:
        if all(np.linalg.norm(p - q) >= tol for q in keep):
            keep.append(p)
    return np.array(keep).reshape(-1, P.shape[1])


_ORBITS = {}


def _orbit(S):
    if S.name not in _ORBITS:
        _ORBITS[S.name] = S.trajectory(3000, burn=1000)
    return _ORBITS[S.name]


def true_points(S, n, n_starts=200, seed=0, tol=1e-10):
    """Fixed points of f^n in K (period dividing n), by multistart root finding (Powell hybrid method) from near-recurrent orbit points and
    uniform points in K. Shape (m, dim), sorted."""
    orb = _orbit(S)
    res = np.linalg.norm(fn_and_jac(S, orb, n)[0] - orb, axis=1)
    k = n_starts // 2
    rng = np.random.default_rng(seed + n)
    starts = np.vstack([orb[np.argsort(res)[:k]], rng.uniform(S.lo, S.hi, size=(n_starts - k, S.dim))])
    def F(x):
        y, J = fn_and_jac(S, x[None], n)
        return y[0] - x, J[0] - np.eye(S.dim)
    pts = []
    for x0 in starts:
        x, ok = solve_root(F, x0, tol=tol)
        if ok and S.in_K(x[None])[0]:
            pts.append(x)
    P = dedupe(np.array(pts).reshape(-1, S.dim), 1e-7 * S.diam)
    return P[np.lexsort(P.T[::-1])] if len(P) else P


def ell_pairs(S, Xt, Xh):
    """Local Lipschitz constants ell_k on the segments [Xt[k, i], Xh[k, i]], shape (n, B, dim) -> (n, B);
    NaN where either endpoint is outside K."""
    n, B, d = Xt.shape
    a, b = Xt.reshape(-1, d), Xh.reshape(-1, d)
    ok = S.in_K(a) & S.in_K(b)
    out = np.full(len(a), np.nan)
    if ok.any():
        out[ok] = S.ell(a[ok], b[ok])
    return out.reshape(n, B)


# ---------------------------------------------------------------- seed selection (written once by seedscan.py, loaded by exp1-3)
def seed_info(S, out_dir=OUT_DIR):
    """Entry of out/seeds.json for system S: {'best': seed, 'table': {...}, 'per_seed': [...], ...}."""
    path = os.path.join(out_dir, "seeds.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run  python src/seedscan.py  first (50-seed sweep; it records the best seed per system)")
    return json.load(open(path))[S.name]
