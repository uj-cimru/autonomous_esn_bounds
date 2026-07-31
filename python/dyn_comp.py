import numpy as np
import torch as pt
from scipy.optimize import root
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
import warnings, json
warnings.filterwarnings('ignore')

pt.set_default_dtype(pt.float64)
device = 'cuda'
seed = 16
dim_r = 10

def gen_data(f, x0, dim_i, T, device):
    x = pt.zeros((dim_i, T + 1), device=device)
    x[:, 0] = pt.tensor(np.asarray(x0), device=device)
    for i in range(T):
        xi = x[:, i].cpu().numpy()
        x[:, i + 1] = pt.tensor(np.asarray(f(xi)), device=device)
    return x


class System:
    def __init__(self, name, dim, f, Df, x0, samples=20000, seed=seed):
        self.name = name
        self.dim = dim
        self.f = f
        self.Df = Df
        x_t = gen_data(f, x0, dim, samples, device).cpu().numpy()
        self.domain_min = np.min(x_t, axis=1)
        self.domain_max = np.max(x_t, axis=1)
        self.x0 = np.atleast_1d(np.asarray(x0))
        self.diam = np.linalg.norm(self.domain_max - self.domain_min)
        self.L = self._estimate_L(samples, seed)

    def _estimate_L(self, n_samples, seed):
        rng = np.random.default_rng(seed)
        if self.dim == 1:
            xs = np.linspace(self.domain_min[0], self.domain_max[0], n_samples).reshape(-1, 1)
        else:
            xs = rng.uniform(self.domain_min, self.domain_max, size=(n_samples, self.dim))
        best = 0.0
        for x in xs:
            best = max(best, np.linalg.norm(self.Df(x), ord=2))
        return best

def comp(f, x, n):
    y = np.array(x)
    for _ in range(n):
        y = f(y)
    return y

def comp_jac(Df, f, x, n):
    y = np.array(x)
    J = np.eye(y.shape[0])
    for _ in range(n):
        J = Df(y) @ J
        y = f(y)
    return J

def classify_stability(J, tol=1e-6):
    ev = np.abs(np.linalg.eigvals(J))
    if np.any(np.abs(ev - 1) < tol):
        stability = "neutral"
    elif np.all(ev < 1):
        stability = "stable"
    else:
        stability = "unstable"
    return stability, ev

def find_fixed_points_nd(f, dim, domain_min, domain_max, n=1, n_starts=400, seed=seed, tol_resid=1e-8, dedupe_tol=1e-5, Df=None):
    rng = np.random.default_rng(seed)
    starts = rng.uniform(domain_min, domain_max, size=(n_starts, dim))
    
    def g(x):
        return comp(f, x, n) - x
    gjac = (lambda x: comp_jac(Df, f, x, n) - np.eye(dim)) if Df is not None else None

    found = []
    for x0 in starts:
        try:
            sol = root(g, x0, jac=gjac, method='hybr', tol=1e-12)
        except Exception:
            continue
        if not sol.success:
            continue
        x = sol.x
        if np.any(x < domain_min - 1e-6) or np.any(x > domain_max + 1e-6):
            continue
        if np.linalg.norm(g(x)) > tol_resid:
            continue
        found.append(x)
    if not found:
        return np.empty((0, dim))
    found = np.array(found)
    keep = []
    for x in found:
        if not any(np.linalg.norm(x - k) < dedupe_tol for k in keep):
            keep.append(x)
    return np.array(keep)


LOGISTIC_R = 3.91
def logistic_f(x):
    return np.array([LOGISTIC_R * x[0] * (1 - x[0])])
def logistic_Df(x):
    return np.array([[LOGISTIC_R * (1 - 2 * x[0])]])
LOGISTIC = System(f"Logistic (r={LOGISTIC_R})", 1, logistic_f, logistic_Df, x0=[0.63])

SINE_U = 0.955
def sine_f(x):
    return np.array([SINE_U * np.sin(np.pi * x[0])])
def sine_Df(x):
    return np.array([[SINE_U * np.pi * np.cos(np.pi * x[0])]])
SINE = System(f"Sine (u={SINE_U})", 1, sine_f, sine_Df, x0=[0.71])

HENON_A, HENON_B = 1.4, 0.3
def henon_f(x):
    x0, x1 = x
    return np.array([1 - HENON_A * x0 ** 2 + x1, HENON_B * x0])
def henon_Df(x):
    x0, x1 = x
    return np.array([[-2 * HENON_A * x0, 1.0], [HENON_B, 0.0]])
HENON = System(f"Henon (a={HENON_A}, b={HENON_B})", 2, henon_f, henon_Df, x0=[0.0, 0.0])

SYSTEMS = [LOGISTIC, SINE, HENON]


class RC:
    def __init__(self, device, seed, dim_i, dim_r, rho, sparsity, sigma, bias):
        self.device, self.dim_i, self.dim_r = device, dim_i, dim_r
        self.bias = bias * pt.ones((dim_r, 1), device=device)
        pt.manual_seed(seed)
        self.W_i = pt.Tensor(dim_r, dim_i).uniform_(-sigma, sigma).to(device)
        W_r_ = pt.Tensor(dim_r, dim_r).uniform_(-1, 1)
        mask = pt.Tensor(dim_r, dim_r).bernoulli(1 - sparsity)
        W_r = W_r_ * mask
        ev = pt.max(pt.abs(pt.linalg.eigvals(W_r)))
        if ev != 0: W_r = (W_r / ev) * rho
        self.W_r = W_r.to(device)
        self.r_t = self.r_T1 = self.r_train = pt.empty((dim_r, 1), device=device)
        self.W_o = pt.empty((dim_i, dim_r), device=device)

    def _next_r(self, x_t):
        self.r_t = pt.tanh(self.W_r @ self.r_t + self.W_i @ x_t + self.bias)

    def train(self, x_transient, x_train, r0):
        self.r_t = r0
        for xt in pt.hsplit(x_transient, x_transient.shape[1]): self._next_r(xt)
        self.r_train = self.r_t
        for xt in pt.hsplit(x_train, x_train.shape[1])[:-1]:
            self._next_r(xt)
            self.r_train = pt.column_stack((self.r_train, self.r_t))
        self.r_T1 = self.r_t
        self.W_o = x_train @ self.r_train.T @ pt.linalg.inv(self.r_train @ self.r_train.T)

    def one_step_prediction(self, x_seq, r0=None):
        self.r_t = self.r_T1 if r0 is None else r0
        R = self.r_t
        for xt in pt.hsplit(x_seq, x_seq.shape[1])[:-1]:
            self._next_r(xt)
            R = pt.column_stack((R, self.r_t))
        return self.W_o @ R, R

    def autonomous_step(self, r):
        r = r.reshape(self.dim_r, 1)
        return pt.tanh(self.W_r @ r + self.W_i @ (self.W_o @ r) + self.bias)

    def autonomous_n_steps(self, r, n):
        r = r.reshape(self.dim_r, 1)
        for _ in range(n): r = self.autonomous_step(r)
        return r

    def compositional_reservoir_prediction(self, n, num_pred, r0=None):
        r = (self.r_T1 if r0 is None else r0).reshape(self.dim_r, 1)
        x_pred = pt.empty((self.dim_i, num_pred + 1), device=self.device)
        x_pred[:, 0] = (self.W_o @ r).squeeze()
        for i in range(num_pred):
            r = self.autonomous_n_steps(r, n)
            x_pred[:, i + 1] = (self.W_o @ r).squeeze()
        return x_pred

    def warmup_reservoir(self, x_val, warmup_steps=50):
        r = pt.zeros((self.dim_r, 1), device=self.device)
        x = pt.tensor(np.asarray(x_val), device=self.device).reshape(self.dim_i, 1)
        for _ in range(warmup_steps):
            r = pt.tanh(self.W_r @ r + self.W_i @ x + self.bias)
        return r


class Fp_Analysis:
    def __init__(self, rc):
        self.rc, self.dim_r, self.dim_i = rc, rc.dim_r, rc.dim_i
        self.W_i, self.W_r = rc.W_i.cpu().numpy(), rc.W_r.cpu().numpy()
        self.bias, self.W_o = rc.bias.cpu().numpy(), rc.W_o.cpu().numpy()

    def _r_next(self, x, r):
        r = r.reshape(self.dim_r, 1)
        x = x.reshape(self.dim_i, 1)
        return np.tanh(self.W_r @ r + self.W_i @ x + self.bias)

    def _jac(self, x, r):
        r = r.reshape(self.dim_r, 1)
        x = x.reshape(self.dim_i, 1)
        d = np.diag((1 - self._r_next(x, r) ** 2)[:, 0])
        return self.W_o @ np.linalg.inv(np.eye(self.dim_r) - d @ self.W_r) @ d @ self.W_i

    def _jac_n(self, x, r, n):
        r = r.reshape(self.dim_r, 1)
        x = np.asarray(x).reshape(self.dim_i, 1)
        J = np.eye(self.dim_i)
        for _ in range(n):
            J = self._jac(x, r) @ J
            r = self._r_next(x, r)
            x = (self.W_o @ r).reshape(self.dim_i, 1)
        return J

    def _hat_fn(self, x_val, n, warmup=50):
        r = self.rc.warmup_reservoir(x_val, warmup)
        r = self.rc.autonomous_n_steps(r, n - 1)
        return r.cpu().numpy(), (self.rc.W_o @ r).cpu().numpy().flatten()

    def find_hat_fn_fps(self, n, domain_min, domain_max, n_starts=400, warmup=50, seed=seed):
        rng = np.random.default_rng(seed)
        starts = rng.uniform(domain_min, domain_max, size=(n_starts, self.dim_i))

        def g(x):
            return self._hat_fn(x, n, warmup)[1] - x
        def gjac(x):
            r, _ = self._hat_fn(x, n, warmup)
            return self._jac_n(np.asarray(x), r.reshape(self.dim_r, 1), n) - np.eye(self.dim_i)

        found = []
        for x0 in starts:
            try:
                sol = root(g, x0, jac=gjac, method='hybr', tol=1e-10)
            except Exception:
                continue
            if not sol.success:
                continue
            x = sol.x
            if np.any(x < domain_min - 1e-6) or np.any(x > domain_max + 1e-6):
                continue
            if np.linalg.norm(g(x)) > 1e-8:
                continue
            found.append(x)
        if not found:
            return np.empty((0, self.dim_i))
        found = np.array(found)
        keep = []
        for x in found:
            if not any(np.linalg.norm(x - k) < 1e-4 for k in keep):
                keep.append(x)
        return np.array(keep)

    def match_to(self, true_pts, n, domain_min, domain_max, n_starts=400, warmup=50, seed=seed):
        esn_pts = self.find_hat_fn_fps(n, domain_min, domain_max, n_starts, warmup, seed)
        true_pts = np.atleast_2d(true_pts)
        if len(esn_pts) == 0:
            return [(t, None) for t in true_pts]
        cost = np.array([[np.linalg.norm(t - c) for c in esn_pts] for t in true_pts])
        row, col = linear_sum_assignment(cost)
        matched = {r: c for r, c in zip(row, col)}
        return [(true_pts[i], esn_pts[matched[i]] if i in matched else None) for i in range(len(true_pts))]

    def stability_at(self, x_star, n, warmup=50):
        r, _ = self._hat_fn(x_star, n, warmup)
        J = self._jac_n(np.asarray(x_star), r.reshape(self.dim_r, 1), n)
        return classify_stability(J)


class Lyp_Spectrum:
    def __init__(self, rc):
        self.dim = rc.dim_r
        self.W_i, self.W_r = rc.W_i.cpu().numpy(), rc.W_r.cpu().numpy()
        self.bias, self.W_o = rc.bias.cpu().numpy(), rc.W_o.cpu().numpy()
        self.r_T1 = rc.r_T1.cpu().numpy()

    def _r_next(self, r):
        r = r.reshape(self.dim, 1)
        return np.tanh(self.W_r @ r + self.W_i @ (self.W_o @ r) + self.bias)

    def _jac(self, r):
        r = r.reshape(self.dim, 1)
        return np.diag((1 - self._r_next(r) ** 2)[:, 0]) @ (self.W_r + self.W_i @ self.W_o)

    def _jac_n(self, r, n):
        r = r.reshape(self.dim, 1)
        J = np.eye(self.dim)
        for _ in range(n): 
            J = self._jac(r) @ J
            r = self._r_next(r)
        return J

    def lyapunov_spectrum_n(self, r0, n=1, n_trans=10000, n_iter=100000):
        r = r0.reshape(self.dim, 1)
        for _ in range(n_trans):
            for _ in range(n): r = self._r_next(r)
        Q = np.eye(self.dim)
        s = np.zeros(self.dim)
        for _ in range(n_iter):
            Q, R = np.linalg.qr(self._jac_n(r, n) @ Q)
            s += np.log(np.abs(np.diag(R)))
            for _ in range(n): r = self._r_next(r)
        return np.sort(s / n_iter)[::-1]

    def lambda_max(self, r0, n=1, **kw):
        return self.lyapunov_spectrum_n(r0, n=n, **kw)[0]

def lyap_nd(f, Df, x0, dim, n_trans=10000, n_iter=100000):
    x = np.array(x0)
    for _ in range(n_trans): x = f(x)
    Q = np.eye(dim)
    s = np.zeros(dim)
    for _ in range(n_iter):
        J = Df(x) @ Q
        Q, R = np.linalg.qr(J)
        s += np.log(np.abs(np.diag(R)))
        x = f(x)
    return np.sort(s / n_iter)[::-1]

def lyap_max_nd(f, Df, x0, dim, **kw):
    return lyap_nd(f, Df, x0, dim, **kw)[0]


def global_lipschitz_bound(eps, L, n):
    return eps * n if abs(L - 1) < 1e-12 else eps * (L ** n - 1) / (L - 1)

def local_jacobian_bound(eps, f, Df, x0, n):
    orbit = [np.array(x0)]
    for _ in range(n): orbit.append(f(orbit[-1]))
    deriv = [np.linalg.norm(Df(orbit[j]), ord=2) for j in range(n)]
    total = 0.0
    for k in range(n):
        amp = 1.0
        for j in range(k + 1, n): amp *= deriv[j]
        total += amp
    return eps * total

def lyapunov_bound(eps, lam, n):
    return eps * np.exp(n * lam)


ESN_HYPERPARAMS = {LOGISTIC.name: {
        "rho": 0.866350431222052,
        "sparsity": 0.94,
        "sigma": 1.2667028204891229,
        "bias": 8.680828069765185e-05,
    },
    SINE.name: {
        "rho": 0.8353366916477455,
        "sparsity": 0.96,
        "sigma": 1.5641523755434774,
        "bias": 7.422063288375644e-06,
    },
    HENON.name: {
        'rho': 0.4141940005583434, 
        'sparsity': 0.9725, 
        'sigma': 0.06839377586777066, 
        'bias': 0.5877173747446095,
    },
}


def build_esn(system, T0=50, T1=100):
    kw = ESN_HYPERPARAMS[system.name]
    x = gen_data(system.f, system.x0, system.dim, T1, device)
    rc = RC(device, seed, system.dim, dim_r, **kw)
    rc.train(x[:, :T0 + 1], x[:, T0 + 1:T1 + 1], pt.zeros((dim_r, 1), device=device))
    return rc

def one_step_epsilon(system, rc, grid_samples=2000, warmup=50, seed=seed):
    rng = np.random.default_rng(seed)
    if system.dim == 1:
        xs = np.linspace(system.domain_min[0], system.domain_max[0], grid_samples).reshape(-1, 1)
    else:
        xs = rng.uniform(system.domain_min, system.domain_max, size=(grid_samples, system.dim))
    errs = np.array([np.linalg.norm((rc.W_o @ rc.warmup_reservoir(x, warmup)).cpu().numpy().flatten() - system.f(x)) for x in xs])
    return np.max(errs)

def  experiment_system_info(system):
    rc = build_esn(system)
    eps = one_step_epsilon(system, rc)
    lam = lyap_max_nd(system.f, system.Df, system.x0, system.dim, n_trans=2000, n_iter=20000)
    lam = np.atleast_1d(lam)[0]
    n_max = (1 / lam) * np.log(system.diam / eps)
    return dict(domain_min=system.domain_min, domain_max=system.domain_max, diam=system.diam, lam=lam, lip_const=system.L, eps=eps, n_max=n_max)


def experiment_fixed_points(system, ns=(1, 2, 4), n_starts=400):
    print(f"\n... Fixed points of f^n  [{system.name}] ...")
    rc = build_esn(system)
    fp = Fp_Analysis(rc)
    eps = one_step_epsilon(system, rc)
    rows = []
    for n in ns:
        true_pts = find_fixed_points_nd(system.f, system.dim, system.domain_min, system.domain_max, n=n, n_starts=n_starts, Df=system.Df)
        pairs = fp.match_to(true_pts, n, system.domain_min, system.domain_max, n_starts=n_starts)
        bound = global_lipschitz_bound(eps, system.L, n)
        print(f"Fix(f^{n}): true={len(true_pts)}")
        for x_true, x_esn in pairs:
            if x_esn is None:
                print(f"   n={n}  x*={x_true}  ESN: NOT FOUND")
                rows.append(dict(n=n, x_true=x_true.tolist(), x_esn=None, err=None, bound=bound))
                continue
            err = np.linalg.norm(x_esn - x_true)
            Jtrue = comp_jac(system.Df, system.f, x_true, n)
            true_stab, true_ev = classify_stability(Jtrue)
            esn_stab, esn_ev = fp.stability_at(x_esn, n)
            ok = "OK" if err <= bound else "**PROBLEM**"
            print(f"   n={n}  x*={x_true}  esn={x_esn}  err={err:.3e}  bound={bound:.3e} true_evs={true_ev} esn_evs={esn_ev} true={true_stab:10s}  esn={esn_stab:10s} {ok}")
            rows.append(dict(n=n, x_true=x_true.tolist(), x_esn=x_esn.tolist(), err=err, bound=bound, true_evs=true_ev.tolist(), esn_evs=esn_ev.tolist(), true_stab=true_stab, esn_stab=esn_stab))
    return rows

def experiment_lyapunov_scaling(system, ns=(1, 2, 3, 4, 5), n_trans=10000, n_iter=100000):
    print(f"\n... Lyapunov scaling  [{system.name}] ...")
    rc = build_esn(system)
    lyp = Lyp_Spectrum(rc)
    lam_true = lyap_nd(system.f, system.Df, system.x0, system.dim, n_trans=n_trans, n_iter=n_iter)
    lam_true = np.sort(np.atleast_1d(lam_true))[::-1]

    lam1_hat = lyp.lyapunov_spectrum_n(rc.r_T1.cpu().numpy(), n=1, n_trans=n_trans, n_iter=n_iter)[:system.dim]
    print("lambda(f) true=" + np.array2string(lam_true, precision=5) + "  esn(top " + str(system.dim) + ")=" + np.array2string(lam1_hat, precision=5))
    print(f"{'n':>3}{'k':>3}{'true n*lam':>13}{'scaled':>13}{'direct':>13}{'rel_err':>8}")
    rows = []
    for n in ns:
        direct = lyp.lyapunov_spectrum_n(rc.r_T1.cpu().numpy(), n=n, n_trans=n_trans, n_iter=n_iter)[:system.dim]
        true_n = n * lam_true
        scaled = n * lam1_hat
        rel = 100 * np.abs(direct - true_n) / np.abs(true_n)
        for k in range(system.dim):
            print(f"{n:>3}{k+1:>3}{true_n[k]:>13.5f}{scaled[k]:>13.5f}{direct[k]:>13.5f}{rel[k]:>8.2f}")
        rows.append(dict(n=n, true_n=true_n.tolist(), scaled=scaled.tolist(), direct=direct.tolist(), rel_err=rel.tolist()))
    return dict(lam_true=lam_true.tolist(), lam1_hat=lam1_hat.tolist(), rows=rows)

def experiment_bounds(system, n_max=12, save_dir="."):
    print(f"\n... Error bounds  [{system.name}] ...")
    rc = build_esn(system)
    fp = Fp_Analysis(rc)
    eps = one_step_epsilon(system, rc)
    lam = lyap_max_nd(system.f, system.Df, system.x0, system.dim, n_trans=2000, n_iter=20000)
    lam = np.atleast_1d(lam)[0]
    L = system.L
    print(f"eps={eps:.3e}  L={L:.4f}  lambda_max={lam:.4f}")
    ns = np.arange(1, n_max + 1)
    esn_vals = [fp._hat_fn(system.x0, n, 50)[1] for n in ns]
    true_vals = [comp(system.f, system.x0, n) for n in ns]
    En = [np.linalg.norm(e - t) for e, t in zip(esn_vals, true_vals)]
    gL = [global_lipschitz_bound(eps, L, n) for n in ns]
    lJ = [local_jacobian_bound(eps, system.f, system.Df, system.x0, n) for n in ns]
    ly = [lyapunov_bound(eps, lam, n) for n in ns]
    print(f"{'n':>3}{'E_n':>14}{'globalLip':>14}{'localJac':>14}{'Lyap':>14}")
    for i, n in enumerate(ns):
        print(f"{n:>3}{En[i]:>14.3e}{gL[i]:>14.3e}{lJ[i]:>14.3e}{ly[i]:>14.3e}")
    plt.figure(figsize=(7, 5))
    plt.semilogy(ns, En, 'ko-', label='actual $E_n$')
    plt.semilogy(ns, gL, 'r--', label='global Lipschitz')
    plt.semilogy(ns, lJ, 'b-.', label='local Jacobian')
    plt.semilogy(ns, ly, 'g:', label=r'$\varepsilon e^{n\lambda_{\max}}$')
    plt.xlabel('$n$')
    plt.ylabel('error')
    plt.legend(fontsize=8)
    plt.title(f'Error vs bounds — {system.name}')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/bounds_{system.name.split()[0].lower()}.png", dpi=150)
    plt.close()
    return dict(eps=eps, L=L, lam=lam, rows=[dict(n=int(n), En=e, gL=g, lJ=l, ly=y) for n, e, g, l, y in zip(ns, En, gL, lJ, ly)])

def experiment_fp_residual(system, ns=range(1, 13), x_star=None):
    print(f"\n... Fixed-point residual growth  [{system.name}] ...")
    rc = build_esn(system)
    fp = Fp_Analysis(rc)
    eps = one_step_epsilon(system, rc)
    if x_star is None:
        true_pts = find_fixed_points_nd(system.f, system.dim, system.domain_min, system.domain_max, n=1, Df=system.Df)
        if len(true_pts) == 0:
            print("   no fixed point(s) found")
            return None
    rows = []
    for n in ns:
        for k in range(len(true_pts)):
            x_star = true_pts[k]
            residual = np.linalg.norm(fp._hat_fn(x_star, n, 50)[1] - x_star)
            bound = global_lipschitz_bound(eps, system.L, n)
            ok = residual <= bound
            print(f"   x*={x_star}  n={n:2d} k={k+1:2d} residual={residual:.3e}  bound={bound:.3e}  {'OK' if ok else '**VIOLATION**'}")
            rows.append(dict(n=n, k=k+1, residual=residual, bound=bound))
    return dict(xstars=true_pts.tolist(), eps=eps, rows=rows)

def experiment_correlation_maps(system, ns=(1, 2, 3, 4), save_dir=".", n_points=500):
    rc = build_esn(system)
    fp = Fp_Analysis(rc)
    orbit = [system.x0]
    for _ in range(n_points + max(ns) + 50):
        orbit.append(system.f(orbit[-1]))
    orbit = np.array(orbit[50:])
    xs_sample = orbit[np.random.default_rng(4).choice(len(orbit) - max(ns), size=n_points, replace=False)]

    fig, axes = plt.subplots(1, len(ns), figsize=(3.75 * len(ns), 4.0))
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, ns):
        true_pts = np.array([comp(system.f, x, n) for x in xs_sample])
        esn_pts = np.array([fp._hat_fn(x, n, 50)[1] for x in xs_sample])
        if system.dim == 1:
            ax.scatter(xs_sample[:, 0], true_pts[:, 0], s=10, color='g', label='true $f^n$', alpha=0.7)
            ax.scatter(xs_sample[:, 0], esn_pts[:, 0], s=10, color='r', marker='x', label=r'ESN $\hat f^n$', alpha=0.7)
            ax.set_xlabel('$x_t$')
            ax.set_ylabel('$x_{t+n}$')
        else:
            ax.scatter(true_pts[:, 0], true_pts[:, 1], s=10, color='g', label='true $f^n$', alpha=0.7)
            ax.scatter(esn_pts[:, 0], esn_pts[:, 1], s=10, color='r', marker='x', label=r'ESN $\hat f^n$', alpha=0.7)
            ax.set_xlabel('$x_{t+n}$')
            ax.set_ylabel('$y_{t+n}$')
        ax.set_title(f'$n={n}$')
    axes[0].legend(fontsize=8)
    fig.suptitle(f'True vs ESN composed prediction — {system.name}')
    fig.tight_layout()
    fname = f"{save_dir}/correlation_{system.name.split()[0].lower()}.png"
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"saved {fname}")



FP_NS = {LOGISTIC.name: (1, 2, 3, 4), SINE.name: (1, 2, 3, 4), HENON.name: (1, 2, 3, 4)}
all_results = {}

for s in SYSTEMS:
    all_results[s.name] = {
        "info": experiment_system_info(s),
        "fixed_points": experiment_fixed_points(s, ns=FP_NS[s.name]),
        "lyapunov": experiment_lyapunov_scaling(s, n_trans=10000, n_iter=100000),
        "bounds": experiment_bounds(s),
        "fp_residual": experiment_fp_residual(s),
    }    
    experiment_correlation_maps(s, ns=FP_NS[s.name])
with open("results.json", "w") as fh:
    json.dump(all_results, fh, indent=2, default=str)
print("Done")
