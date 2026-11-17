"""exp3: Experiment 3 (periodic orbits of the autonomous reservoir G).

Roots r of G^n(r) = r (n in ORDERS) are found by multistart Newton in reservoir space (G^n and its Jacobian by
composing esn.G and esn.DG). For the outputs y_k = W_out G^k(r), mapped back with to_phys, with eta = ||G^n(r) - r||
and kappa = ||y_n - y_0||; ||W_out||_2 is the physical readout norm.

Checks:
  periodic points theorem        ||f^n(y_0) - y_0|| <= B_L(n) eps + kappa  (reservoir part; kappa = 0 for exact orbits)
  periodic-orbit detection       ||f^n(y_0) - y_0|| <= B_L(n) eps + ||W_out||_2 eta
  closure gap                    kappa <= ||W_out||_2 eta
  error accumulation lemma       E_n <= sum_k L^(n-1-k) delta_k  and  E_n <= B_L(n) eps_n
  local Jacobian error bound     E_n <= sum_k delta_k prod_{j>k} ell_j  and  <= eps_n sum_k prod_{j>k} ell_j,
                                 with E_n = ||y_n - f^n(y_0)|| for the orbit outputs
  matching (empirical)           admissible roots matched one-to-one to the true periodic points (the converse is not a theorem)
  closed-curve orders            roots grouped into G-orbits, each compared as a whole with the true closed orbit: distance to
                                 Fix(f^n), tracking error vs the true f-orbit from y_0, multipliers |eig DG^n| vs |eig Df^n|
Figures: cycles_<system>.png.
Run:  python exp3.py
"""
import json, math, os
import numpy as np
from scipy.optimize import linear_sum_assignment, least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from esn import ESN
from system import SYSTEMS, SETUP, HP, ORDERS, CLOSED_CURVE_ORDERS, true_points, closed_orbit_sample, solve_root, dedupe, ell_pairs, seed_info, fn_and_jac

# ------------------------------------------------------------------ settings
OUT_DIR = "out"
# reservoir seed: the best one per system, chosen once by seedscan.py (out/seeds.json)
TRUE_STARTS = {"logistic": 200, "henon": 200, "lorenz": 40}   # Newton starts per order for the true periodic points
N_STARTS = 300                              # multistart points per order in reservoir space (half from visited states, half uniform)
ROOT_TOL = 1e-6                             # Newton accepts ||G^n(r) - r|| <= ROOT_TOL; eta enters the bounds, so approximate roots are fine
DEDUPE_TOL = 1e-4                           # roots closer than this (reservoir space) are the same root
INFORMED_STARTS = False                     # add reservoir states driven along each true cycle to the Newton starts (False: independent matching)
WARM = 200                                  # history length used to build those informed starts
CURVE_TOL = 0.001                           # closed-curve orders: a cycle is on the true curve if all its points are within CURVE_TOL * diam K
SAME_CYCLE_TOL = 1e-3                       # closed-curve orders: roots this close (reservoir space) to the G-orbit of another root are the same cycle
PERIOD_TOL = 1e-4                           # closed-curve orders: ||G^k(r) - r|| below this means r has G-period k
MATCH_TOL = 0.05                            # a reservoir cycle point matches a true point if closer than MATCH_TOL * diam K
REL_TOL, ABS_TOL = 1e-9, 1e-12              # slack: relative, and absolute (times diam K)

np.seterr(all="ignore")

# colour palette for figure
BLACK, VERM, BLUE, GREEN, GRAY = "black", "#D55E00", "#0072B2", "#009E73", "0.55"

# ------------------------------------------------------------------ helpers
def viol(val, bound, diam):
    """True where val > bound beyond floating-point slack (elementwise)."""
    return val > bound * (1 + REL_TOL) + ABS_TOL * diam


def key_of(S):
    return S.name.split()[0].lower()


def make_data(S):
    """One orbit per system; test origins are the n_pairs steps right after training."""
    cfg = SETUP[S.name]
    T0, T1, n_lead = cfg["T0"], cfg["T1"], cfg["n_lead"]
    n_pairs = n_lead
    x = S.trajectory(T1 + n_pairs + n_lead)
    return dict(T0=T0, T1=T1, n_lead=n_lead, n_pairs=n_pairs, x=x, x_n=S.to_norm(x), idx=T1 + np.arange(n_pairs))


def make_esn(S, data, seed):
    return ESN(S.dim, seed=seed, **HP[S.name]).train(data["x_n"][:data["T1"]], data["T0"])


def states(esn, data):
    """Reservoir states along the true orbit: at the test origins, and all visited states from T0 on."""
    R = esn.drive(data["x_n"][:data["idx"][-1] + 1])
    return R[data["idx"]], R[data["T0"]:]


def eps1_of(S, esn, data, R0):
    d0 = np.linalg.norm(S.to_phys(esn.run(R0, 1)[:, 0]) - S.f(data["x"][data["idx"]]), axis=1)
    return float(d0[S.in_K(data["x"][data["idx"]])].max())


def diag(S, Xh, Xt, shrink=1.0):
    """Diagnostics of pseudo-orbits Xh (n+1, B, dim) vs true orbits Xt: local errors, E_n, admissibility, and the
    four bounds (global/local x exact/effective). Entry [n-1] is lead n."""
    n, B, dim = Xh.shape[0] - 1, Xh.shape[1], S.dim
    L = shrink * S.L
    fx = S.f(Xh[:-1].reshape(-1, dim)).reshape(n, B, dim)
    delta = np.linalg.norm(Xh[1:] - fx, axis=-1)                         # delta_k = ||xhat_{k+1} - f(xhat_k)||
    E = np.linalg.norm(Xh[1:] - Xt[1:], axis=-1)
    inK = S.in_K(Xt[:-1].reshape(-1, dim)).reshape(n, B) & S.in_K(Xh[:-1].reshape(-1, dim)).reshape(n, B)
    hyp = np.logical_and.accumulate(inK, axis=0)                         # both orbits in K for all steps before n
    ell = shrink * ell_pairs(S, Xt[:-1], Xh[:-1])
    eps = np.maximum.accumulate(delta, axis=0)                           # eps_n = max_{k<n} delta_k
    Sg, Sl, BL, P = (np.zeros(B) for _ in range(4))
    g_ex, l_ex, BLs, Ps = [], [], [], []
    for k in range(n):
        Sg = L * Sg + delta[k]
        Sl = ell[k] * Sl + delta[k]
        BL = L * BL + 1.0
        P = ell[k] * P + 1.0
        g_ex.append(Sg); l_ex.append(Sl); BLs.append(BL); Ps.append(P)
    g_ex, l_ex, BLs, Ps = map(np.array, (g_ex, l_ex, BLs, Ps))
    return dict(delta=delta, E=E, admissible=hyp, ell=ell, eps=eps, BL=BLs, global_exact=g_ex, local_exact=l_ex,
                global_effective=BLs * eps, local_effective=Ps * eps)


def nmax_of(S, eps1):
    """Practical prediction horizon n_max: lead at which eps (e^(n lam) - 1)/(e^lam - 1) reaches diam(K)."""
    return math.log(1 + (math.exp(S.lam) - 1) * S.diam / eps1) / S.lam


def pick_rep(values):
    v = np.array(values)
    return int(np.argmin(np.abs(v - np.median(v))))


def jconv(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def clean(o):
    """Replace inf/nan by None recursively (valid json)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


# ------------------------------------------------------------------ G^n and its Jacobian (chain rule)
def Gn_and_jac(esn, r, n):
    """G^n(r) and its Jacobian for a single state r of shape (dim_r,)."""
    J = np.eye(esn.dim_r)
    for _ in range(n):
        J = esn.DG(r[None])[0] @ J
        r = esn.G(r)
    return r, J


def find_roots(esn, n, starts):
    """Multistart Newton roots of G^n(r) - r = 0, de-duplicated. Shape (m, dim_r)."""
    def F(r):
        y, J = Gn_and_jac(esn, r, n)
        return y - r, J - np.eye(esn.dim_r)
    roots = []
    for r0 in starts:
        r, ok = solve_root(F, r0, tol=ROOT_TOL)
        if ok:
            roots.append(r)
    return dedupe(np.array(roots).reshape(-1, esn.dim_r), DEDUPE_TOL)


def iterate(S, x, n):
    """True orbit f^0(x) .. f^n(x), shape (n+1, dim)."""
    X = [np.asarray(x, dtype=float)]
    for _ in range(n):
        X.append(S.f(X[-1][None])[0])
    return np.array(X)


# ------------------------------------------------------------------ Experiment 3
def analyse_root(S, esn, r, n, w_norm):
    """Bound checks for one root r of G^n(r) = r (reservoir cycles part of the periodic points theorem / detection corollary)."""
    Y = S.to_phys(esn.run(r[None], n + 1)[0])                            # y_k = W_out G^k(r), k = 0..n (physical)
    Xt = iterate(S, Y[0], n)                                             # true orbit of y_0
    d = diag(S, Y[:, None], Xt[:, None]); i = n - 1
    eta = float(np.linalg.norm(Gn_and_jac(esn, r, n)[0] - r))            # ||G^n(r) - r||
    kappa = float(np.linalg.norm(Y[n] - Y[0]))
    resid = float(np.linalg.norm(Xt[n] - Y[0]))                          # ||f^n(y_0) - y_0||
    eps, BL, E_n = float(d["eps"][i, 0]), float(d["BL"][i, 0]), float(d["E"][i, 0])
    c = dict(r=r, y0=Y[0], eta=eta, kappa=kappa, residual=resid, eps=eps, admissible=bool(d["admissible"][i, 0]), E_n=E_n,
             bound_reservoir_cycles=BL * eps + kappa, bound_orbit_detection=BL * eps + w_norm * eta)
    c["ok_reservoir_cycles"] = not viol(resid, c["bound_reservoir_cycles"], S.diam)
    c["ok_orbit_detection"] = not viol(resid, c["bound_orbit_detection"], S.diam)
    c["ok_kappa_bound"] = not viol(kappa, w_norm * eta, S.diam)
    c["ok_error_accumulation"] = not any(viol(E_n, float(d[k][i, 0]), S.diam) for k in ("global_exact", "global_effective", "local_exact", "local_effective"))
    return c


def dist_to_fix(S, y, n):
    """Distance from y to Fix(f^n) of the discrete map"""
    t = S.f(y[None])[0] - y
    t /= np.linalg.norm(t)
    Q = np.linalg.svd(np.eye(S.dim) - np.outer(t, t))[0][:, :S.dim - 1]
    F = lambda d: fn_and_jac(S, (y + Q @ d)[None], n)[0][0] - (y + Q @ d)
    J = lambda d: (fn_and_jac(S, (y + Q @ d)[None], n)[1][0] - np.eye(S.dim)) @ Q
    sol = least_squares(F, np.zeros(S.dim - 1), jac=J, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return float(np.linalg.norm(sol.x)) if np.linalg.norm(sol.fun) <= 1e-9 else float("inf")


def cycle_report(S, esn, adm, n, true_pts, eq):
    """Closed-curve order: group admissible roots into G-cycles and compare each whole cycle with the true closed
    orbit — distance to Fix(f^n), tracking error vs the true f-orbit from y_0, multipliers |eig DG^n| vs |eig Df^n|."""
    tol = CURVE_TOL * S.diam
    p0 = next(p for p in true_pts if np.linalg.norm(S.f(p[None])[0] - p) > 1e-6)                # a non-equilibrium true point
    mu_true = np.sort(np.abs(np.linalg.eigvals(fn_and_jac(S, p0[None], n)[1][0])))[::-1]
    used, cycles, n_eq, n_other = set(), [], 0, 0
    eq_found = []
    for a, c in enumerate(adm):
        if a in used:
            continue
        r = c["r"]
        O = [r]
        for _ in range(n):
            O.append(esn.G(O[-1]))
        O = np.array(O)                                                   # O[k] = G^k(r), k = 0..n
        per = next((k for k in range(1, n + 1) if np.linalg.norm(O[k] - r) < PERIOD_TOL), None)
        members = [b for b, c2 in enumerate(adm) if np.min(np.linalg.norm(O[:n] - c2["r"], axis=1)) < SAME_CYCLE_TOL]
        used.update(members)
        if per == 1:                                                      # fixed point of G: should sit at a true equilibrium
            if np.min(np.linalg.norm(eq - c["y0"], axis=1)) <= tol:
                n_eq += 1
                eq_found.append((c["y0"], eq[np.argmin(np.linalg.norm(eq - c["y0"], axis=1))]))
            else:
                n_other += 1
            continue
        Y = S.to_phys(O[:n] @ esn.W_out.T)                                # the n outputs of the cycle (physical)
        Xt = iterate(S, Y[0], n - 1)                                      # true f-orbit started at y_0
        d_curve = max(dist_to_fix(S, y, n) for y in Y)
        mu = np.sort(np.abs(np.linalg.eigvals(Gn_and_jac(esn, r, n)[1])))[::-1]
        cyc = dict(period=per, n_roots_found=len(members), Y=Y, Xt=Xt, dist_to_orbit=d_curve,
                   tracking_error=float(np.max(np.linalg.norm(Y - Xt, axis=1))), mult=mu[:3], on_orbit=bool(d_curve <= tol))
        cycles.append(cyc)
        n_other += int(not cyc["on_orbit"])
    return dict(cycle_info=cycles, n_at_equilibrium=n_eq, n_other=n_other, mult_true=mu_true[:3],
                eq_found=np.array([a for a, _ in eq_found]).reshape(-1, S.dim), eq_true=np.array([b for _, b in eq_found]).reshape(-1, S.dim))


def match_true(S, adm, true_pts):
    """One-to-one matching of admissible cycle points to true periodic points (empirical)."""
    if not len(true_pts) or not adm:
        return 0, len(adm)
    Yd = np.array([c["y0"] for c in adm])
    cost = np.linalg.norm(true_pts[:, None, :] - Yd[None, :, :], axis=-1)
    tol = MATCH_TOL * S.diam
    matched = sum(cost[a, b] <= tol for a, b in zip(*linear_sum_assignment(cost)))
    return int(matched), int((cost.min(axis=0) > tol).sum())


def reservoir_cycles(S, esn, n, visited, true_pts, w_norm, seed, closed_curve=False, eq=None):
    rng = np.random.default_rng(seed + 100 + n)
    k = N_STARTS // 2
    starts = [visited[rng.choice(len(visited), size=min(k, len(visited)), replace=False)],
              rng.uniform(-1, 1, size=(N_STARTS - k, esn.dim_r))]
    if INFORMED_STARTS:
        for x in true_pts:
            Xt = iterate(S, x, n)
            hist = np.vstack([np.tile(Xt[:n], (WARM // n + 1, 1)), x[None]])
            starts.append(esn.drive(S.to_norm(hist))[-1][None])
    starts = np.vstack(starts)
    roots = find_roots(esn, n, starts)
    cycles = [analyse_root(S, esn, r, n, w_norm) for r in roots]
    adm = [c for c in cycles if c["admissible"]]
    extra = {}
    if not closed_curve:
        matched, spurious = match_true(S, adm, true_pts)
        n_true = len(true_pts)
    else:                                                                # closed orbit: compare whole cycles, no one-to-one matching of points
        extra = cycle_report(S, esn, adm, n, true_pts, eq)
        n_true, matched, spurious = 0, 0, extra["n_other"]               # 'spurious' = neither on the true orbit nor at an equilibrium
    return dict(n=n, n_true=n_true, n_found=len(cycles), n_adm=len(adm), n_matched=matched, n_spurious=spurious,
                extra=extra,
                viol_reservoir_cycles=sum(not c["ok_reservoir_cycles"] for c in adm), viol_orbit_detection=sum(not c["ok_orbit_detection"] for c in adm),
                viol_kappa_bound=sum(not c["ok_kappa_bound"] for c in cycles), viol_error_accumulation=sum(not c["ok_error_accumulation"] for c in adm),
                max_eta=max([c["eta"] for c in cycles] or [0.0]), cycles=cycles)


# ------------------------------------------------------------------ figure
def shared_legend(fig, axes, ncol):
    """One shared legend in a row at the bottom of the figure."""
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=ncol, fontsize=8)


def savefig(fig, path, bottom=0.08):
    fig.tight_layout(rect=(0, bottom, 1, 1)); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def fig_cycles(S, data, res_by_n, true_by_n, seed, path, closed_curve=(), true_orbit_rings=True):
    """True periodic points vs outputs W_out r of the admissible reservoir cycle points, one panel per n.
    Systems with dim > 1 are drawn in 2D: (x, y) for Henon, the (x, z) projection for Lorenz.
    Lorenz is drawn as one larger panel at n = 16: every reservoir orbit found is an 'x' in its own colour (red, blue, green = orbits 1, 2, 3,
    numbered as in Table 5), drawn as nested crosses (largest first) so that orbits whose points nearly coincide stay visible; the n = 1 fixed points
    (equilibria) are black; the true f-orbit started at each y_0 is a thin ring in the colour of its orbit (set true_orbit_rings=False to omit it)."""
    ns = list(res_by_n)
    single = S.dim > 2 and any(n in closed_curve for n in ns)
    if single:
        ns = [n for n in ns if n in closed_curve]
    fig, axes = plt.subplots(1, len(ns), figsize=(7.6, 5.6) if single else (max(6.0, 3.7 * len(ns) + 0.8), 4.3)); axes = np.atleast_1d(axes)
    c = [0, 1] if S.dim <= 2 else [0, 2]
    nm = ["x", "y", "z"]
    proj = f", ({nm[c[0]]}, {nm[c[1]]}) projection" if S.dim > 2 else ""
    bg = S.trajectory(3000, burn=1000) if S.dim > 1 else None        # attractor background
    ORBIT_COLS = ["#E41A1C", "#1F4FFF", "#12A150"]                    # period-16 reservoir orbits 1, 2, 3: red, blue, green
    ORBIT_SIZE, ORBIT_LW, RING_SIZE = (150, 85, 35), (1.8, 2.0, 2.2), (260, 150, 80)   # nested: orbit 1 largest, orbit 3 smallest
    BG_COL, CURVE_COL = "0.88", "0.62"                                # attractor and closed curve: light greys, so that the coloured crosses stand out
    for ax, n in zip(axes, ns):
        tp = true_by_n[n]
        det = np.array([x["y0"] for x in res_by_n[n]["cycles"] if x["admissible"]]).reshape(-1, S.dim)
        lab_true, lab_res = "true periodic points", r"reservoir orbits $W_{out}\tilde r$"
        if S.dim == 1:
            xs = np.linspace(S.lo[0], S.hi[0], 800)[:, None]; y = xs.copy()
            for _ in range(n):
                y = S.f(y)
            ax.plot(xs[:, 0], y[:, 0], "-", c=BLUE, lw=1, label=r"$f^n(x)$"); ax.plot(xs[:, 0], xs[:, 0], ":", c=GRAY, lw=1, label=r"$y=x$")
            if len(tp): ax.scatter(tp[:, 0], tp[:, 0], s=48, facecolors="none", edgecolors=BLACK, label=lab_true)
            if len(det): ax.scatter(det[:, 0], det[:, 0], s=24, c=VERM, marker="x", label=lab_res)
            ax.set(xlabel="$x$", ylabel=r"$f^n(x)$", ylim=(S.lo[0] - 0.1, S.hi[0] + 0.1))     # f^n dives far below K near x = 1: clip
        else:
            ax.scatter(bg[:, c[0]], bg[:, c[1]], s=1, c=BG_COL if single else "0.8", label="attractor", zorder=1)
            if n in closed_curve:                                            # closed curve of fixed points of f^16, with every reservoir orbit found
                ax.scatter(tp[:, c[0]], tp[:, c[1]], s=3, c=CURVE_COL, zorder=2)
                for q, cyc in enumerate(res_by_n[n]["extra"]["cycle_info"]):  # orbit 1 first (largest, bottom), orbit 3 last (smallest, on top)
                    col, k = ORBIT_COLS[q % 3], q % 3
                    if true_orbit_rings:
                        ax.scatter(cyc["Xt"][:, c[0]], cyc["Xt"][:, c[1]], s=RING_SIZE[k], facecolors="none", edgecolors=col, linewidths=0.9, zorder=3 + 0.1 * q)
                    ax.scatter(cyc["Y"][:, c[0]], cyc["Y"][:, c[1]], s=ORBIT_SIZE[k], c=col, marker="x", linewidths=ORBIT_LW[k], zorder=4 + 0.1 * q)
                ex = res_by_n[n]["extra"]
                if len(ex["eq_found"]):                                   # the two equilibria are the n = 1 fixed points
                    ax.scatter(ex["eq_true"][:, c[0]], ex["eq_true"][:, c[1]], s=70, facecolors="none", edgecolors=BLACK, linewidths=1.2, zorder=6)
                    ax.scatter(ex["eq_found"][:, c[0]], ex["eq_found"][:, c[1]], s=34, c=BLACK, marker="x", linewidths=1.5, zorder=6)
            else:
                if len(tp): ax.scatter(tp[:, c[0]], tp[:, c[1]], s=48, facecolors="none", edgecolors=BLACK, label=lab_true)
                if len(det): ax.scatter(det[:, c[0]], det[:, c[1]], s=24, c=VERM, marker="x", label=lab_res)
            ax.set(xlabel=f"${nm[c[0]]}$", ylabel=f"${nm[c[1]]}$")
        ax.set_title(f"$n={n}$" + (": closed curve, one whole orbit" if n in closed_curve else "") if not single else None)
        if single:                                                            # legend with fixed-size proxies: 4 columns x 2 rows, filled column by column
            pr = lambda **kw: Line2D([], [], ls="", **kw)
            H = [pr(marker=".", color=BG_COL, ms=6), pr(marker=".", color=CURVE_COL, ms=6)]
            L = ["attractor", r"true fixed points of $f^{16}$"]
            n_orb = len(res_by_n[ns[0]]["extra"]["cycle_info"])
            H += [pr(marker="x", color=ORBIT_COLS[q % 3], ms=7, mew=2) for q in range(n_orb)]; L += [f"$n=16$: reservoir orbit {q + 1}" for q in range(n_orb)]
            if true_orbit_rings:                                              # the rings are drawn in the colour of their orbit, so the entry shows one ring per orbit colour
                H += [tuple(pr(marker="o", mfc="none", mec=ORBIT_COLS[q % 3], ms=6, mew=1.1) for q in range(n_orb))]; L += [r"$n=16$: true $f$-orbit from $y_0$"]
            H += [pr(marker="o", mfc="none", mec=BLACK, ms=9, mew=1.2), pr(marker="x", color=BLACK, ms=7, mew=1.5)]; L += [r"$n=1$: true equilibria", r"$n=1$: reservoir fixed points"]
            fig.legend(H, L, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8, columnspacing=1.6, handletextpad=0.5, handlelength=2.6,
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)})
        else:
            shared_legend(fig, axes, ncol=4)    
    fig.suptitle(f"True vs reservoir periodic points of $f^n$\n{S.title}, seed {seed}{proj}", fontsize=10)
    savefig(fig, path, bottom=0.14 if single else 0.08)

# ------------------------------------------------------------------ run
file_name = os.path.basename(__file__)
banner = f"=== RUNNING: {file_name} ==="
border = "=" * len(banner)
print(f"\n{border}\n{banner}\n{border}\n")
os.makedirs(f"{OUT_DIR}/fig", exist_ok=True)
config = dict(OUT_DIR=OUT_DIR, TRUE_STARTS=TRUE_STARTS, N_STARTS=N_STARTS, ROOT_TOL=ROOT_TOL,
              DEDUPE_TOL=DEDUPE_TOL, MATCH_TOL=MATCH_TOL, REL_TOL=REL_TOL, ABS_TOL=ABS_TOL, ORDERS=ORDERS, SETUP=SETUP, HP=HP)
out = {}
keys = ("n_true", "n_found", "n_adm", "n_matched", "n_spurious", "viol_reservoir_cycles", "viol_orbit_detection", "viol_kappa_bound", "viol_error_accumulation")
g = {k: 0 for k in keys}
for S in SYSTEMS:
    data, key = make_data(S), key_of(S)
    true_by_n = {n: true_points(S, n, TRUE_STARTS[key]) for n in ORDERS[S.name]}
    for n in CLOSED_CURVE_ORDERS.get(S.name, ()):
        true_by_n[n] = closed_orbit_sample(S, true_by_n[n], n)
    SEEDS = [seed_info(S, OUT_DIR)["best"]]
    closed_curve = CLOSED_CURVE_ORDERS.get(S.name, ())
    per_seed, eps1, store = {}, {}, {}
    for seed in SEEDS:
        esn = make_esn(S, data, seed)
        R0, visited = states(esn, data)
        eps1[seed] = eps1_of(S, esn, data, R0)
        Wp = (S.to_phys(esn.W_out.T) - S.to_phys(np.zeros(S.dim))).T
        w_norm = float(np.linalg.norm(Wp, 2))
        store[seed] = {n: reservoir_cycles(S, esn, n, visited, true_by_n[n], w_norm, seed, n in closed_curve, true_by_n.get(1)) for n in ORDERS[S.name]}
        per_seed[seed] = dict(eps1=eps1[seed], w_out_norm_phys=w_norm, orders=store[seed])
    rep = SEEDS[pick_rep([eps1[s] for s in SEEDS])]
    fig_cycles(S, data, store[rep], true_by_n, rep, f"{OUT_DIR}/fig/cycles_{key}.png", closed_curve)
    t = {k: sum(r[k] for s in SEEDS for r in store[s].values()) for k in keys}
    out[S.name] = dict(key=key, dim=S.dim, diam=S.diam, L=S.L, lam=S.lam, n_lead=data["n_lead"], rep_seed=rep,
                       true_points=true_by_n, seeds=per_seed, totals=t)
    for k in keys:
        g[k] += t[k]
    e1 = eps1[rep]
    print(f"[{S.name}] diam K={S.diam:.4g}  L={S.L:.4g}  lambda={S.lam:.4f}  n_lead={data['n_lead']}  "
          f"rep seed {rep}: eps_1={e1:.3e}  n_max={nmax_of(S, e1):.1f}")
    for n in ORDERS[S.name]:
        r = store[rep][n]
        if n in closed_curve:
            ex = r["extra"]; cyc = ex["cycle_info"]
            print(f"  rep seed, n={n}: Fix(f^{n}) is a closed curve; {r['n_found']} roots of G^{n} (admissible {r['n_adm']}) = {len(cyc)} reservoir cycle(s) "
                  f"+ {ex['n_at_equilibrium']} equilibria; orbits on the true fixed-point curve {sum(c['on_orbit'] for c in cyc)}/{len(cyc)}, other {r['n_spurious']}; max eta {r['max_eta']:.1e}")
            print(f"    true orbit multipliers |eig Df^{n}|: {np.round(ex['mult_true'], 3)}")
            for q, c_ in enumerate(cyc, 1):
                print(f"    orbit {q}: prime period {c_['period']}, {c_['n_roots_found']}/{c_['period']} points found by Newton; all points within {c_['dist_to_orbit']:.4f} of Fix(f^{n}) "
                      f"(diam K {S.diam:.0f}); follows the true f-orbit from y_0 to within {c_['tracking_error']:.4f}; multipliers |eig DG^{n}|: {np.round(c_['mult'], 4)}")
            continue
        print(f"  rep seed, n={n}: true {r['n_true']}, found {r['n_found']} (admissible {r['n_adm']}), "
              f"matched {r['n_matched']}, spurious {r['n_spurious']}, max eta {r['max_eta']:.1e}")
    print(f"  chosen seed: found {t['n_found']} (admissible {t['n_adm']}), matched {t['n_matched']}/{t['n_true']} true, "
          f"spurious {t['n_spurious']}; violations: periodic points theorem (reservoir cycles part) {t['viol_reservoir_cycles']}, "
          f"periodic-orbit detection corollary {t['viol_orbit_detection']}, kappa bound {t['viol_kappa_bound']}, "
          f"error accumulation lemma {t['viol_error_accumulation']} / {t['n_adm']} admissible")
with open(f"{OUT_DIR}/exp3.json", "w") as fh:
    json.dump(clean(dict(config=config, systems=out, grand_totals=g)), fh, default=jconv)
nv = g["viol_reservoir_cycles"] + g["viol_orbit_detection"] + g["viol_kappa_bound"] + g["viol_error_accumulation"]
print(f"TOTAL exp3: {nv} violations in {g['n_adm']} admissible roots (found {g['n_found']}, "
      f"matched {g['n_matched']} of {g['n_true']} true, spurious {g['n_spurious']})")
print()
