"""exp2: Experiment 2 (true periodic points and fixed points).

Checks:
  periodic points theorem        residual ||fhat_n(x*) - x*|| at each true periodic point x* of f^n (n in PP_NS,
                                 reservoir driven along the true orbit) vs the global/local x exact/effective bounds
                                 and the uniform bound, with the root-finding residual ||f^n(x*) - x*|| as slack
  closed-curve order             Lorenz n = 16: Fix(f^n) is a closed curve; one orbit of f (n points) is used instead
  fixed-point residual growth    ||fhat_{t+n} - x*|| from each true fixed point of f (constant-input reservoir
                                 state), leads 1 .. n_lead, vs the same bounds
  completeness (maps)            true points found by multistart Newton vs the exact count of real fixed points of
                                 f^n in K (sympy: root count for logistic, Groebner basis for Henon); prime periods
  Lorenz equilibria              vs the analytic values, and the multipliers of the linearisation
Figures: periodic_true.png and fp_residual.png.
Run:  python exp2.py
"""
import json, math, os
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import figstyle as fs
fs.apply()
from esn import ESN
from system import SYSTEMS, R_LOG, A_HEN, B_HEN, RHO, BETA, SETUP, HP, PP_NS, CLOSED_CURVE_ORDERS, true_points, closed_orbit_sample, ell_pairs, seed_info

# ------------------------------------------------------------------ settings
OUT_DIR = "out"
# reservoir seed: the best one per system, chosen once by seedscan.py (out/seeds.json)
TRUE_STARTS = {"logistic": 200, "henon": 200, "lorenz": 40}   # Newton starts per order for the true periodic points
WARM = 1000                                 # length of the periodic history that drives the reservoir before x*
CONST_STEPS = 1000                          # constant-input steps for the reservoir state at a fixed point
N_EXTRA = 15                                # fp_residual figure: leads 1 .. ceil(n_max) + N_EXTRA (capped at n_lead)
REL_TOL, ABS_TOL = 1e-9, 1e-12              # slack: relative, and absolute (times diam K)
PRIM_TOL = 1e-6                             # x has minimal period k if ||f^k(x) - x|| <= PRIM_TOL * diam K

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


def eps1_of(S, esn, data):
    """eps_1 over the test origins (used to pick the representative seed)."""
    idx = data["idx"]
    r0 = esn.drive(data["x_n"][:idx[-1] + 1])[idx]
    d0 = np.linalg.norm(S.to_phys(esn.run(r0, 1)[:, 0]) - S.f(data["x"][idx]), axis=1)
    return float(d0[S.in_K(data["x"][idx])].max())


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


def n_show(nmax, n_lead):
    """Number of leads shown in the fixed-point figure: n_max + N_EXTRA."""
    return int(min(n_lead, math.ceil(nmax) + N_EXTRA))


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


# ------------------------------------------------------------------ Experiment 2
BOUNDS = ("global_exact", "global_effective", "local_exact", "local_effective")


def iterate(S, x, n):
    """True orbit f^0(x) .. f^n(x), shape (n+1, dim)."""
    X = [np.asarray(x, dtype=float)]
    for _ in range(n):
        X.append(S.f(X[-1][None])[0])
    return np.array(X)


def min_period(S, x, n):
    """Minimal period of x among the divisors of n (x is a fixed point of f^n)."""
    X = iterate(S, x, n)
    return next(k for k in range(1, n + 1) if n % k == 0 and np.linalg.norm(X[k] - x) <= PRIM_TOL * S.diam)


def periodic_rows(S, esn, pts_by_n):
    """One row per true periodic point x* of f^n (periodic points theorem, true periodic points part)."""
    rows = []
    for n, pts in pts_by_n.items():
        part = []
        for x in pts:
            Xt = iterate(S, x, n)
            hist = np.vstack([np.tile(Xt[:n], (WARM // n + 1, 1)), x[None]])        # ... x_{n-1}, then x* again
            r = esn.drive(S.to_norm(hist))[-1]                                      # state that has just received x*
            Xh = np.vstack([x[None], S.to_phys(esn.run(r[None], n)[0])])
            d = diag(S, Xh[:, None], Xt[:, None]); i = n - 1
            row = dict(n=n, x=x, prime_period=bool(min_period(S, x, n) == n), residual=float(np.linalg.norm(Xh[n] - x)), root_residual=float(np.linalg.norm(Xt[n] - x)),
                       eps=float(d["eps"][i, 0]), admissible=bool(d["admissible"][i, 0]), BL=float(d["BL"][i, 0]))
            for k in BOUNDS:
                row[k] = float(d[k][i, 0])
            part.append(row)
        eps_u = max([r["eps"] for r in part if r["admissible"]] or [float("nan")])  # eps_n(P) over the admissible points
        for r in part:
            r["bound_uniform"] = r["BL"] * eps_u
            bounds = [r[k] for k in BOUNDS] + [r["bound_uniform"]]
            r["viol_any_bound"] = bool(r["admissible"] and any(viol(r["residual"], b + r["root_residual"], S.diam) for b in bounds))
            r["nonvacuous"] = int(sum(b < S.diam for b in bounds)) if r["admissible"] else 0
        rows += part
    return rows

def exact_count(S, n):
    """Exact number of real fixed points of f^n in K (sympy, rational parameters; logistic and Henon only)."""
    if sp is None or S.dim > 2:
        return None
    lo, hi = sp.Rational(float(S.lo[0])), sp.Rational(float(S.hi[0]))
    if S.dim == 1:
        x, r = sp.symbols("x"), sp.Rational(str(R_LOG))
        f = x
        for _ in range(n):
            f = sp.expand(r * f * (1 - f))
        return int(sp.Poly(f - x, x).count_roots(lo, hi))
    a, b = sp.Rational(str(A_HEN)), sp.Rational(str(B_HEN))
    xs = sp.symbols("x0:%d" % n)
    eqs = [xs[(k + 1) % n] - (1 - a * xs[k] ** 2 + b * xs[(k - 1) % n]) for k in range(n)]
    uni = [g for g in sp.groebner(eqs, *xs[::-1], order="lex").exprs if g.free_symbols <= {xs[0]}]
    return int(sp.Poly(max(uni, key=lambda g: sp.degree(g, xs[0])), xs[0]).count_roots(lo, hi))


def fixed_point_rows(S, esn, fixed_pts, n_lead):
    """Residual ||xhat_{t+n} - x*|| from each true fixed point of f, n = 1 .. n_lead."""
    out = []
    for k, x in enumerate(fixed_pts):
        r = esn.const_state(S.to_norm(x), CONST_STEPS)
        Xt = iterate(S, x, n_lead)
        Xh = np.vstack([x[None], S.to_phys(esn.run(r[None], n_lead)[0])])
        d = diag(S, Xh[:, None], Xt[:, None])
        resid = np.linalg.norm(Xh[1:] - x, axis=1)
        slack = np.linalg.norm(Xt[1:] - x, axis=1)
        adm = d["admissible"][:, 0]
        bounds = {k2: d[k2][:, 0] for k2 in BOUNDS}
        bad = np.zeros(n_lead, dtype=bool); nonvac = 0
        for b in bounds.values():
            bad |= viol(resid, b + slack, S.diam) & adm
            nonvac += int(((b < S.diam) & adm).sum())
        out.append(dict(k=k + 1, x=x, residual=resid, admissible=adm, n_violations=int(bad.sum()), n_adm=int(adm.sum()), nonvacuous=nonvac, **bounds))
    return out


# ------------------------------------------------------------------ figures
def shared_legend(fig, axes, ncol):
    """One shared legend in a row at the bottom of the figure."""
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=ncol, fontsize=8)


def savefig(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


N_COLOUR = {1: BLACK, 2: BLUE, 3: GREEN, 4: VERM, 16: "#CC79A7"}       # one colour per period n, the same in every panel


def fig_stats(S, rows):
    """Numbers behind Figure on true periodic points of prime period n: tightest of the five bounds, the smallest global bound and the
    realised residual, all divided by diam(K), per n; and whether every point lies on or below the diagonal."""
    rows = [r for r in rows if r["admissible"] and r["prime_period"]]
    res = np.array([max(r["residual"], 1e-17) for r in rows]) / S.diam
    bnd = np.array([min([r[k] for k in BOUNDS] + [r["bound_uniform"]]) for r in rows]) / S.diam
    glo = np.array([min(r["global_exact"], r["global_effective"]) for r in rows]) / S.diam
    stats = {}
    for n in sorted({r["n"] for r in rows}):
        sel = np.array([r["n"] == n for r in rows])
        stats[n] = dict(points=int(sel.sum()), tightest_over_diam_min=float(bnd[sel].min()), tightest_over_diam_max=float(bnd[sel].max()),
                        global_over_diam_min=float(glo[sel].min()), residual_over_diam_max=float(res[sel].max()),
                        max_residual_over_bound=float((res[sel] / bnd[sel]).max()),              # <= 1 means on or below the diagonal; slightly above 1 is within the tolerance below
                        on_or_below_diagonal=bool((res[sel] <= bnd[sel] * (1 + REL_TOL) + ABS_TOL).all()))   # same tolerance as the violation criterion (relative REL_TOL plus ABS_TOL * diam(K))
    return stats


def local_crossing(S, f, m):
    """First lead n <= m at which the effective local bound (admissible leads only) exceeds diam(K)."""
    lb = np.where(f["admissible"][:m], f["local_effective"][:m], np.nan)
    cross = np.flatnonzero(lb > S.diam)
    return int(cross[0]) + 1 if len(cross) else None


def fig_periodic_true(panels, path):
    """Periodic points theorem at the true points of prime period n: one dot per point at (tightest bound, residual) /
    diam(K); every dot lies on or below the diagonal. Lorenz n = 16 (closed orbit): one cycle of f."""
    fig, axes = plt.subplots(1, len(panels), figsize=(fs.W2, 2.7), layout="constrained"); axes = np.atleast_1d(axes)
    for k, (ax, (S, rows, seed)) in enumerate(zip(axes, panels)):
        rows = [r for r in rows if r["admissible"] and r["prime_period"]]
        res = np.array([max(r["residual"], 1e-17) for r in rows]) / S.diam
        bnd = np.array([min([r[k_] for k_ in BOUNDS] + [r["bound_uniform"]]) for r in rows]) / S.diam
        lo, hi = min(res.min(), bnd.min()) / 3, max(res.max(), bnd.max()) * 3
        ax.fill_between([lo, hi], [lo, hi], [hi, hi], color=VERM, alpha=0.08, lw=0)
        ax.plot([lo, hi], [lo, hi], "--", c=GRAY, lw=1.0)
        ax.text(0.05, 0.95, "bound violated", transform=ax.transAxes, color=VERM, fontsize=8, va="top")
        ax.text(0.95, 0.05, "bound holds", transform=ax.transAxes, color=GRAY, fontsize=8, ha="right")
        for n in sorted({r["n"] for r in rows}):
            sel = np.array([r["n"] == n for r in rows])
            closed = n in CLOSED_CURVE_ORDERS.get(S.name, ())
            ax.scatter(bnd[sel], res[sel], s=10, c=N_COLOUR.get(n, GRAY), edgecolors="white", linewidths=0.5, zorder=3,
                       label=f"$n={n}$" + (" (one orbit)" if closed else ""))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=r"tightest bound / diam$(K)$")
        fs.panel_label(ax, f"({'abc'[k]}) {fs.short_name(S)}, seed {seed}")
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel(r"residual / diam$(K)$")
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="outside lower center", ncol=len(seen))
    fs.save(fig, path); plt.close(fig)


def fig_fp_residual(panels, path):
    """Residual growth from true fixed points, with bounds, over the first m leads."""
    fig, axes = plt.subplots(1, len(panels), figsize=(fs.W2, 3.0), layout="constrained"); axes = np.atleast_1d(axes)
    for k, (ax, (S, fps, m, seed)) in enumerate(zip(axes, panels)):
        ns = np.arange(1, m + 1)
        for f, c, mk in zip(fps, (BLACK, GREEN, GRAY), ("o", "s", "^")):
            ax.semilogy(ns, np.maximum(f["residual"][:m], 1e-17), mk + "-", c=c, ms=1.8, lw=0.7, label=f"residual at $x^*_{f['k']}$")
        f = fps[0]
        ax.semilogy(ns, np.where(f["admissible"][:m], f["global_effective"][:m], np.nan), "--", c=VERM, label="global bound")
        ax.semilogy(ns, np.where(f["admissible"][:m], f["local_effective"][:m], np.nan), "-.", c=BLUE, label="local bound")
        ax.axhline(S.diam, color=GRAY, lw=0.8, label=r"diam$(K)$")
        n_c = local_crossing(S, fps[0], m)                                                 # first lead at which the local bound exceeds diam(K)
        if n_c is not None:
            ax.axvline(n_c, color=BLUE, lw=0.8, ls=":")
            ax.text(n_c + 0.02 * m, 2e-12, rf"$n={n_c}$", fontsize=8, color=BLUE, va="bottom")
        ax.set(xlabel="lead $n$", ylim=(1e-12, 1e2 * S.diam), xlim=(1, m))
        fs.panel_label(ax, f"({'abc'[k]}) {fs.short_name(S)}, seed {seed}")
        if k: ax.tick_params(labelleft=False)
    axes[0].set_ylabel(r"$\|\hat x_{t+n}-x^*\|$")
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="outside lower center", ncol=len(seen)) 
    fs.save(fig, path); plt.close(fig)


# ------------------------------------------------------------------ run
file_name = os.path.basename(__file__)
banner = f"=== RUNNING: {file_name} ==="
border = "=" * len(banner)
print(f"\n{border}\n{banner}\n{border}\n")
os.makedirs(f"{OUT_DIR}/fig", exist_ok=True)
config = dict(OUT_DIR=OUT_DIR, TRUE_STARTS=TRUE_STARTS, WARM=WARM, CONST_STEPS=CONST_STEPS,
              N_EXTRA=N_EXTRA, REL_TOL=REL_TOL, ABS_TOL=ABS_TOL,
              PP_NS={k: v for k, v in PP_NS.items()}, SETUP=SETUP, HP=HP)
out, fig_per, fig_fp = {}, [], []
g = dict(periodic_adm=0, periodic_viol=0, periodic_nonvac=0, fixed_point_adm=0, fixed_point_viol=0, fixed_point_nonvac=0)
for S in SYSTEMS:
    data, key = make_data(S), key_of(S)
    pts_by_n = {n: true_points(S, n, TRUE_STARTS[key]) for n in PP_NS[S.name]}
    for n in CLOSED_CURVE_ORDERS.get(S.name, ()):                                 # closed curve of fixed points: a fixed sample, not the Newton roots
        pts_by_n[n] = closed_orbit_sample(S, pts_by_n[n], n, per_step=1)      # one cycle of f: n points
    fixed = pts_by_n[1] if 1 in pts_by_n else true_points(S, 1, TRUE_STARTS[key])
    SEEDS = [seed_info(S, OUT_DIR)["best"]]
    per_seed, store, eps1 = {}, {}, {}
    for seed in SEEDS:
        esn = make_esn(S, data, seed)
        eps1[seed] = eps1_of(S, esn, data)
        prow = periodic_rows(S, esn, pts_by_n)
        frow = fixed_point_rows(S, esn, fixed, data["n_lead"])
        store[seed] = (prow, frow)
        per_seed[seed] = dict(
            eps1=eps1[seed], n_periodic=len(prow), periodic_adm=sum(r["admissible"] for r in prow),
            periodic_viol=sum(r["viol_any_bound"] for r in prow), periodic_nonvac=sum(r["nonvacuous"] for r in prow),
            fixed_point_adm=sum(f["n_adm"] for f in frow), fixed_point_viol=sum(f["n_violations"] for f in frow),
            fixed_point_nonvac=sum(f["nonvacuous"] for f in frow), periodic=prow,
            fixed_points=[dict(k=f["k"], x=f["x"], n_violations=f["n_violations"], n_adm=f["n_adm"], residual=f["residual"],
                               global_effective=f["global_effective"], local_effective=f["local_effective"],
                               global_exact=f["global_exact"], local_exact=f["local_exact"],
                               admissible=f["admissible"].astype(int)) for f in frow])
    rep = SEEDS[pick_rep([eps1[s] for s in SEEDS])]
    e1 = eps1[rep]
    m = n_show(nmax_of(S, e1), data["n_lead"])
    fig_per.append((S, store[rep][0], rep)); fig_fp.append((S, store[rep][1], m, rep))
    t = {k: sum(per_seed[s][k] for s in SEEDS) for k in ("periodic_adm", "periodic_viol", "periodic_nonvac", "fixed_point_adm", "fixed_point_viol", "fixed_point_nonvac")}
    t["n_periodic"] = sum(per_seed[s]["n_periodic"] for s in SEEDS)
    for k in g:
        g[k] += t[k]
    print(f"[{S.name}] diam K={S.diam:.4g}  L={S.L:.4g}  lambda={S.lam:.4f}  n_lead={data['n_lead']}  "
          f"rep seed {rep}: eps_1={e1:.3e}  n_max={nmax_of(S, e1):.1f}")
    print("  true points per n: " + ", ".join(f"n={n}: {len(p)}" for n, p in pts_by_n.items()))
    prim = [r for r in store[rep][0] if r["prime_period"]]
    by_order = {}
    for n in pts_by_n:
        rn = [r for r in store[rep][0] if r["n"] == n]
        by_order[n] = dict(found=len(pts_by_n[n]), exact=exact_count(S, n), prime_period=sum(r["prime_period"] for r in rn),
                   max_residual=max(r["residual"] for r in rn), max_root_residual=max(r["root_residual"] for r in rn))
        print(f"  n={n}: found {by_order[n]['found']}, exact {by_order[n]['exact']}, prime period n: {by_order[n]['prime_period']}, "
              f"max residual {by_order[n]['max_residual']:.2e}, max root-finding residual {by_order[n]['max_root_residual']:.1e}")
    equil = {}
    if S.dim == 3:   # Lorenz: equilibria against analytic values and their linearisation
        c = math.sqrt(BETA * (RHO - 1)); ana = np.array([[-c, -c, RHO - 1], [c, c, RHO - 1]])
        equil["max_dev_from_analytic"] = float(max(np.linalg.norm(ana - x, axis=1).min() for x in pts_by_n[1]))
        ev = np.linalg.eigvals(S.Df(pts_by_n[1][0][None])[0])
        equil["multiplier_moduli"] = sorted(float(m) for m in np.abs(ev)); equil["multiplier_arg_rad"] = float(np.angle(ev).max())
        print(f"  equilibria: max deviation from analytic {equil['max_dev_from_analytic']:.1e}; multiplier moduli {equil['multiplier_moduli']}; arg {equil['multiplier_arg_rad']:.3f}")
    print("  prime period n: " + ", ".join(f"n={n}: {sum(r['n'] == n for r in prim)}" for n in PP_NS[S.name]) + f"  (of {len(store[rep][0])} fixed points of the f^n)")
    print(f"  periodic points theorem (true periodic points part): {t['periodic_viol']} violations / {t['periodic_adm']} "
          f"admissible of {t['n_periodic']} (non-vacuous bound checks: {t['periodic_nonvac']})")
    print(f"  fixed-point residual growth: {t['fixed_point_viol']} violations / {t['fixed_point_adm']} admissible leads "
          f"(non-vacuous bound checks: {t['fixed_point_nonvac']})")
    fig4 = fig_stats(S, store[rep][0]); cross5 = local_crossing(S, store[rep][1][0], m)
    for n, d4 in fig4.items():
        print(f"  n={n}: {d4['points']} points; tightest bound / diam(K) in [{d4['tightest_over_diam_min']:.2e}, {d4['tightest_over_diam_max']:.2e}]; "
              f"smallest global bound / diam(K) {d4['global_over_diam_min']:.2e}; max residual / tightest bound {d4['max_residual_over_bound']:.6f}; "
              f"all on or below the diagonal (within tolerance): {d4['on_or_below_diagonal']}")
    print(f"  Effective local bound first exceeds diam(K) at lead {cross5} (leads shown: 1..{m})")
    out[S.name] = dict(key=key, dim=S.dim, diam=S.diam, L=S.L, lam=S.lam, n_lead=data["n_lead"], rep_seed=rep,
                       true_points={n: p for n, p in pts_by_n.items()}, by_order=by_order, equilibria=equil, seeds=per_seed, totals=t,
                       fig4=fig4, fig5_local_crossing_lead=cross5, fig5_leads_shown=m)
fig_periodic_true(fig_per, f"{OUT_DIR}/fig/periodic_true.png")
fig_fp_residual(fig_fp, f"{OUT_DIR}/fig/fp_residual.png")
with open(f"{OUT_DIR}/exp2.json", "w") as fh:
    json.dump(clean(dict(config=config, systems=out, grand_totals=g)), fh, default=jconv)
print(f"TOTAL exp2: {g['periodic_viol'] + g['fixed_point_viol']} violations in {g['periodic_adm'] + g['fixed_point_adm']} admissible cases "
      f"(periodic {g['periodic_viol']}/{g['periodic_adm']}, fixed-point leads {g['fixed_point_viol']}/{g['fixed_point_adm']}; "
      f"{g['periodic_nonvac'] + g['fixed_point_nonvac']} non-vacuous checks)")
print()
