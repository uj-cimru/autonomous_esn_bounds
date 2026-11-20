"""exp1: ESP check and Experiment 1 (error propagation).

Checks:
  ESP                            two copies driven by the same input; conditional Lyapunov exponent vs ln(rho)
  error accumulation lemma       E_n <= sum_k L^(n-1-k) delta_k  and  E_n <= B_L(n) eps_n
  error propagation theorem      uniform bound B_L(n) eps_n(P) over the admissible origins
  local Jacobian error bound     E_n <= sum_k delta_k prod_{j>k} ell_j  and  <= eps_n sum_k prod_{j>k} ell_j,
                                 plus the local <= global ordering
  practical prediction horizon   n_max vs the naive ln(diam/eps)/lambda, vs the observed saturation lead
  negative control               L and ell_k shrunk; the bounds must then fail
Figures: bounds_<system>.png and forecast.png.
Run:  python exp1.py
"""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import figstyle as fs
fs.apply()
from esn import ESN
from system import SYSTEMS, SETUP, HP, ell_pairs, seed_info

# ------------------------------------------------------------------ settings
OUT_DIR = "out"
# reservoir seed: the best one per system, chosen once by seedscan.py (out/seeds.json); the data orbit is the same for all seeds
THETA = 0.1                             # saturation threshold: median error >= THETA * diam(K)
SHRINK = {"logistic": 0.3, "henon": 0.3, "lorenz": 0.1}   # negative control: shrunk constants (Lorenz needs 0.1, its L is loose)
N_CLE = 3000                            # length of the driving orbit for the conditional Lyapunov exponent
T_TRANS_CLE = 500                       # transient steps discarded in the conditional Lyapunov exponent
ESP_STEPS = 300                         # length of the two-copy synchronisation test
N_EXTRA = 15                            # the bounds figures show leads 1 .. ceil(n_max) + N_EXTRA (capped at n_lead)
REL_TOL, ABS_TOL = 1e-9, 1e-12          # slack: relative, and absolute (times diam K)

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


def forecast(S, esn, data):
    """Origins (x_t, r_t) and autonomous forecasts. Returns Xh, Xt of shape (n_lead+1, n_pairs, dim) in physical coordinates."""
    idx, n_lead, x = data["idx"], data["n_lead"], data["x"]
    r0 = esn.drive(data["x_n"][:idx[-1] + 1])[idx]                       # reservoir driven by the TRUE past from r_0 = 0
    Xh = np.concatenate([x[idx][None], S.to_phys(esn.run(r0, n_lead)).transpose(1, 0, 2)])
    Xt = np.stack([x[idx + k] for k in range(n_lead + 1)])
    return Xh, Xt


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
        Sg = L * Sg + delta[k]                                           # sum_k L^(n-1-k) delta_k
        Sl = ell[k] * Sl + delta[k]                                      # sum_k delta_k prod_{j>k} ell_j
        BL = L * BL + 1.0                                                # B_L(n)
        P = ell[k] * P + 1.0                                             # sum_k prod_{j>k} ell_j
        g_ex.append(Sg); l_ex.append(Sl); BLs.append(BL); Ps.append(P)
    g_ex, l_ex, BLs, Ps = map(np.array, (g_ex, l_ex, BLs, Ps))
    return dict(delta=delta, E=E, admissible=hyp, ell=ell, eps=eps, BL=BLs, global_exact=g_ex, local_exact=l_ex,
                global_effective=BLs * eps, local_effective=Ps * eps)


def eps1_of(d):
    return float(d["delta"][0][d["admissible"][0]].max())


def pick_rep(values):
    """Index of the value closest to the median."""
    v = np.array(values)
    return int(np.argmin(np.abs(v - np.median(v))))


def n_show(hz, n_lead):
    """Number of leads shown in the bounds figures: n_max + N_EXTRA."""
    return int(min(n_lead, math.ceil(hz["nmax"]) + N_EXTRA))



def jconv(o):
    """json default: numpy -> python; inf/nan floats are handled by clean()."""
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


# ------------------------------------------------------------------ ESP
def esp_check(S, esn, seed, x_long_n):
    n2 = float(np.linalg.norm(esn.W_res, 2))
    d0 = float(np.linalg.norm(np.random.default_rng(seed).uniform(-1, 1, esn.dim_r)))   # ||r_0 - r_0'|| as in sync_error
    dist = esn.sync_error(x_long_n[:ESP_STEPS], seed)
    env = d0 * n2 ** np.arange(1, ESP_STEPS + 1)                                        # ||W||^(t+1) d0
    lam_c = float(esn.cond_lyap(x_long_n, T_trans=T_TRANS_CLE))
    log_rho = math.log(HP[S.name]["rho"])
    ok = bool(not viol(dist, env, 1.0).any() and lam_c <= log_rho + 1e-9)
    return dict(rho=HP[S.name]["rho"], norm2=n2, sym_err=float(np.linalg.norm(esn.W_res - esn.W_res.T)),
                lambda_cond=lam_c, log_rho=log_rho, max_ratio=float(np.max(dist / np.maximum(env, 1e-300))), ok=ok)


# ------------------------------------------------------------------ Experiment 1
def lead_rows(S, d):
    """One row per lead n: admissible count, medians, violation counts, non-vacuity counts."""
    N, B = d["E"].shape
    rows = []
    for n in range(1, N + 1):
        i = n - 1
        adm = d["admissible"][i]
        row = dict(n=n, n_adm=int(adm.sum()), med_E_all=float(np.median(d["E"][i])))
        if adm.any():
            E = d["E"][i]
            eps_P = float(d["eps"][i][adm].max())                        # eps_n(P): sup over admissible origins
            uni = float(d["BL"][i][0] * eps_P)                           # uniform bound B_L(n) eps_n(P)
            bnd = {k: d[k][i] for k in ("global_exact", "global_effective", "local_exact", "local_effective")}
            row.update(eps_n_P=eps_P, bound_uniform=uni, med_E=float(np.median(E[adm])), max_E=float(E[adm].max()),
                       med_global_effective=float(np.median(bnd["global_effective"][adm])), med_local_effective=float(np.median(bnd["local_effective"][adm])))
            for k, b in bnd.items():
                row["viol_" + k] = int(viol(E, b, S.diam)[adm].sum())
                row["nonvacuous_" + k] = int(((b < S.diam) & adm).sum())
            row["viol_uniform"] = int(viol(E, uni, S.diam)[adm].sum())
            row["nonvacuous_uniform"] = int(adm.sum()) if uni < S.diam else 0
            ordering = viol(bnd["local_exact"], bnd["global_exact"], S.diam) | viol(bnd["local_effective"], bnd["global_effective"], S.diam)
            row["viol_ordering"] = int(ordering[adm].sum())
        rows.append(row)
    return rows


def horizon(S, d, eps1, lam):
    """Practical prediction horizon n_max, the naive log horizon, and the observed saturation lead of the median error."""
    f = lambda eps, theta: math.log(1 + (math.exp(lam) - 1) * theta * S.diam / eps) / lam
    eps1_med = float(np.median(d["delta"][0][d["admissible"][0]]))
    med = np.median(d["E"], axis=1)
    hit = [n + 1 for n in range(len(med)) if med[n] >= THETA * S.diam]
    n_emp = hit[0] if hit else None
    n01, n01_med = f(eps1, THETA), f(eps1_med, THETA)
    return dict(eps1=eps1, eps1_med=eps1_med, nmax=f(eps1, 1.0), nmax_naive=math.log(S.diam / eps1) / lam,
                n01=n01, n01_med=n01_med, n_emp=n_emp,
                ratio_n01=(n_emp / n01 if n_emp else None), ratio_n01_med=(n_emp / n01_med if n_emp else None),
                n_adm_last=int(d["admissible"][-1].sum()), lam=lam)


def last_below(rows, key, diam):
    n = 0
    for r in rows:
        if r.get(key) is not None and r[key] < diam: n = r["n"]
        else: break
    return n


def run_seed(S, data, seed, x_long_n):
    esn = make_esn(S, data, seed)
    Xh, Xt = forecast(S, esn, data)
    d = diag(S, Xh, Xt)
    rows = lead_rows(S, d)
    keys = ("global_exact", "global_effective", "local_exact", "local_effective", "uniform")
    viols = {k: sum(r.get("viol_" + k, 0) for r in rows) for k in keys}
    viols["ordering"] = sum(r.get("viol_ordering", 0) for r in rows)
    viols["any_bound"] = sum(viols[k] for k in keys)
    nonvac = {k: sum(r.get("nonvacuous_" + k, 0) for r in rows) for k in keys}
    n_adm = sum(r["n_adm"] for r in rows)
    dc = diag(S, Xh, Xt, shrink=SHRINK[key_of(S)])                                   # negative control
    adm = dc["admissible"]
    control = dict(shrink=SHRINK[key_of(S)], n_cases=int(adm.sum()),
                   fail_global=int((viol(dc["E"], dc["global_effective"], S.diam) & adm).sum()),
                   fail_local=int((viol(dc["E"], dc["local_effective"], S.diam) & adm).sum()))
    esp = esp_check(S, esn, seed, x_long_n)
    scale = S.to_phys(np.ones((1, S.dim)))[0] - S.to_phys(np.zeros((1, S.dim)))[0]          # per-component factor from the ESN's coordinates to physical coordinates
    train_rmse_phys = float(np.sqrt(np.mean(np.sum((esn.train_resid * scale) ** 2, axis=1))))   # training RMSE in physical coordinates
    w_out_norm_phys = float(np.linalg.norm(np.diag(scale) @ esn.W_out, 2))                  # norm of the linear part of the physical-coordinate readout
    window=dict(global_median=last_below(rows, "med_global_effective", S.diam), global_uniform=last_below(rows, "bound_uniform", S.diam),
            local_median=last_below(rows, "med_local_effective", S.diam),
            nonvac_frac_global=nonvac["global_effective"] / n_adm, nonvac_frac_local=nonvac["local_effective"] / n_adm)
    res = dict(seed=seed, train_rmse=float(esn.train_rmse), w_out_norm=float(np.linalg.norm(esn.W_out, 2)),
               train_rmse_phys=train_rmse_phys, w_out_norm_phys=w_out_norm_phys,       # same two quantities in physical coordinates
               n_adm=n_adm, violations=viols, nonvacuous=nonvac, control=control, esp=esp, window=window,
               horizon=horizon(S, d, eps1_of(d), S.lam), rows=rows)
    return res, dict(d=d, Xh=Xh, Xt=Xt)


# ------------------------------------------------------------------ figures
def savefig(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def lead_hit(S, d):
    """Per origin: first lead with E_n >= THETA * diam K (n_lead + 1 if never), shape (n_pairs,)."""
    hit = d["E"] >= THETA * S.diam
    return np.where(hit.any(axis=0), hit.argmax(axis=0) + 1, d["E"].shape[0] + 1)


def rep_origin(S, d):
    """Origin with the median observed horizon among those admissible at the last lead."""
    adm_last = np.where(d["admissible"][-1])[0]
    pool = adm_last if len(adm_last) else np.arange(d["E"].shape[1])
    return int(pool[np.argsort(lead_hit(S, d)[pool], kind="stable")[len(pool) // 2]])


def fig_bounds_all(items, path):
    """3 rows (one per system) x 2 columns: left, one representative origin; right, all admissible origins. Shared legend below."""
    fig = plt.figure(figsize=(fs.W2, 6.8), layout="constrained")
    gs = fig.add_gridspec(len(items), 2)
    leaders = {}; marks = []; lead_left = []
    for row, (S, d, rows, hz, seed) in enumerate(items):
        m = n_show(hz, d["E"].shape[0]); ns = np.arange(1, m + 1)
        E, adm = d["E"][:m], d["admissible"][:m]
        i = rep_origin(S, d); lam = hz["lam"]
        Epos = E[adm]
        ylim = (0.1 * Epos[Epos > 0].min(), 1e2 * S.diam)                      # the bounds grow far beyond diam K: clip the axis
        a = fig.add_subplot(gs[row, 0]); b = fig.add_subplot(gs[row, 1])
        a.semilogy(ns, np.maximum(E[:, i], 1e-17), "o-", c=BLACK, ms=2, lw=0.8, label=r"error $E_n$")
        a.semilogy(ns, d["global_effective"][:m, i], "--", c=VERM, label="global bound")
        a.semilogy(ns, d["local_effective"][:m, i], "-.", c=BLUE, label="local bound")
        a.semilogy(ns, hz["eps1"] * np.expm1(ns * lam) / np.expm1(lam), ":", c=GREEN, lw=1.5, label="Lyapunov-rate estimate")
        a.axhline(S.diam, color=GRAY, lw=0.8, label=r"diam$(K)$")
        a.axvline(hz["nmax"], color=GRAY, lw=0.9, ls=(0, (1, 3)))
        marks.append((a, hz["nmax"])); marks.append((b, hz["nmax"]))
        a.set(xlabel="lead $n$", ylabel="error / bound", ylim=ylim, xlim=(1, m))
        fs.panel_label(a, f"({'abc'[row]}) {fs.short_name(S)}, seed {seed}: one origin")
        Em = np.where(adm, E, np.nan); Lm = np.where(adm, d["local_effective"][:m], np.nan)
        stat = lambda fn, arr: np.array([fn(arr[k][~np.isnan(arr[k])]) if (~np.isnan(arr[k])).any() else np.nan for k in range(m)])
        med, p95, mx = (np.maximum(stat(fn, Em), 1e-17) for fn in (np.median, lambda v: np.percentile(v, 95), np.max))
        b.set_yscale("log")
        b.fill_between(ns, med, p95, color="0.65", alpha=0.6, lw=0, label=r"$E_n$: median to 95th percentile")
        b.fill_between(ns, p95, mx, color="0.88", lw=0, label=r"$E_n$: 95th percentile to max")
        b.plot(ns, med, "-", c=BLACK, lw=1.2, label=r"median $E_n$")
        b.semilogy(ns, [r.get("bound_uniform", np.nan) for r in rows[:m]], "-", c=VERM, label="uniform bound")
        b.semilogy(ns, stat(np.median, Lm), "-.", c=BLUE, label="median local bound")
        b.axhline(S.diam, color=GRAY, lw=0.8)
        b.axvline(hz["nmax"], color=GRAY, lw=0.9, ls=(0, (1, 3)))
        b.set(xlabel="lead $n$", ylim=ylim, xlim=(1, m)); b.tick_params(labelleft=False)
        fs.panel_label(b, "all admissible origins")
        for ax_ in (a, b):
            for h, l in zip(*ax_.get_legend_handles_labels()):
                leaders.setdefault(l, h)
        if row == 0:
            lead_left = list(a.get_legend_handles_labels()[1])
    assert len(leaders) == 10, len(leaders)
    left = [l for l in leaders if l in lead_left]; right = [l for l in leaders if l not in lead_left]
    assert len(left) == len(right) == 5
    order = [l for pair in zip(left, right) for l in pair]
    fig.legend([leaders[l] for l in order], order, loc="outside lower center", ncol=5, columnspacing=0.9, handlelength=1.7, handletextpad=0.5)
    fig.canvas.draw()
    for a_, nm_ in marks:                                                  
        fs.free_label(a_, nm_, rf"$n_{{\max}} = {nm_:.1f}$", orient="v", color=GRAY)
    fs.save(fig, path); plt.close(fig)


def nmax_of(S, eps):
    """Practical prediction horizon: lead at which eps (e^(n lam) - 1)/(e^lam - 1) reaches diam(K)."""
    return math.log(1 + (math.exp(S.lam) - 1) * S.diam / eps) / S.lam


def typical_origin(S, d):
    """Origin whose ratio of observed horizon to its own n_max is the median."""
    nm = np.array([nmax_of(S, e) for e in d["delta"][0]])
    ratio = lead_hit(S, d) / nm
    ok = np.where(lead_hit(S, d) <= d["E"].shape[0])[0]
    return int(ok[np.argsort(ratio[ok], kind="stable")[len(ok) // 2]])


def fig_forecast(items, path):
    """Autonomous forecast from one typical origin per system: state components (true vs ESN) and the error E_n
    against the Lyapunov-rate estimate built from this origin's own one-step error (it reaches diam(K) at n_max)."""
    fig = plt.figure(figsize=(fs.W2, 6.9), layout="constrained")
    outer = fig.add_gridspec(1, len(items), wspace=0.08)
    names = ["x", "y", "z"]; nm_marks = []
    for col, (S, d, Xh, Xt, hz, seed) in enumerate(items):
        i = typical_origin(S, d); eps = float(d["delta"][0][i]); nm = nmax_of(S, eps); n_lead = Xh.shape[0] - 1
        m = n_lead if key_of(S) == "logistic" else int(min(n_lead, math.ceil(1.4 * nm))); n = np.arange(0, m + 1)
        inner = outer[col].subgridspec(S.dim + 1, 1, hspace=0.12, height_ratios=[1] * S.dim + [1.4])
        for j in range(S.dim):
            ax = fig.add_subplot(inner[j])
            ax.plot(n, Xt[:m + 1, i, j], "o-", c=BLACK, ms=1.6, lw=0.7, label="true trajectory")
            ax.plot(n, Xh[:m + 1, i, j], "x--", c=VERM, ms=2.4, lw=0.7, mew=0.6, label="ESN forecast")
            ax.axvline(nm, color=GRAY, lw=0.9, ls=(0, (1, 3)))
            ax.set(xlim=(0, m), ylabel=rf"${names[j]}_{{t+n}}$" if S.dim > 1 else r"$x_{t+n}$")
            if j == 0:
                fs.panel_label(ax, f"({'abc'[col]}) {fs.short_name(S)}, seed {seed}")
            ax.tick_params(labelbottom=False)
        ax = fig.add_subplot(inner[S.dim]); ns = np.arange(1, m + 1)
        ax.semilogy(ns, np.maximum(d["E"][:m, i], 1e-17), "-", c=BLACK, lw=1.0, label=r"error $E_n$")
        ax.semilogy(ns, eps * np.expm1(ns * S.lam) / np.expm1(S.lam), ":", c=GREEN, lw=1.5, label="Lyapunov-rate estimate")
        ax.axhline(S.diam, color=GRAY, lw=0.9, label=r"diam$(K)$")
        ax.axvline(nm, color=GRAY, lw=0.9, ls=(0, (1, 3)))
        nm_marks.append((ax, nm))
        ax.set(xlim=(0, m), ylim=(max(d["E"][:m, i].min() / 10, 1e-14), 10 * S.diam), xlabel="lead $n$", ylabel=r"$E_n$")
        if col == 0:
            h1, l1 = fig.axes[0].get_legend_handles_labels(); h2, l2 = ax.get_legend_handles_labels()
            handles, labels = h1 + h2, l1 + l2
    assert len(handles) == 5, len(handles)        
    fig.legend(handles, labels, loc="outside lower center", ncol=5)
    fig.canvas.draw()
    for ax_, nm_ in nm_marks:                                              # n_max of the origin shown, labelled on its dotted line
        fs.free_label(ax_, nm_, rf"$n_{{\max}} = {nm_:.1f}$", orient="v", color=GRAY)
    fs.save(fig, path); plt.close(fig)


# ------------------------------------------------------------------ run
file_name = os.path.basename(__file__)
banner = f"=== RUNNING: {file_name} ==="
border = "=" * len(banner)
print(f"\n{border}\n{banner}\n{border}\n")
os.makedirs(f"{OUT_DIR}/fig", exist_ok=True)
config = dict(OUT_DIR=OUT_DIR, THETA=THETA, SHRINK=SHRINK, N_CLE=N_CLE, T_TRANS_CLE=T_TRANS_CLE,
              ESP_STEPS=ESP_STEPS, N_EXTRA=N_EXTRA, REL_TOL=REL_TOL, ABS_TOL=ABS_TOL, SETUP=SETUP, HP=HP)
out, fc_items, bd_items = {}, [], []
g = dict(n_cases=0, n_violations=0, n_ordering_violations=0, n_nonvacuous=0, control_fail=0, control_cases=0, esp_fail=0)
for S in SYSTEMS:
    data, key = make_data(S), key_of(S)
    info = seed_info(S, OUT_DIR); seed = info["best"]; tb = info["table"]
    x_long_n = S.to_norm(S.trajectory(N_CLE))
    R, K = run_seed(S, data, seed, x_long_n)
    bd_items.append((S, K["d"], R["rows"], R["horizon"], seed))
    fc_items.append((S, K["d"], K["Xh"], K["Xt"], R["horizon"], seed))
    t = dict(n_adm=R["n_adm"], viol_any_bound=R["violations"]["any_bound"], viol_ordering=R["violations"]["ordering"], nonvacuous=sum(R["nonvacuous"].values()),
             control_fail_global=R["control"]["fail_global"], control_fail_local=R["control"]["fail_local"],
             control_cases=R["control"]["n_cases"], esp_fail=int(not R["esp"]["ok"]))
    out[S.name] = dict(key=key, dim=S.dim, diam=S.diam, L=S.L, lam=S.lam, lo=S.lo, hi=S.hi,
                       setup=dict(T0=data["T0"], T1=data["T1"], n_lead=data["n_lead"], n_pairs=data["n_pairs"]),
                       seed=seed, seed_sweep=tb, result=R, totals=t)
    h = R["horizon"]
    print(f"[{S.name}] diam K={S.diam:.4g}  L={S.L:.4g}  lambda={S.lam:.4f}  n_lead={data['n_lead']}  seed {seed} (best of {tb['n_seeds']})")
    print(f"  eps_1={h['eps1']:.3e}  n_max={h['nmax']:.1f} (naive {h['nmax_naive']:.1f})  "
          f"observed lead at median E >= {THETA:g} diam: {h['n_emp']}  admissible origins at last lead: {h['n_adm_last']}/{data['n_pairs']}")
    w = R["window"]
    print(f"  informative window (last lead below diam K): global median {w['global_median']}, global uniform {w['global_uniform']}, "
          f"local median {w['local_median']}; non-vacuous fraction global {w['nonvac_frac_global']:.3f}, local {w['nonvac_frac_local']:.3f}")
    print(f"  median one-step error {h['eps1_med']:.3e}; n_naive={h['nmax_naive']:.1f}; n_0.1={h['n01']:.1f}, n_0.1_med={h['n01_med']:.1f}; "
          f"n_emp/n_0.1={h['ratio_n01']:.2f}, n_emp/n_0.1_med={h['ratio_n01_med']:.2f}")
    e = R["esp"]
    print(f"  training RMSE: ESN coordinates {R['train_rmse']:.3e}, physical coordinates {R['train_rmse_phys']:.3e}; "
          f"||W_out||_2: ESN coordinates {R['w_out_norm']:.1f}, physical coordinates {R['w_out_norm_phys']:.1f}")
    print(f"  ESP holds: {'yes' if t['esp_fail'] == 0 and tb['esp_fail'] == 0 else 'NO'} (chosen seed: lambda_cond {e['lambda_cond']:.3f} <= ln(rho) {e['log_rho']:.3f}; "
          f"{tb['n_seeds'] - tb['esp_fail']}/{tb['n_seeds']} seeds)")
    print(f"  Exp1 bounds, chosen seed: {t['viol_any_bound']} violations / {t['n_adm']} admissible cases (ordering violations {t['viol_ordering']}); "
          f"non-vacuous checks (bound < diam K): {t['nonvacuous']}")
    print(f"  Exp1 bounds, {tb['n_seeds']}-seed sweep: {tb['violations']} violations (+{tb['ordering_violations']} ordering) / {tb['n_adm']} admissible cases; "
          f"eps_1 {tb['eps1']['min']:.2g}/{tb['eps1']['med']:.2g}/{tb['eps1']['max']:.2g}, "
          f"empirical horizon {tb['n_emp']['min']:g}/{tb['n_emp']['med']:g}/{tb['n_emp']['max']:g} (min/med/max)")
    print(f"  negative control (L, ell x{SHRINK[key]:g}): global bound fails {t['control_fail_global']}/{t['control_cases']}, "
          f"local bound fails {t['control_fail_local']}/{t['control_cases']}")
    g["n_cases"] += t["n_adm"]; g["n_violations"] += t["viol_any_bound"]; g["n_ordering_violations"] += t["viol_ordering"]
    g["n_nonvacuous"] += t["nonvacuous"]; g["control_fail"] += t["control_fail_global"] + t["control_fail_local"]
    g["control_cases"] += 2 * t["control_cases"]; g["esp_fail"] += t["esp_fail"]
fig_bounds_all(bd_items, f"{OUT_DIR}/fig/bounds.png")
fig_forecast(fc_items, f"{OUT_DIR}/fig/forecast.png")
with open(f"{OUT_DIR}/exp1.json", "w") as fh:
    json.dump(clean(dict(config=config, systems=out, grand_totals=g)), fh, default=jconv)
print(f"TOTAL exp1 (chosen seeds): {g['n_violations']} bound violations + {g['n_ordering_violations']} ordering violations in {g['n_cases']} admissible cases "
      f"({g['n_nonvacuous']} non-vacuous checks); ESP failures {g['esp_fail']}; "
      f"negative control fails {g['control_fail']}/{g['control_cases']}")
print()
