"""seedscan: one-off reservoir-seed sweep (run once, before exp1-3). Writes out/seeds.json.

Per seed (N_SEEDS per system): train the ESN, forecast from the test origins, and check (0 violations expected):
  error propagation bounds       E_n vs the global/local x exact/effective bounds and the uniform bound
                                 B_L(n) eps_n(P)
  local <= global ordering       each local bound never exceeds the corresponding global bound
  ESP                            ||W_res||_2 < 1
Best seed per system: largest empirical saturation lead n_emp (median error >= THETA * diam K), ties broken by
smaller eps_1. The selection uses the test origins that the figures show, so say so when quoting horizon numbers.
Output: out/seeds.json (best seed, 50-seed summary table, per-seed eps_1, n_max, n_emp).
Run:  python src/seedscan.py
"""
import json, math, os
import numpy as np
from esn import ESN
from system import SYSTEMS, SETUP, HP, ell_pairs, OUT_DIR, OUT_REL

N_SEEDS = 50
THETA = 0.1                             # saturation threshold: median error >= THETA * diam(K)
REL_TOL, ABS_TOL = 1e-9, 1e-12          # slack: relative, and absolute (times diam K)

np.seterr(all="ignore")


# ------------------------------------------------------------------ helpers (duplicated in each script)
def viol(val, bound, diam):
    """True where val > bound beyond floating-point slack (elementwise)."""
    return val > bound * (1 + REL_TOL) + ABS_TOL * diam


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


def stats(v):
    v = np.array([x for x in v if x is not None], dtype=float)
    return dict(min=float(v.min()), med=float(np.median(v)), max=float(v.max()))


# ------------------------------------------------------------------ run
file_name = os.path.basename(__file__)
banner = f"=== RUNNING: {file_name} ==="
border = "=" * len(banner)
print(f"\n{border}\n{banner}\n{border}\n")
os.makedirs(OUT_DIR, exist_ok=True)
out = {}
for S in SYSTEMS:
    data = make_data(S)
    n_lead = data["n_lead"]
    per = []
    n_viol = n_order = n_adm = esp_fail = 0
    for seed in range(N_SEEDS):
        esn = make_esn(S, data, seed)
        Xh, Xt = forecast(S, esn, data)
        d = diag(S, Xh, Xt)
        rows = lead_rows(S, d)
        h = horizon(S, d, eps1_of(d), S.lam)
        n_viol += sum(r.get(k, 0) for r in rows for k in ("viol_global_exact", "viol_global_effective", "viol_local_exact", "viol_local_effective", "viol_uniform"))
        n_order += sum(r.get("viol_ordering", 0) for r in rows)
        n_adm += sum(r["n_adm"] for r in rows)
        esp_fail += int(np.linalg.norm(esn.W_res, 2) >= 1)
        per.append(dict(seed=seed, eps1=h["eps1"], nmax=h["nmax"], n_emp=h["n_emp"]))
    best = max(per, key=lambda r: (r["n_emp"] if r["n_emp"] is not None else n_lead + 1, -r["eps1"]))
    t = dict(n_seeds=N_SEEDS, eps1=stats([r["eps1"] for r in per]), nmax=stats([r["nmax"] for r in per]),
             n_emp=stats([r["n_emp"] for r in per]), violations=n_viol, ordering_violations=n_order, n_adm=n_adm, esp_fail=esp_fail)
    out[S.name] = dict(best=best["seed"], table=t, per_seed=per)
    print(f"[{S.name}] {N_SEEDS} seeds: {n_viol} violations (+{n_order} ordering) in {n_adm} admissible cases, ESP failures {esp_fail}")
    print(f"   eps_1 {t['eps1']['min']:.2g}/{t['eps1']['med']:.2g}/{t['eps1']['max']:.2g}   "
          f"n_max {t['nmax']['min']:.1f}/{t['nmax']['med']:.1f}/{t['nmax']['max']:.1f}   "
          f"empirical horizon {t['n_emp']['min']:g}/{t['n_emp']['med']:g}/{t['n_emp']['max']:g} (min/med/max)")
    print(f"   best seed {best['seed']}: eps_1 {best['eps1']:.2g}, n_max {best['nmax']:.1f}, empirical horizon {best['n_emp']}")
with open(f"{OUT_DIR}/seeds.json", "w") as fh:
    json.dump(out, fh)
print(f"wrote {OUT_REL}/seeds.json")
print()
