# Predicting $f^n$ from Training on $f$: Error Bounds and Periodic Orbits of Autonomous Echo State Networks

Numerical validation code for the paper "Predicting $f^n$ from Training on $f$: Error Bounds and Periodic Orbits of Autonomous Echo State Networks".

An echo state network (ESN) is trained only on one-step predictions of a discrete-time system, $x_{t+1}=f(x_t)$, and then run autonomously, with its own output fed back as input. The code tests three chaotic systems:

- the logistic map, $x_{t+1}=3.91\,x_t(1-x_t)$;
- the Hénon map, $x_{t+1}=1-1.4\,x_t^2+y_t,\quad y_{t+1}=0.3\,x_t$;
- the Lorenz-63 system, $\dot{x}=10(y-x),\ \dot{y}=x(28-z)-y,\ \dot{z}=xy-\tfrac{8}{3}z$, discretised by classical fourth-order Runge–Kutta with 20 substeps and step size $h=0.09741577160869708=T/16$, where $T=1.5586523$ is the period of the shortest periodic orbit of the numerical flow.

The code verifies that the $n$-step autonomous predictions and the periodic orbits of the autonomous reservoir satisfy the bounds proved in the paper.

Paper results are referred to by name rather than by number, both here and in the code, since the paper may be reordered between revisions:

- **error accumulation lemma**: global bound $E_n \le \sum_{k=0}^{n-1} L^{\,n-1-k}\delta_k$ and $E_n \le B_L(n)\,\varepsilon$
- **error propagation theorem**: uniform bound $B_L(n)\,\varepsilon_n(\mathcal{P})$ over all admissible forecast origins
- **local Jacobian error bound**: local bound $E_n \le \sum_{k=0}^{n-1} \delta_k \prod_{j=k+1}^{n-1} \ell_j$ along the orbit
- **periodic points theorem**: residual bounds at true periodic points of $f$ (true periodic points part) and at the outputs of reservoir cycles (reservoir cycles and exact cycles parts)
- **periodic-orbit detection corollary**: residual at an approximate fixed point $r$ of $G^n$, with $\eta=\lVert G^n(r)-r\rVert$
- **practical prediction horizon**: $n_{\max}$, the lead at which the Lyapunov-rate estimate reaches $\operatorname{diam}(K)$

## Repository structure

```
.
├── esn.py                        # ESN: reservoir update, least-squares readout, autonomous map G and its Jacobian, ESP diagnostics
├── system.py                     # the three systems (f, Df, K, L, Lyapunov exponent), periodic-point solvers, settings (SETUP, HP)
├── seedscan.py                   # one-off 50-seed sweep per system; writes out/seeds.json (run first)
├── exp1.py                       # ESP check and Experiment 1 (error propagation)
├── exp2.py                       # Experiment 2 (true periodic points and fixed points)
├── exp3.py                       # Experiment 3 (periodic orbits of the autonomous reservoir)
├── env.yml                       # conda environment
└── out/                          # all outputs (committed, so results can be inspected without running anything)
    ├── seeds.json                # seed-sweep statistics and best seed per system
    ├── exp1.json                 # Experiment 1 results (per system, seed, origin and lead)
    ├── exp2.json                 # Experiment 2 results (per true periodic point and fixed point)
    ├── exp3.json                 # Experiment 3 results (per reservoir cycle)
    ├── console_out.txt           # console log of a complete run
    └── fig/                      # figures written by exp1-3
        ├── bounds_{logistic,henon,lorenz}.png   # error E_n against the bounds
        ├── forecast.png                         # autonomous forecasts from typical origins
        ├── periodic_true.png                    # residual vs tightest bound at true periodic points
        ├── fp_residual.png                      # residual growth from true fixed points
        └── cycles_{logistic,henon,lorenz}.png   # true vs reservoir periodic points
```

## Setup

Requires Python 3.9+ with `numpy`, `scipy`, `matplotlib` and `sympy`.

```bash
# with conda
conda env create -f env.yml
conda activate res_comp_env

# or with pip
pip install numpy scipy matplotlib sympy
```

## Running

Run `seedscan.py` first: it writes `out/seeds.json`, from which the other scripts read the best seed per system. The three experiment scripts are then independent.

```bash
python seedscan.py
python exp1.py
python exp2.py
python exp3.py
```

Each script prints a summary, writes its results to `out/<script>.json` and its figures to `out/fig/`. Settings are constants at the top of each script, and the systems, hyperparameters and experiment sizes are in `system.py` (`SETUP`, `HP`). Runs are deterministic given the seeds.

The JSON files are written compactly; to make them easier to read, pretty-print with `python3 -m json.tool out/exp1.json`.

## What each script checks

**`seedscan.py`**: 50-seed sweep per system. Trains an ESN per seed, forecasts from the test origins and checks the Experiment 1 bounds for every seed; the bounds hold for any pseudo-orbit, so every seed must pass. Picks the best seed per system: the largest empirical horizon (the lead at which the median error reaches $0.1\operatorname{diam}(K)$), ties broken by smaller one-step error. This selection uses the same test origins that the figures show.

**`exp1.py`**: ESP and error propagation.
- Echo state property: synchronisation error of two reservoir copies driven by the same input, and the conditional Lyapunov exponent against $\ln\rho$.
- For every forecast origin and lead: $E_n$ against the exact and effective global bounds, the exact and effective local bounds, the uniform bound over admissible origins, and the ordering local $\le$ global.
- $n_{\max}$ compared with the naive horizon $\lambda^{-1}\ln(\operatorname{diam}(K)/\varepsilon_1)$ and the observed saturation lead.
- Negative control: the checks are re-run with deliberately shrunk $L$ and $\ell_k$, and must then fail.

Figures: `bounds_*.png`, `forecast.png`.

**`exp2.py`**: true periodic points and fixed points.
- True periodic points of $f^n$ are located by multistart Newton, with exact counts from sympy for the two maps.
- At each point the reservoir is driven along the true periodic cycle, then run autonomously for $n$ steps; the residual $\lVert\hat f_n(x^*)-x^*\rVert$ is checked against all bounds, with the root-finding residual added as slack.
- Residual growth from each true fixed point of $f$ is tracked over all leads against the same bounds.
- For Lorenz, order 16 is the closed shortest periodic orbit and is sampled cycle-wise.

Figures: `periodic_true.png`, `fp_residual.png`.

**`exp3.py`**: periodic orbits of the autonomous reservoir.
- Fixed points of $G^n$ are found by multistart Newton in reservoir space.
- Their outputs $W_{\text{out}}G^k(r)$ are checked against the residual bounds (reservoir cycles, exact cycles, detection corollary) and matched to the true periodic points: one-to-one for the two maps, whole-cycle comparison against the closed orbit for Lorenz.
- The matching is empirical; the converse (a reservoir cycle near every true one) is not a theorem.

Figure: `cycles_*.png`.

## License

This project is licensed under the GNU General Public License v3.0. See the [`LICENSE`](LICENSE) file for the full text.
