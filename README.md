# Error Bounds and Periodic-Point Approximation in Autonomous Echo State Networks

Numerical validation code for the paper "*Error Bounds and Periodic-Point Approximation in Autonomous Echo State Networks*" ([arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)).

An echo state network (ESN) is trained only on one-step predictions of a discrete-time system, $x_{t+1}=f(x_t)$, and then run autonomously, with its own output fed back as input. The code tests three chaotic systems:

- the logistic map, $x_{t+1}=3.91\,x_t(1-x_t)$;
- the Hénon map, $x_{t+1}=1-1.4\,x_t^2+y_t,\quad y_{t+1}=0.3\,x_t$;
- the Lorenz-63 system, $\dot{x}=10(y-x),\ \dot{y}=x(28-z)-y,\ \dot{z}=xy-\tfrac{8}{3}z$, discretized by classical fourth-order Runge–Kutta with 20 substeps and step size $h=0.09741577160869708=T/16$, where $T=1.5586523$ is the period of the shortest periodic orbit of the numerical flow.

The code verifies that the $n$-step autonomous predictions and the periodic orbits of the autonomous reservoir satisfy the bounds proved in the paper.

Key paper results include:

- **error accumulation lemma**: global bound $E_n \le \sum_{k=0}^{n-1} L^{\,n-1-k}\delta_k$ and $E_n \le B_L(n)\,\varepsilon$
- **error propagation theorem**: uniform bound $B_L(n)\,\varepsilon_n(\mathcal{P})$ over all admissible forecast origins
- **local Jacobian error bound**: local bound $E_n \le \sum_{k=0}^{n-1} \delta_k \prod_{j=k+1}^{n-1} \ell_j$ along the orbit
- **periodic points theorem**: residual bounds at true periodic points of $f$ (true periodic points part) and at the outputs of reservoir cycles (reservoir cycles and exact cycles parts)
- **periodic-orbit detection corollary**: residual at an approximate fixed point $r$ of $G^n$, with $\eta=\lVert G^n(r)-r\rVert$
- **practical prediction horizon**: $n_{\max}$, the lead at which the Lyapunov-rate estimate reaches $\operatorname{diam}(K)$

## Repository structure

```
.
├── src/                          # all code
│   ├── esn.py                    # ESN model: reservoir update, least-squares readout, autonomous map G and its Jacobian, echo state property diagnostics
│   ├── system.py                 # the three systems (f, Df, K, L, Lyapunov exponent), periodic-point solvers, settings (SETUP, HP)
│   ├── figstyle.py               # figure style, preview watermark and the --high-quality option
│   ├── seedscan.py               # one-off 50-seed sweep per system; writes out/seeds.json (optional, see Running)
│   ├── exp1.py                   # echo state property check and Experiment 1 (error propagation)
│   ├── exp2.py                   # Experiment 2 (true periodic points and fixed points)
│   └── exp3.py                   # Experiment 3 (periodic orbits of the autonomous reservoir)
├── env.yml                       # conda environment
├── CITATION.cff                  # citation metadata
├── LICENSE                       # GNU GPL v3
└── out/                          # all outputs (committed, so results can be inspected without running anything)
    ├── seeds.json                # seed-sweep statistics and best seed per system
    ├── exp1.json                 # Experiment 1 results (per system, seed, origin and lead)
    ├── exp2.json                 # Experiment 2 results (per true periodic point and fixed point)
    ├── exp3.json                 # Experiment 3 results (per reservoir cycle)
    ├── console_out.txt           # console log of a complete run
    └── fig/                      # preview figures (watermarked PNG) written by exp1-3
        ├── bounds.png                           # error E_n against the bounds, all three systems
        ├── forecast.png                         # autonomous forecasts from typical origins
        ├── periodic_true.png                    # residual vs tightest bound at true periodic points
        ├── fp_residual.png                      # residual growth from true fixed points
        └── cycles_{logistic,henon,lorenz}.png   # true vs reservoir periodic points
```

## Setup

Requires Python 3.10 or newer (the pinned environment uses 3.11) and Git. The commands below work on Linux, macOS and Windows unless a platform is named. Where `python` is not found on Linux or macOS, use `python3`; inside an activated environment `python` works everywhere.

**1. Clone the repository**

```bash
git clone https://github.com/uj-cimru/autonomous_esn_bounds.git
cd autonomous_esn_bounds
```

**2. Create an environment** (conda or pip)

*conda* (on Windows, use the Anaconda Prompt or Miniconda Prompt):

```bash
conda env create -f env.yml
conda activate res_comp_env
```

*pip virtual environment:*

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
python -m venv .venv
.venv\Scripts\activate.bat

# all platforms, once the environment is active
python -m pip install numpy==2.2.6 scipy==1.13.1 matplotlib==3.9.1 sympy==1.14.0
```

### Dependencies

| Package      | Pinned version | Used for                                                                                          | Used in                      |
|--------------|----------------|---------------------------------------------------------------------------------------------------|------------------------------|
| Python       | 3.11           | interpreter (3.10 or newer)                                                                       | all                          |
| `numpy`      | 2.2.6          | arrays, linear algebra, least-squares readout, random reservoir weights (`default_rng`)           | all                          |
| `scipy`      | 1.13.1         | `optimize.root` (Powell hybrid / multistart root finding), `optimize.least_squares`, `optimize.linear_sum_assignment` (Hungarian matching) | `system.py`, `exp3.py` |
| `matplotlib` | 3.9.1          | all figures (Agg backend; the bundled STIX fonts are used, no LaTeX installation needed)          | `figstyle.py`, `exp1-3.py`   |
| `sympy`      | 1.14.0         | exact counts of real periodic points of the logistic and Hénon maps (completeness check)          | `exp2.py`                    |
| `libblas`    | `*=*openblas`  | OpenBLAS build of BLAS (conda only; selected in `env.yml`)                                        | via numpy / scipy            |

Results that depend on long autonomous runs can differ slightly with other library versions or BLAS builds; the versions above are those used for the paper.

## Running

`src/seedscan.py` writes `out/seeds.json`, from which the three experiment scripts read the best seed per system. The file is included in the repository, so this step can be skipped; run it to repeat the seed selection. The experiment scripts are independent of each other, and all scripts can be started from any directory.

```bash
python src/seedscan.py
python src/exp1.py
python src/exp2.py
python src/exp3.py
```

Each experiment script prints a summary, writes its results to `out/<script>.json` and its figures to `out/fig/`. Settings are constants at the top of each script, and the systems, hyperparameters and experiment sizes are in `src/system.py` (`SETUP`, `HP`). All random choices use fixed seeds.

### Figure quality

By default the experiment scripts write watermarked preview figures (PNG, 150 dpi) to `out/fig/`. Add `--high-quality` to write vector PDF and 600 dpi PNG figures without watermark to `out/fig_high_quality/` instead. The numerical results are the same in both cases.

```bash
python src/exp1.py                  # preview figures
python src/exp1.py --high-quality   # high-quality figures (all platforms)
```

Alternatively, set the environment variable `HIGH_QUALITY=1` for the current session:

```bash
# Linux / macOS
export HIGH_QUALITY=1

# Windows (PowerShell)
$env:HIGH_QUALITY = "1"

# Windows (Command Prompt)
set HIGH_QUALITY=1
```

The resolutions and the watermark are set by constants at the top of `src/figstyle.py`.

## What each script checks

**`src/seedscan.py`**: 50-seed sweep per system. Trains an ESN per seed, forecasts from the test origins and checks the Experiment 1 bounds for every seed; the bounds hold for any pseudo-orbit, so every seed must pass. Picks the best seed per system: the largest empirical horizon (the lead at which the median error reaches $0.1\operatorname{diam}(K)$), ties broken by smaller one-step error. This selection uses the same test origins that the figures show.

**`src/exp1.py`**: ESP and error propagation.
- Echo state property (ESP): synchronization error of two reservoir copies driven by the same input, and the conditional Lyapunov exponent against $\ln(\rho)$.
- For every forecast origin and lead: $E_n$ against the exact and effective global bounds, the exact and effective local bounds, the uniform bound over admissible origins, and the ordering local $\le$ global.
- $n_{\max}$ compared with the naive horizon $\lambda^{-1}\ln(\operatorname{diam}(K)/\varepsilon_1)$ and the observed saturation lead.
- Negative control: the checks are re-run with deliberately shrunk $L$ and $\ell_k$, and must then fail.

Figures: `bounds.png`, `forecast.png`.

**`src/exp2.py`**: true periodic points and fixed points.
- True periodic points of $f^n$ are located by multistart root finding (Powell hybrid method), with exact counts from sympy for the two maps.
- At each point the reservoir is driven along the true periodic cycle, then run autonomously for $n$ steps; the residual $\lVert\hat f_n(x^{\ast})-x^{\ast}\rVert$ is checked against all bounds, with the root-finding residual added as slack.
- Residual growth from each true fixed point of $f$ is tracked over all leads against the same bounds.
- For Lorenz, order 16 is the closed shortest periodic orbit and is sampled cycle-wise.

Figures: `periodic_true.png`, `fp_residual.png`.

**`src/exp3.py`**: periodic orbits of the autonomous reservoir.
- Fixed points of $G^n$ are found by multistart root finding (Powell hybrid method) in reservoir space.
- Their outputs $W_{\text{out}}G^k(r)$ are checked against the residual bounds (reservoir cycles, exact cycles, detection corollary) and matched to the true periodic points: one-to-one for the two maps, whole-cycle comparison against the closed orbit for Lorenz.
- The matching is empirical; the converse (a reservoir cycle near every true one) is not a theorem.

Figures: `cycles_{logistic,henon,lorenz}.png`.

## How to cite

If you use the code, please also cite the paper.

### Paper

```bibtex
@misc{joomaabbajee2026error,
  title         = {Error Bounds and Periodic-Point Approximation in Autonomous Echo State Networks},
  author        = {Jooma Abbajee, Taheer and Doig Anderson, Keegan and Bhamjee, Muaaz and Visaya, Maria Vivien},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {math.DS}
}
```

Plain text: T. Jooma Abbajee, K. D. Anderson, M. Bhamjee and M. V. Visaya, "Error Bounds and Periodic-Point Approximation in Autonomous Echo State Networks", arXiv:XXXX.XXXXX (2026).

### Code

```bibtex
@misc{joomaabbajee2026code,
  title        = {Code for: Error Bounds and Periodic-Point Approximation in Autonomous Echo State Networks},
  author       = {Jooma Abbajee, Taheer and Doig Anderson, Keegan and Bhamjee, Muaaz and Visaya, Maria Vivien},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/uj-cimru/autonomous_esn_bounds}
}
```

Plain text: T. Jooma Abbajee, K. D. Anderson, M. Bhamjee and M. V. Visaya, "Code for: Error Bounds and Periodic-Point Approximation in Autonomous Echo State Networks", GitHub repository (2026), https://github.com/uj-cimru/autonomous_esn_bounds.

## Authors

- **Taheer Jooma Abbajee** (corresponding author): Department of Mathematics and Applied Mathematics, University of Johannesburg, South Africa
- **Keegan Doig Anderson**: Department of Mathematics and Applied Mathematics, University of Johannesburg; National Institute for Theoretical and Computational Sciences, Stellenbosch University, South Africa
- **Muaaz Bhamjee**: Clean Energy Research Group, Department of Mechanical and Aeronautical Engineering, University of Pretoria, South Africa
- **Maria Vivien Visaya**: Department of Mathematics and Applied Mathematics, University of Johannesburg; National Institute for Theoretical and Computational Sciences, Stellenbosch University, South Africa

## AI disclosure

Claude (Anthropic) was used for limited technical assistance, including figure styling suggestions and debugging code errors. The authors reviewed the resulting material and take full responsibility for its content.

## Contact

Questions, bug reports and suggestions: please open an issue on this repository.

## Warranty

This software is provided "as is", without warranty of any kind, either express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose and non-infringement. The authors are not liable for any claim, damages or other liability arising from its use, as set out in sections 15 and 16 of the GNU General Public License v3.0 (see [`LICENSE`](LICENSE)).

## Acknowledgements

The authors gratefully acknowledge the financial support received through the University Research Committee scholarship at the University of Johannesburg, South Africa. The opinions and conclusions expressed in the paper and in this repository are exclusively those of the authors and do not represent the views of the University of Johannesburg or the University of Pretoria.

## License

This project is licensed under the GNU General Public License v3.0. See the [`LICENSE`](LICENSE) file for the full text.
