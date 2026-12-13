# AI Surrogate Modeling & Constrained Industrial Optimization

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B%20(Tested%203.13.5)-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Models](https://img.shields.io/badge/Models-CatBoost%20%7C%20XGBoost%20%7C%20LightGBM-FF9900)](requirements.txt)
[![Reproducible](https://img.shields.io/badge/Reproducibility-CPU%20Only%20%7C%20SEED%3D42-2EA44F)](#quickstart--reproducibility)
[![Report](https://img.shields.io/badge/Technical%20Report-report.pdf-B31B1B?logo=adobeacrobatreader&logoColor=white)](report.pdf)
[![Data License](https://img.shields.io/badge/Datasets-UCI%20CC%20BY%204.0-blue)](data/README.md)

**Author:** Aditya Akbar

Two end-to-end applied machine learning engineering studies demonstrating **leakage-free grouped validation**, **physics-informed feature engineering**, **calibrated uncertainty quantification (UQ)**, **constrained black-box optimization**, and **explicit operational trust boundaries** for industrial R&D decision-making.

---

## At-a-Glance Overview

| Dimension | Study 1: Airfoil Self-Noise Surrogate (`q1/`) | Study 2: Low-Cement Concrete Optimization (`q2/`) |
| :--- | :--- | :--- |
| **Engineering Goal** | Build a pre-test acoustic surrogate to screen wind-tunnel blade designs and cut experimental runs | Recommend at most 3 lab concrete mixes minimizing cement content while reliably hitting $\ge 40\text{ MPa}$ at 28 days |
| **Dataset** | NASA NACA 0012 Airfoil Self-Noise (`1,503` rows, `106` operating configs) | Yeh Concrete Compressive Strength (`1,030` rows $\rightarrow$ `996` deduplicated, `306` mix clusters) |
| **Leakage Guardrail** | Nested 5-Fold `GroupKFold` by `config_id` (exposes `38.5%–73.0%` random-CV optimistic bias) | Mix-Clustered 5-Fold `GroupKFold` (`5 kg/m³` single-linkage clustering to block cross-age & rounded-twin leakage) |
| **Core Approach** | Controllable inputs + dimensionless aeroacoustic scaling ($\log_{10}(f\cdot c/U)$, $\log_{10}\text{Re}$); measured $\delta^*$ excluded | Multi-family ensemble (`0.50 CB + 0.25 XGB + 0.25 LGB`) + 15 cluster-bootstrapped CB + OOF aleatoric UQ + Vectorized Differential Evolution (`C1–C11`) |
| **Headline Performance** | **2.09 ± 0.33 dB** overall RMSE ($R^2 = 0.906$, OASPL $\rho = 0.887$); **1.59 dB** in safe zone ($\text{AoA} \le 10^\circ$) | **6.48 ± 0.35 MPa** overall 28d RMSE (**4.98 MPa** at cement $\le 250\text{ kg/m}^3$); **0.945 ROC-AUC**; **94.4%** empirical pass rate at $P \ge 85\%$ |
| **Practical Impact** | Testing the predicted quietest **20%** captures **100%** of the 10 quietest designs (**80% tunnel runs saved**) | **3 chemically distinct mixes** (`164.2`, `188.3`, `190.9 kg/m³` cement) cutting cement **11.2%–23.6%** below lowest reliable baseline (`214.9`) & **40.6%–48.9%** below median passing mix (`321.3`) |

---

## Repository Contents

```text
ai-surrogate-optimization/
├── README.md                                  # Project overview, methodology, results & reproduction guide
├── report.pdf                                 # Standalone 12-page technical report (Q1 & Q2, tables + figures)
├── requirements.txt                           # Pinned Python dependencies (Python 3.13.5; compatible with >=3.9)
├── data/
│   ├── README.md                              # UCI dataset attribution & CC BY 4.0 license details
│   ├── q1_airfoil_self_noise.csv              # NASA NACA 0012 Airfoil Self-Noise (1,503 rows × 6 cols)
│   └── q2_concrete_compressive_strength.csv   # Yeh Concrete Compressive Strength (1,030 rows × 9 cols)
├── q1/
│   ├── q1_airfoil_surrogate.ipynb             # Fully executed Q1 notebook (EDA, ablation, nested CV, stress tests)
│   └── figures/                               # Publication-ready PNG figures for Q1
│       ├── q1_fig1_eda_design_space.png       # Operating wedge coverage & deep-stall spectrum collapse
│       ├── q1_fig2_validation_and_stress.png  # Random vs GroupKFold leakage, feature ablation & OOD stress tests
│       ├── q1_fig3_error_analysis_regimes.png # Spatial error map (AoA <= 10° trust cutoff) & regime breakdown
│       ├── q1_fig4_worst_case_spectra.png     # Median vs worst-case predicted spectra (stall & tonal peaks)
│       └── q1_fig5_screening_and_physics.png  # Wind-tunnel screening recall curve & OOF permutation importance
└── q2/
    ├── q2_concrete_mix_optimization.ipynb     # Fully executed Q2 notebook (audit, ensemble UQ, DE, MC robustness)
    └── figures/                               # Publication-ready PNG figures for Q2
        ├── q2_fig1_eda_and_physics.png        # 28-day strength vs cement, w/b ratio, and SCM replacement physics
        ├── q2_fig2_model_validation_uq.png    # Mix-clustered OOF parity plot & probability calibration curve
        ├── q2_fig3_pareto_and_portfolio.png   # Cement vs calibrated pass-probability Pareto frontier & 3-mix portfolio
        ├── q2_fig4_mix_composition_and_neighbors.png # Binder chemistry diversity & 5-NN real-data grounding check
        └── q2_fig5_robustness_and_stability.png      # 250-trial Monte Carlo batching sensitivity & multi-seed DE stability
```

> **Want the full narrative without reading code?** Open [`report.pdf`](report.pdf) for the complete 12-page standalone engineering report.

---

## Study 1: Airfoil Self-Noise Surrogate Modeling

### What Problem Is Solved?
Wind-tunnel acoustic testing is expensive and slow. Given the **NASA NACA 0012 Airfoil Self-Noise** dataset (`1,503` spectral measurements across `106` wind-tunnel operating configurations), the goal is to build an operational surrogate model capable of **pre-screening unseen blade operating points** `(frequency, angle of attack, chord length, free-stream velocity)` and defining clear **trust vs. do-not-trust boundaries** before committing wind-tunnel time.

### Key Engineering Decisions
1. **Pre-test feature availability (Excluding measured $\delta^*$):** `suction_side_displacement_thickness_m` ($\delta^*$) maps deterministically 1-to-1 to each operating configuration (`0/106` vary) and is a wind-tunnel/CFD boundary-layer response unavailable before testing. The operational model excludes measured $\delta^*$ and instead engineers two dimensionless aeroacoustic scaling proxies: chord Strouhal proxy $\log_{10}(f \cdot c / U)$ and Reynolds proxy $\log_{10}(U \cdot c / \nu)$ ($\nu = 1.5 \times 10^{-5}\text{ m}^2/\text{s}$).
2. **Eliminating spectral data leakage:** Random row-level CV leaks adjacent frequency bands from the same wind-tunnel run into validation, understating unseen-configuration RMSE by **38.5%–73.0%** and misranking ExtraTrees ahead of CatBoost. All model selection uses **Nested 5-Fold `GroupKFold`** grouped strictly by `config_id` (5 outer / 3 inner folds).
3. **Physics proxies close the oracle gap:** Adding the 2 dimensionless features reduces CatBoost RMSE by `0.33 dB` (`2.49` $\rightarrow$ `2.16 dB`), landing within **`0.13 dB`** of an oracle model given ground-truth measured $\delta^*$ (`2.03 dB`)—eliminating the need to run a boundary-layer solver inside the safe envelope.

### Model Comparison (Nested 5-Fold `GroupKFold`, Controllable + Physics Features)

| Model | Spectral RMSE (dB) | MAE (dB) | $R^2$ | Config RMSE Med / P90 / Max (dB) | OASPL RMSE (dB) | OASPL Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 0: Dummy (Global Mean) | 6.91 ± 0.22 | 5.64 ± 0.22 | -0.012 ± 0.011 | 6.42 / 8.82 / 14.29 | 4.85 | -0.373 |
| Baseline 1: Freq-Band Mean | 6.19 ± 0.49 | 4.86 ± 0.31 | 0.189 ± 0.084 | 5.39 / 8.90 / 14.39 | 4.64 | -0.387 |
| Baseline 2: Ridge (Linear, tuned) | 5.13 ± 0.33 | 3.99 ± 0.21 | 0.440 ± 0.058 | 4.51 / 6.87 / 9.98 | 3.31 | 0.576 |
| Model 1: SVR (RBF, tuned) | 2.96 ± 0.42 | 2.12 ± 0.26 | 0.810 ± 0.054 | 2.03 / 4.54 / 8.88 | 2.44 | 0.778 |
| Model 2: ExtraTrees (tuned) | 2.47 ± 0.39 | 1.74 ± 0.24 | 0.868 ± 0.038 | 1.79 / 3.65 / 7.45 | 2.01 | 0.855 |
| Model 3: LightGBM (tuned) | 2.18 ± 0.34 | 1.55 ± 0.24 | 0.897 ± 0.028 | 1.40 / 3.57 / 5.81 | 1.77 | 0.861 |
| **Model 4: CatBoost (tuned)** | **2.09 ± 0.33** | **1.48 ± 0.21** | **0.906 ± 0.026** | **1.44 / 3.05 / 6.18** | **1.67** | **0.887** |

### Visual Highlights & Deployment Boundaries

![Q1 Wind-Tunnel Screening Value & Permutation Importance](q1/figures/q1_fig5_screening_and_physics.png)
*Left: Strictly out-of-fold screening simulation inside $\text{AoA} \le 10^\circ$ ($n=82$)—testing only the predicted quietest 20% captures 100% of the ten truly quietest designs (saving 80% of wind-tunnel runs). Right: OOF permutation importance confirms $\log_{10}(f\cdot c/U)$ (`+5.80 ± 0.48 dB`) and `angle_of_attack_deg` (`+5.57 ± 0.50 dB`) dominate acoustic predictions.*

![Q1 Error Analysis Across Operating Regimes](q1/figures/q1_fig3_error_analysis_regimes.png)
*Spatial error map and regime breakdown establishing the sharp $\text{AoA} = 10^\circ$ trust boundary separating the reliable interior (`1.59 dB` RMSE) from high-error stall/tonal regimes (`3.21–6.18 dB`).*

| Operating Regime | Empirical Evidence | Recommended Action |
| :--- | :--- | :--- |
| **Interior NACA 0012:** $0.05 \le c \le 0.30\text{ m}$, $31.7 \le U \le 71.3\text{ m/s}$, $\text{AoA} \le 10^\circ$ inside tested wedge, $630\text{ Hz}–20\text{ kHz}$ | RMSE **1.59 dB** (MAE 1.15 dB); LOVO 1.60–2.46 dB; OASPL $\rho = 0.887$ | **Trust for screening.** Filter out the loudest 60%–80% of candidates before tunnel testing; validate finalists experimentally. |
| **Low frequencies ($200–500\text{ Hz}$)** or **unseen interior chords** | Low-freq RMSE 3.03 dB; LOCO interior 3.00 dB | **Use with caution.** Apply a wider $\pm 3–4\text{ dB}$ safety margin. |
| **High AoA ($> 10^\circ$)**, max-AoA stall boundary, untested large-$c$/high-AoA wedge, or unseen $c \le 0.0254\text{ m}$ | High-AoA OOF 3.21–3.34 dB; High-AoA holdout 4.60 dB; worst stall case 6.18 dB | **Do not trust.** Require physical wind-tunnel testing (surrogate misses deep-stall broadband collapse & sharp narrowband tonal peaks). |
| **Non-NACA 0012 profiles**, roughness/trip changes, different span or mic geometry | Held strictly constant in NASA RP-1218 | **Out of scope.** Do not deploy without new training data. |

---

## Study 2: Low-Cement Concrete Mix Optimization

### What Problem Is Solved?
Portland cement production is a major $\text{CO}_2$ driver. Given the **Yeh Concrete Compressive Strength** dataset (`1,030` records across 7 ingredients and curing ages), the goal is to propose **at most 3 concrete mix candidates** for physical 28-day laboratory testing that **minimize cement content (`kg/m³`)** while reliably achieving **$\ge 40\text{ MPa}$ compressive strength**—without inventing synthetic values for unmodeled factors (workability, durability, material costs, SCM reactivity, or building codes).

### Key Engineering Decisions
1. **Rigorous data audit & leakage-free clustering:** Identified `25` exact duplicates, `9` conflicting replicate pairs (28-day spread up to `6.60 MPa`), and `122` rounded near-duplicate mixes (e.g., `141.9` vs. `142.0 kg/m³` cement). Averaging exact replicates (`996` unique rows) and clustering mixes within `5 kg/m³` Euclidean distance into `306` clusters (`299` at 28 days) prevents both cross-age and rounded-twin leakage under 5-Fold `GroupKFold`.
2. **Multi-family ensemble + calibrated uncertainty quantification:** Jointly training on all deduplicated curing ages with physical concrete ratios (`w/b`, `w/c`, `scm_fraction`, `sp/binder`, `fine/agg`, `ln(age)`) outperforms 28-day-only models across every family. Combining **`0.50 CatBoost + 0.25 XGBoost + 0.25 LightGBM`** with `15` cluster-bootstrapped CatBoost models and OOF Gaussian-NLL aleatoric noise ($\sigma_{\text{ale}} = 5.66\text{ MPa}$) prevents optimizer exploitation of single-model artifacts and achieves **4.98 MPa RMSE** in the low-cement zone ($\le 250\text{ kg/m}^3$), **0.945 ROC-AUC**, and **94.4% empirical pass rate** when predicted $P(Y_{28} \ge 40) \ge 85\%$.
3. **Physics & local-support constrained optimization (`C1–C11`):** Vectorized Differential Evolution (`scipy.optimize.differential_evolution`, `SEED = 42`, reproducible within `1.0 kg/m³` across 3 seeds) enforces ingredient bounds (`C1`), batch density (`C2`), **$1\text{ m}^3$ absolute volume conservation** (`C3`: $0.955–1.005\text{ m}^3$), binder/w-b/SCM/SP/aggregate ratios (`C4–C8`), interior 5-NN support (`C9`), **passing-neighbor support** (`C10`: $\ge 3/5$ nearest real 28d mixes $\ge 40\text{ MPa}$), and multi-model consensus (`C11`).
4. **Rejecting the extrapolation trap:** Running optimization *without* passing-neighbor support (`C10`) produces a tempting `132.6 kg/m³` slag-only candidate predicted at `48.4 MPa` (`P = 89.6%`)—yet **0 of its 5 nearest real neighbors passed** (`37.4–39.5 MPa`). Constraint `C10` catches and rejects it automatically.

### Recommended 3-Mix Laboratory Portfolio vs. Baselines

All ingredient weights are in `kg/m³` with curing age fixed at `28 days`.

| Mix / Benchmark | Cement | Slag | Fly Ash | Water | SP | Coarse Agg | Fine Agg | $w/b$ | Pred ± $\sigma$ (MPa) | LPB90 (MPa) | $P(\ge 40)$ | 5-NN (Pass) | MC Batching % $\ge 40$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mix 1: Low-Cem Ternary** | **164.2** | 78.9 | 133.6 | 147.1 | 11.6 | 1070.2 | 797.8 | 0.390 | 48.8 ± 6.3 | 40.8 | **92.1%** | 1.00 (3/5) | 94.4% |
| **Mix 2: High-Slag Ternary** | **188.3** | 180.7 | 121.9 | 159.4 | 10.4 | 868.9 | 795.4 | 0.325 | 49.5 ± 6.5 | 41.1 | **92.7%** | 0.96 (4/5) | **100.0%** |
| **Mix 3: Fly-Ash Only** | **190.9** | 0.0 | 184.7 | 148.8 | 10.9 | 1065.2 | 802.0 | 0.396 | 47.3 ± 6.2 | 39.4 | **88.1%** | 0.84 (4/5) | 70.8% |
| *Base: Lowest Reliable Existing* | 214.9 | 53.8 | 121.9 | 155.6 | 9.6 | 1014.3 | 780.6 | 0.398 | 47.6 ± 6.1 | 39.8 | 89.4% | 0.80 (3/5) | 96.0% |
| *Base: Min Existing (Risky)* | 141.9 | 166.6 | 129.7 | 173.5 | 10.9 | 882.6 | 785.3 | 0.396 | 43.1 ± 7.7 | 33.3 | 65.9% | 0.42 (2/5) | **8.8%** |
| *Rejected Unconstrained Trap* | 132.6 | 278.1 | 0.0 | 164.9 | 11.6 | 1087.2 | 723.0 | 0.401 | 48.4 ± 6.7 | 39.9 | 89.6% | 0.96 **(0/5)** | *Rejected* |

### Visual Highlights & Batching Robustness

![Q2 Pareto Frontier and Portfolio Evaluation](q2/figures/q2_fig3_pareto_and_portfolio.png)
*Left: Cement content vs. calibrated pass probability across all 417 existing 28-day mixes, constrained Pareto frontier (`C1–C11`), rejected naive trap (`132.6 kg/m³`), and 3 chemically distinct recommended mixes. Right: One-sided 90% prediction bands, multi-model consensus, and passing-neighbor counts.*

![Q2 Monte Carlo Batching Tolerance & Multi-Seed Stability](q2/figures/q2_fig5_robustness_and_stability.png)
*Left: 250-trial Monte Carlo weighing/moisture perturbation audit ($\pm 2\%$ binder, $\pm 3\%$ effective water, $\pm 5\%$ SP, $\pm 1.5\%$ aggregates)—Mix 2 maintains 100.0% predicted batches $\ge 40\text{ MPa}$, whereas the unreplicated `141.9 kg/m³` boundary record collapses to 8.8%. Right: Three independent DE seeds on Mix 1 converge within `1.0 kg/m³`.*

### Laboratory Validation Protocol (Round 1 $\rightarrow$ Round 2)
- **Batching controls:** Pre-condition aggregates to **saturated surface-dry (SSD)** state ($\pm 1.5\%$ effective water tolerance), cast 3 replicate 28-day cylinders per mix (ASTM C39 / EN 12390) + 2 optional 7-day cylinders, and record fresh density, air content, and slump/workability.
- **Decision rules:** **Pass** if $\bar{f}_{28} \ge 40.0\text{ MPa}$, $f_{28,\min} \ge 37.0\text{ MPa}$, and fresh density within $\pm 3\%$ yield; **Conditional/Re-batch** for $38.0–39.9\text{ MPa}$ or $\text{CoV} > 8\%$; **Reject** below $38.0\text{ MPa}$.
- **Round 2 Bayesian/Empirical Update:** Append Round 1 results, update $\sigma_{\text{ale}}$ from observed within-batch variance, and estimate local-materials bias offset $\Delta = \text{mean}(y_{\text{lab}} - \hat{y}_{\text{ens}})$ to adapt Yeh's 1998 Taiwanese baseline to local cement/SCM reactivity.

---

## Quickstart & Reproducibility

Both notebooks run end-to-end on an ordinary laptop **CPU** (no GPU required) with deterministic `SEED = 42`.

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Ditt-A/ai-surrogate-optimization.git
cd ai-surrogate-optimization

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Reproduce Study 1 (Airfoil Surrogate, ~4–5 min CPU)
```bash
cd q1
python -c "import nbformat; from nbclient import NotebookClient; nb=nbformat.read('q1_airfoil_surrogate.ipynb', 4); NotebookClient(nb, timeout=360).execute(); nbformat.write(nb, 'q1_airfoil_surrogate.ipynb')"
```

### 3. Reproduce Study 2 (Concrete Mix Optimization, ~3.5–4 min CPU)
```bash
cd ../q2
python -c "import nbformat; from nbclient import NotebookClient; nb=nbformat.read('q2_concrete_mix_optimization.ipynb', 4); NotebookClient(nb, timeout=360).execute(); nbformat.write(nb, 'q2_concrete_mix_optimization.ipynb')"
```

*(Alternatively, open [`q1/q1_airfoil_surrogate.ipynb`](q1/q1_airfoil_surrogate.ipynb) or [`q2/q2_concrete_mix_optimization.ipynb`](q2/q2_concrete_mix_optimization.ipynb) in Jupyter / VS Code and click **Run All**.)*

---

## Key Assumptions & Limitations

- **Q1 — Airfoil Surrogate:** Assumes constant airfoil geometry (NACA 0012), span, surface condition, microphone placement, and standard air kinematic viscosity ($\nu = 1.5 \times 10^{-5}\text{ m}^2/\text{s}$). Model predictions are strictly scoped to the verified NASA RP-1218 envelope ($\text{AoA} \le 10^\circ$).
- **Q2 — Concrete Optimization:** Assumes standard specific gravities for $1\text{ m}^3$ volume balance ($\rho_{\text{cem}}=3.15$, $\rho_{\text{slag}}=2.90$, $\rho_{\text{fa}}=2.30$, $\rho_{\text{water}}=1.00$, $\rho_{\text{SP}}=1.10$, $\rho_{\text{agg}}=2.65\text{ g/cm}^3$). Out-of-scope industrial factors (workability/slump, drying shrinkage, durability, regional fly-ash class / slag activity index, ingredient costs, and local building codes) are intentionally not fabricated and are surfaced as explicit laboratory risk flags.

---

## Data Attribution, AI Disclosure & References

### Datasets (CC BY 4.0)
- **Airfoil Self-Noise:** T. F. Brooks, D. S. Pope, and M. A. Marcolini (1989), *Airfoil Self-Noise and Prediction*, NASA RP-1218. UCI ML Repository ([DOI: 10.24432/C5VW2C](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise)).
- **Concrete Compressive Strength:** I-C. Yeh (1998), *Modeling of strength of high-performance concrete using artificial neural networks*, Cement and Concrete Research 28(12), 1797–1808. UCI ML Repository ([DOI: 10.24432/C5PK67](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)).

### Core Algorithmic References
- Prokhorenkova et al. (2018), *CatBoost: Unbiased Boosting with Categorical Features* (NeurIPS).
- Chen & Guestrin (2016), *XGBoost: A Scalable Tree Boosting System* (KDD).
- Ke et al. (2017), *LightGBM: A Highly Efficient Gradient Boosting Decision Tree* (NeurIPS).
- Storn & Price (1997), *Differential Evolution — A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces*, Journal of Global Optimization.

### AI & Tool Usage Disclosure
- **AI Assistant:** Google Antigravity (Gemini) assisted with notebook refactoring, matplotlib visualization, LaTeX report typesetting, and statistical rigor checks.
- **Human Ownership:** All engineering decisions—grouped cross-validation design, $\delta^*$ exclusion/oracle ablation, near-duplicate concrete clustering, multi-family UQ calibration, passing-neighbor constraints, rejection of the `132.6 kg/m³` extrapolation trap, batching-tolerance simulation, and laboratory protocol design—were directed and empirically verified against actual dataset outputs by the author.
