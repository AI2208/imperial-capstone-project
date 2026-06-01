# Capstone Project: Black-Box Optimization (BBO) Challenge

## 1. Project Overview

This repo contains all relevant materials and results for my capstone project submission, as part of the Professional Certificate in Machine Learning and Artificial Intelligence course offered by Imperial College London.

The Black-Box Optimisation (BBO) challenge originally took place during the NeurIPS 2020 conference; it involves the optimisation of eight unknown functions, with limited initial samples, under a strict evaluation budget. This is highly relevant for real-world applications where functions are expensive or difficult to evaluate, and so the optimisation strategy and sampling efficiency becomes critical.

The core process is as follows:

1. Perform exploratory data analysis on the initial dataset.
2. Then on a weekly basis:
   - Propose a set of queries (one for each function).
   - Analyse the returned values.
   - Update strategy as necessary.

Minimal information and domain context is provided about these functions, and the goal is to evolve your strategy over time to find the maximising inputs. The skills involved, such as iterative problem-solving and adaptive reasoning, are highly relevant for real-world ML projects and other similar competitions in this space.

---

## 2. Function Inputs & Outputs

All eight functions output a single scalar value which represents the function performance (the value to maximise in this project). Note: there are some negative-valued functions, but the goal is still to maximise in all cases.

The inputs consist of normalised vectors in $[0,1]^d$, where $d$ is the dimension. The dimension ranges from 2D for function 1 to 8D for function 8. The submission format for the queries requires hyphen-separated values, e.g. `0.123456-0.987654` for a 2D function.

All the information provided about the functions themselves has been provided in the table below for completeness.

### Function Descriptions

| Function   | Input    | Output   | Optimisation Goal | Sample Application Description |
|------------|----------|----------|-------------------|-------------------------------|
| Function 1 | 2D array | 1D array | Maximise | Detect likely contamination sources in a two-dimensional area, such as a radiation field, where only proximity yields a non-zero reading. The system uses Bayesian optimisation to tune detection parameters and reliably identify both strong and weak sources. |
| Function 2 | 2D array | 1D array | Maximise | Imagine a black box, or a mystery ML model, that takes two numbers as input and returns a log-likelihood score. Your goal is to maximise that score, but each output is noisy, and depending on where you start, you might get stuck in a local optimum. To tackle this, you use Bayesian optimisation, which selects the next inputs based on what it has learned so far. It balances exploration with exploitation, making it well suited to noisy outputs and complex functions with many local peaks. |
| Function 3 | 3D array | 1D array | Maximise | You're working on a drug discovery project, testing combinations of three compounds to create a new medicine. Each experiment is stored in `initial_inputs.npy` as a 3D array, where each row lists the amounts of the three compounds used. After each experiment, you record the number of adverse reactions, stored in `initial_outputs.npy` as a 1D array. Your goal is to minimise side effects; in this competition, it is framed as maximisation by optimising a transformed output (e.g. the negative of side effects). |
| Function 4 | 4D array | 1D array | Maximise | Address the challenge of optimally placing products across warehouses for a business with high online sales, where accurate calculations are costly and only feasible biweekly. To speed up decision-making, an ML model approximates these results within hours. The model has four hyperparameters to tune, and its output reflects the difference from the expensive baseline. Because the system is dynamic and full of local optima, it requires careful tuning and robust validation to find reliable, near-optimal solutions. |
| Function 5 | 4D array | 1D array | Maximise | You're tasked with optimising a four-variable black-box function that represents the yield of a chemical process in a factory. The function is typically unimodal, with a single peak where yield is maximised. Your goal is to find the optimal combination of chemical inputs that delivers the highest possible yield, using systematic exploration and optimisation methods. |
| Function 6 | 5D array | 1D array | Maximise | You're optimising a cake recipe using a black-box function with five ingredient inputs, for example flour, sugar, eggs, butter and milk. Each recipe is evaluated with a combined score based on flavour, consistency, calories, waste and cost, where each factor contributes negative points as judged by an expert taster. This means the total score is negative by design. To frame this as a maximisation problem, your goal is to bring that score as close to zero as possible or, equivalently, to maximise the negative of the total sum. |
| Function 7 | 6D array | 1D array | Maximise | You're tasked with optimising an ML model by tuning six hyperparameters, for example learning rate, regularisation strength or number of hidden layers. The function you're maximising is the model's performance score (such as accuracy or F1), but since the relationship between inputs and output isn't known, it's treated as a black-box function. Because this is a commonly used model, you might benefit from researching best practices or literature to guide your initial search space. Your goal is to find the combination of hyperparameters that yields the highest possible performance. |
| Function 8 | 8D array | 1D array | Maximise | You're optimising an eight-dimensional black-box function, where each of the eight input parameters affects the output, but the internal mechanics are unknown. Your objective is to find the parameter combination that maximises the function's output, such as performance, efficiency or validation accuracy. Because the function is high-dimensional and likely complex, global optimisation is hard, so identifying strong local maxima is often a practical strategy. For example, imagine you're tuning an ML model with eight hyperparameters: learning rate, batch size, number of layers, dropout rate, regularisation strength, activation function (numerically encoded), optimiser type (encoded) and initial weight range. Each input set returns a single validation accuracy score between 0 and 1. |

---

## 3. Challenge Objectives

The goal of this challenge is to find the optimum for all eight black-box functions under a strict evaluation budget, as described in the sections above.

The key challenges are:

- No functional forms or function properties are provided.
- Some functions are noisy, which can potentially require repeat queries or make modelling more complex.
- Strict evaluation budget — we can only query one data point per week during the project. Furthermore, the initial datasets were also limited in size.

---

## 4. Technical Approach

Across the eight functions my approach settled into a consistent three-phase pattern — EDA, a couple of manual seed queries, and then an iterative optimisation loop — but the optimisation loop itself was **not the same for every function**. Seven of the eight notebooks used a Gaussian-Process-based Bayesian Optimisation (BO) machinery; function 5 instead used a deliberate greedy hill-climb because EDA clearly indicated a unimodal landscape with a strong basin to exploit.

**1. Exploratory Data Analysis (EDA).** Before any queries, I analysed the initial dataset for each function using quartile/elite splits, Pearson and Spearman correlations, mutual information, pair plots, and (for higher-dimensional functions) PCA and RadViz projections. The goal was to identify which input dimensions actually drove the output, which regions of the input box looked promising, and whether a transformation (e.g. log) made the surface easier to model.

**2. Manual / heuristic queries (rounds 1–2).** For most functions I picked the first one or two queries by hand, nudging from the best initial sample in the direction suggested by EDA. With only 10–40 initial points — and as few as 10 for the 2D functions — the GP's earliest fits were not yet trustworthy, so a small amount of human seeding was deliberate rather than incidental.

**3a. Bayesian Optimisation (functions 1–4, 6–8, rounds 3–8).** Once enough data had accumulated, these seven functions moved onto the same BO machinery:

- **Surrogate:** `sklearn` Gaussian Process Regressor with a `ConstantKernel × Matérn(ν=2.5)` kernel and a small white-noise / alpha term for numerical stability.
- **Acquisition:** Expected Improvement (EI) as the default, with Upper Confidence Bound (UCB) used selectively when EI started recommending points indistinguishable from the current best.
- **Candidate generation:** large Sobol quasi-random pools ($2^{16}$ to $2^{18}$ points), scored in batches by the acquisition function and filtered by a minimum pairwise distance to avoid clustering on existing observations.
- **Trust regions:** in the later rounds (typically round 6 onwards), I added focused bounds around the top elite observations and ran a second Sobol pool inside that smaller box. The final pick was chosen from a blended global + local candidate ranking, which kept the search exploiting the best basin while still allowing one or two exploratory picks per round.

**3b. Greedy correlation-guided hill-climb (function 5).** F5's EDA showed a single dominant peak (initial best ~1089, more than 2× the second-best point) and consistent feature-output correlations. Rather than fit a GP I exploited this directly: small, fixed-step nudges in the direction indicated by the sign of each feature's correlation with the output (decrease $x_1$, increase $x_2, x_3, x_4$), with the step size and direction re-checked after every round. This was deliberately simpler than BO — there was no exploration budget worth spending on a clearly unimodal surface — and it produced the largest absolute improvement of any function (≈ +3 352).

**Per-function tuning.** Even within the BO group the framework is only uniform in outline: each notebook tunes its own hyperparameters — the EI $\xi$ parameter, the GP alpha, Sobol pool size, the global/local minimum-distance thresholds, and the shape of the focused trust-region bounds. The higher-dimensional functions (6, 7, 8) also used mutual information and PCA-based feature importance to motivate which dimensions to compress the trust region around most aggressively.

**What changed since the early rounds.** My initial plan leaned more heavily on manual intuition and on comparing different surrogate models. In practice the surrogate comparison was not as informative as I hoped — the Matérn-2.5 GP held up well across all the BO problems — and most of the per-round value came from refining the acquisition stage (Sobol pool size, diversity filtering, trust-region geometry) rather than from changing the surrogate itself. The biggest behavioural shift on the BO side was the move from a single global EI pool to the blended global-plus-trust-region search, which is what unlocked the late-round improvements on F4 and F8. F5's hill-climb, by contrast, was largely fixed from round 1 and only its step size was adjusted as gains slowed.

---

## 5. Setup

### Prerequisites

- Python 3.10+
- A Jupyter-compatible environment (VS Code with the Jupyter extension, JupyterLab, or classic Jupyter Notebook)

### Install dependencies

```bash
pip install -r requirements.txt
```

This installs the exact versions used during the project (`numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `ipykernel`).

### Run notebooks

Open any notebook in `notebooks/` directly in VS Code, or launch JupyterLab from the project root:

```bash
jupyter lab notebooks/
```

Each notebook is self-contained: running it top-to-bottom reproduces the full observation log and re-exports `data/function_N/all_observations.csv`.

---

## Project Structure

```
capstone-project/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   ├── function_1/
│   │   ├── initial_inputs.npy
│   │   ├── initial_outputs.npy
│   │   └── all_observations.csv
│   └── ... (function_2 through function_8)
├── docs/
│   ├── Datasheet.md
│   └── Model_Card.md
└── notebooks/
    ├── function1.ipynb
    └── ... (function2 through function8)
```

- `data/function_N/initial_*.npy` — the baseline inputs and outputs provided at the start of the project.
- `data/function_N/all_observations.csv` — the full observation log (initial samples plus all BO query rounds), regenerated by running the corresponding notebook.
- `docs/Datasheet.md` — dataset documentation (composition, collection process, intended uses).
- `docs/Model_Card.md` — documentation of the optimisation approach, performance summary, assumptions, and limitations.
