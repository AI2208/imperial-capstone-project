# Datasheet for the BBO Capstone Project Dataset

## Motivation

This dataset was created to provide a transparent, reproducible record of all query submissions and observed function evaluations made during the Black-Box Optimisation (BBO) capstone project. The project involves optimising eight unknown objective functions over a series of weekly submission rounds, and this dataset captures the full history of inputs queried and outputs received throughout that process.

It supports two primary tasks:

- **Optimisation analysis**: enabling review of how the strategy evolved across rounds and how earlier observations shaped later decisions.
- **Reproducibility**: preserving a complete log of submitted inputs and returned outputs so that results can be traced and understood in context.

---

## Composition

The dataset consists of input query vectors and their corresponding scalar function evaluations, across all eight functions and all submission rounds. Each function's data is stored in its own subdirectory under `data/function_N/`, containing:

- `initial_inputs.npy` / `initial_outputs.npy` — the baseline samples provided at the start of the project, in NumPy binary format.
- `all_observations.csv` — the complete observation log including initial samples and all subsequent BO query rounds, in CSV format with column headers.

**Per-function breakdown:**

| Function | Dimensions | Initial samples | BO rounds | Total observations |
|----------|:----------:|:---------------:|:---------:|:------------------:|
| function_1 | 2 | 10 | 8 | 18 |
| function_2 | 2 | 10 | 8 | 18 |
| function_3 | 3 | 15 | 8 | 23 |
| function_4 | 4 | 30 | 8 | 38 |
| function_5 | 4 | 20 | 7 | 27 |
| function_6 | 5 | 20 | 8 | 28 |
| function_7 | 6 | 30 | 8 | 38 |
| function_8 | 8 | 40 | 8 | 48 |

**Total: 238 observations across 8 functions.**

The CSV files contain columns `x1, x2, ..., xd, output` for each function. Functions 6 and 7 additionally include a `rank` column used during notebook analysis. All input values are `float64` normalised to $[0,1]^d$; outputs are `float64` scalar values. There are no missing values.

The dataset is small by design — the evaluation budget is strict, so the number of observations per function is limited. It does not reveal the true underlying objective surfaces; it only captures what was actually evaluated.

---

## Collection Process

Queries were generated iteratively using Bayesian Optimisation with a Gaussian Process (GP) surrogate model. The kernel was a product of a constant kernel and a Matérn kernel ($\nu = 2.5$), with a white noise term for numerical stability. The primary acquisition function was Expected Improvement (EI); Upper Confidence Bound (UCB) was used selectively in later rounds to promote exploration when EI had converged on a narrow region.

The process for each round was:

1. Fit the GP surrogate to the cumulative dataset of inputs and outputs observed so far.
2. Generate a large candidate pool via Sobol quasi-random sequences.
3. Score candidates by acquisition value (EI or UCB) and filter by a minimum pairwise distance to promote diversity.
4. Submit the top candidate and record the returned function evaluation.
5. Append the new observation to the dataset and repeat in the following round.

Early rounds prioritised broad exploration due to high uncertainty across the input space. As more observations accumulated, the strategy shifted to a focused trust-region search around the current best point. Configuration choices — kernel hyperparameters, acquisition function parameters, trust region bounds — were adjusted on a per-function basis as structure emerged from exploratory data analysis.

The collection spans the full duration of the capstone project, with one query per function submitted per week.

---

## Preprocessing and Uses

The following transformations were applied where appropriate:

- **Log transformation**: applied to function outputs exhibiting a wide dynamic range, to help the GP model relative changes rather than being dominated by extreme values.
- **Input normalisation**: all inputs are already normalised to $[0,1]^d$ as specified by the challenge format; no additional scaling was required.

No transformations are applied to the stored data files. The raw `.npy` and `.csv` files contain the original submitted inputs and received outputs exactly as recorded. Any transformations (log scaling, feature normalisation) are applied within the notebooks at analysis time and are not written back to the dataset.

**Intended uses**: documenting and reviewing the optimisation process; comparing strategies across functions and rounds; supporting academic submission and portfolio review.

**Inappropriate uses**: this dataset should not be treated as a benchmark for general black-box optimisation claims, nor should it be used to infer the full underlying objective functions. It reflects only the observations made under a constrained budget and a specific strategy.

---

## Distribution and Maintenance

The dataset is hosted in the project's public GitHub repository, alongside the notebooks and supporting documentation. Version control via Git provides a traceable history of all changes.

The dataset is maintained by the project author. The terms of use are academic and portfolio review. Any reuse should preserve the project context and not misrepresent the scope or generalisability of the results.
