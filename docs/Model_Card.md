# Model Card for the BBO Capstone Project

## Overview

**Approach name:** Sequential Gaussian Process Bayesian Optimisation with adaptive trust regions
**Approach type:** Surrogate-model-based black-box optimisation workflow
**Version:** Capstone submission (8 query rounds per function, plus initial samples)

This is not a predictive model in the conventional sense. It is a decision-making workflow that suggests, one query at a time, where to evaluate eight unknown maximisation objectives. The "model" being documented is the *strategy*. Seven of the eight functions used a Gaussian Process (GP) surrogate with Expected-Improvement-based acquisition; **function 5 used a deliberately simpler greedy hill-climb** because its EDA showed an obviously unimodal landscape with a single dominant basin, and spending queries on GP-driven exploration would have been wasted budget.

---

## Intended Use

This workflow is suitable for **expensive black-box optimisation under a tight evaluation budget** — settings where each function call costs real money, time, or a physical resource, and where the input domain is a low-to-moderate-dimensional continuous box (here, $[0,1]^d$ for $d \in \{2, 3, 4, 5, 6, 8\}$). It is well suited to problems where the practitioner wants a structured, auditable trade-off between exploring uncertain regions and exploiting the current best.

It should **not** be used for:

- Problems where the objective is cheap to evaluate (random search or grid search will be more practical).
- Very high-dimensional spaces ($d \gtrsim 20$), where the GP surrogate and acquisition optimisation both degrade rapidly.
- Strongly discontinuous, noisy, or non-stationary objectives where a stationary Matérn kernel is a poor structural prior.
- Situations requiring formal convergence guarantees from a small budget — the strategy is heuristic and path-dependent.

---

## Details

All eight notebooks share the same outer scaffolding — EDA, then per-round query analysis, then an `add_observation` / `show_top` reporting step — but the inner optimisation engine splits into two families.

### Family A — Bayesian Optimisation (functions 1, 2, 3, 4, 6, 7, 8)

- **Surrogate:** `sklearn` Gaussian Process Regressor with a `ConstantKernel × Matérn(ν=2.5)` kernel and a small white-noise / alpha term for numerical stability.
- **Acquisition:** Expected Improvement (EI) as the default, with Upper Confidence Bound (UCB) as a fallback when EI started saturating around a single candidate.
- **Candidate pool:** Sobol quasi-random sequences over the input box, scored in batches by the acquisition function and filtered by a minimum pairwise distance to avoid duplicates.

This BO family evolved meaningfully across the project rather than being uniform from week one:

- **Rounds 1–2 (manual seeding).** For most functions I picked the first one or two query points by hand from EDA — usually nudging from the best initial sample in the direction suggested by correlations and rank plots. This was deliberate: with only 10–40 initial points, the GP's first fits were not yet trustworthy in higher dimensions.
- **Rounds 3–5 (global BO).** Once enough data had accumulated, I switched to GP + EI over the full $[0,1]^d$ box, using Sobol candidates with a global minimum-distance filter. This produced the biggest jumps for several functions — F4 and F8 in particular discovered new high-value regions that the EDA had not flagged.
- **Rounds 6–8 (focused trust regions).** When EI started recommending points indistinguishable from the current best, I added focused bounds and an "elite trust region" — a smaller box around the top-$k$ observations — and ran a second Sobol pool inside it. The acquisition score was a blend of the global and local pools, then top-$k$ candidates were filtered by diversity. This kept the search exploiting the best basin while still allowing one or two exploratory picks per round.

Per-function tuning included adjusting the kernel alpha, the EI $\xi$ parameter, the Sobol pool size ($2^{16}$ to $2^{18}$), and the global/local minimum-distance thresholds. Functions 6, 7, and 8 also used Mutual Information and PCA-based feature importance to motivate which dimensions to compress the trust region around most aggressively.

### Family B — Greedy correlation-guided hill-climb (function 5)

F5's EDA showed a strongly unimodal surface with one observation (output ≈ 1089) already more than 2× the next best, and consistent feature-output correlations. The strategy was therefore deliberately *not* GP-based:

- **No surrogate.** The clarity of the correlation signal removed the need for a GP fit; a misfit GP in this regime would have wasted queries on uncertainty-driven exploration of regions EDA already ruled out.
- **Direction rule.** At each round, move in the direction indicated by the sign of each feature's correlation with the output — decrease $x_1$, increase $x_2, x_3, x_4$ — using small, fixed-size steps.
- **Adaptive step size.** Step size was re-checked each round; if a round's improvement dropped, the step would be shrunk rather than the direction changed.
- **Reserved fallback.** A GP surrogate was held in reserve in case progress stalled. In practice it was never needed — every round of F5 improved the previous best.

This family produced the largest *absolute* improvement of any function in the project (≈ +3 352).

---

## Performance

Performance is measured by the best observed output value at the end of the 8 query rounds, compared to the best output present in the initial sample.

| Function | $d$ | Strategy | Initial best | Final best | Improvement | Notes |
|----------|:---:|----------|-------------:|-----------:|------------:|-------|
| function_1 | 2 | BO (GP + EI) | 0.00000 | 0.00008 | +0.00008 | Very flat surface; gains are real but small in absolute terms |
| function_2 | 2 | BO (GP + EI) | 0.61121 | 0.65872 | +0.04752 | Quick convergence to a clear ridge |
| function_3 | 3 | BO (GP + EI) | −0.03484 | −0.00755 | +0.02728 | Moved decisively into a higher region; GP later over-explored corners |
| function_4 | 4 | BO (GP + EI + trust region) | −4.02554 | +0.11825 | **+4.14** | Largest BO jump; crossed from negative to positive territory |
| function_5 | 4 | Greedy correlation hill-climb | 1088.86 | 4440.75 | **×4.1** | Unimodal surface exploited directly; no GP fitted |
| function_6 | 5 | BO (GP + EI + PCA-guided trust region) | −0.71426 | −0.27557 | +0.4387 | PCA-guided trust region paid off after a slow start |
| function_7 | 6 | BO (GP + EI + trust region) | 1.36497 | 1.68012 | +0.3152 | BO and manual picks converged on the same low-$x_1$, mid-$x_5$ basin |
| function_8 | 8 | BO (GP + EI + trust region) | 9.59848 | 9.95712 | +0.3586 | Highest-dim problem; BO found a high-$x_5$ basin EDA had missed |

**Headline observations:**

- The strategy improved on the initial best for **every** function — neither family regressed in net terms by the final round.
- The biggest *absolute* gain came from the **non-BO** function (F5), where matching the surface structure with a simpler method outperformed what a generic GP would have delivered.
- Within the BO group, the largest jumps came on the **mid-dimensional functions (F4, F6)**, where the initial sample was sparse enough that there was real room to discover better regions.
- The lowest-dimensional function (F1) and the highest-dimensional (F8) were the hardest to improve on in *relative* terms — F1 because the surface is nearly flat, F8 because the search volume is enormous relative to the budget.

---

## Assumptions and Limitations

**Core assumptions (BO family, functions 1–4, 6–8):**

- The objectives are sufficiently **smooth** that a stationary Matérn kernel can interpolate between sparse samples.
- The relevant signal lives **inside the $[0,1]^d$ box** — no extrapolation outside the stated domain is attempted.
- The objectives are **deterministic** (or close to it). The white-noise term is small, used mainly to keep the Cholesky decomposition stable rather than to model genuine output noise.

**Core assumptions (hill-climb family, function 5):**

- The surface is **unimodal** (or close enough that the dominant peak observed in the initial sample really is the global one).
- Feature-output correlations are **stable across the climb** — i.e. the sign of each correlation does not flip as we move toward the optimum.
- A **fixed-step local move** stays inside the input box and inside the basin; this is checked after every round before committing the next query.

**Known limitations:**

- **Path dependence.** Each notebook's trajectory is heavily shaped by the first two or three rounds. A different manual seed would likely have explored different basins.
- **Trust-region tunnel vision (BO family).** Once the focused bounds shrink around an elite cluster, the workflow has limited ability to discover a competing basin elsewhere in the space. F7 in particular kept revisiting the same low-$x_1$ region late in the project.
- **Curse of dimensionality on F8.** With only 48 observations in an 8D box, the GP's length scales remain very uncertain and EI tends to favour corners of the focused region rather than truly promising interior points.
- **No multi-modal safety net on F5.** The hill-climb has no mechanism to detect a competing basin elsewhere in the box. If the unimodality assumption were wrong, the strategy would happily climb a local peak and never know. The decision to accept this risk was based on the size of the gap between the initial best and second-best observation, not on a formal test.
- **Heuristic, not principled.** The blend between global and local Sobol pools, the choice of $\xi$, the diversity thresholds, and F5's step size were all tuned by inspection rather than by formal cross-validation. Reproducibility is preserved by the explicit hyperparameters in each notebook, but the choices reflect judgement.

---

## Ethical Considerations

The optimisation problem itself is academic, so direct ethical concerns are limited — but the *workflow* matters for any real-world adaptation:

- **Transparency and reproducibility.** Every query and its returned value is logged in the notebook and re-exported to `data/function_N/all_observations.csv`. Anyone re-running the notebooks regenerates the same files. The narrative commentary in each notebook makes the *reasoning* behind each query auditable, not just the numerical result.
- **Honest reporting of failure modes.** I explicitly document rounds where BO regressed (e.g. F8 round 5 returning a worse value than round 4) rather than reporting only the final best. A reader can see what worked and what did not, and recalibrate their confidence accordingly. The Model Card itself is also intentionally explicit about F5 *not* being a BO result, even though that is the headline number.
- **Safety in real-world transfer.** If this workflow were applied to a physical experiment (e.g. chemistry, hardware tuning), both families would need an explicit *safety* constraint. The BO trust-region mechanism will happily query the corners of the input box, and the F5 hill-climb will happily march toward the boundary of the box if the correlations point that way; in a physical setting either could correspond to unsafe operating conditions. Any deployment should wrap the candidate generator in a domain-specific feasibility check.
