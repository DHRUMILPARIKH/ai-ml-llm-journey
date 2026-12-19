# Knowledge check · Week 3 · Saturday · The week in five questions

Take this **after** the lab. 10–15 minutes, no notes.

**Scoring:** 5 → move on · 3–4 → re-read the weak day's README on Sunday · 0–2 → redo that day's notebook and add 30 min on Sunday.

**Q1 (Mon, predict the output).**

```python
import numpy as np
a = np.arange(3).reshape(3, 1)
b = np.arange(4)
print((a + b).shape, (a * b)[2, 3])
```

**Q2 (Tue/Wed, calculation).** u = (1, 2), v = (3, 4). (a) Compute the cosine similarity of u and v. (b) Put them side by side as the columns of a 2 × 2 matrix M. Compute det(M). What is the rank of M, and does Mx = b have exactly one solution for every b?

**Q3 (Thu, calculation).** Two standardised-ish sensor readings have covariance C = [[5, 2], [2, 2]]. Find both eigenvalues, the share of variance PC1 explains, and the PC1 direction as a unit vector.

**Q4 (Fri + today, interpret).** Ridge regression shrinks the part of the fit along each SVD direction by s² / (s² + λ). With λ = 100, compute the factor for a direction with s = 10 and for one with s = 1. Which direction does ridge trust less, and how does that match the "Gaussian prior" story?

**Q5 (Sat, what would go wrong if…).** You fit ridge on CCPP by hand as w = (XᵀX + λI)⁻¹Xᵀy with λ = 1,000, using (a) the **raw** features (AT in °C, AP in mbar, …) and (b) standardised features but with a column of 1s inside X, so the intercept is penalised too, and y left uncentred (mean ≈ 454 MW). What goes wrong in each case?

<details>
<summary>Answers</summary>

**Q1.** Prints **`(3, 4) 6`**. a has shape (3, 1) and b has shape (4,), treated as (1, 4); broadcasting stretches both to (3, 4). Entry [2, 3] of a * b is a[2] · b[3] = 2 · 3 = 6.

**Q2.** (a) u · v = 1·3 + 2·4 = 11; ‖u‖ = √5 = 2.236, ‖v‖ = √25 = 5; cos = 11 / 11.180 = **0.984**: nearly the same direction. (b) M = [[1, 3], [2, 4]], det = 1·4 − 3·2 = **−2**. Non-zero, so **rank 2**, M is invertible, and Mx = b has **exactly one** solution for every b. Note the lesson: cosine 0.984 says "almost parallel", but almost parallel is still independent. A determinant that is non-zero but small relative to the entries' sizes is the warning sign; the condition number measures it properly.

**Q3.** Trace = 7, det = 5·2 − 2·2 = 6, so λ² − 7λ + 6 = 0 → (λ − 6)(λ − 1) = 0 → **6 and 1**. PC1 explains 6 / 7 = **85.7 %**. For λ = 6: (5 − 6)a + 2b = 0 → a = 2b → (2, 1), unit vector **(2, 1)/√5 = (0.894, 0.447)** (the sign is arbitrary).

**Q4.** s = 10: 100 / (100 + 100) = **0.5**. s = 1: 1 / (1 + 100) = **0.0099**. Ridge trusts the s = 1 direction far less: it keeps half of the first and about 1 % of the second. A small singular value means the data barely vary along that direction, so the data say little about the weight there; the prior ("weights are probably near 0") wins. A big singular value means lots of evidence, so the data win. That is Bayes: the posterior leans on the prior exactly where the likelihood is weak.

**Q5.** (a) The penalty λ‖w‖² treats all weights alike, but their sizes depend on units. AP is in mbar (SD ≈ 6) and its weight is 0.062 per mbar; AT's is −1.99 per °C. Change a unit (Pa instead of mbar) and the weight shrinks 100-fold and its penalty 10,000-fold, so the fit depends on your choice of units: features in small units (big numbers) are barely penalised, features in big units are crushed. Standardise first so "one unit" means "one SD" for every feature. (b) Penalising the intercept pulls it toward 0 MW when the plant's average is 454 MW. With λ = 1,000 and the column of 1s (whose squared length is n = 7,654) the intercept shrinks by a factor of about 7,654 / (7,654 + 1,000) = 0.88, so it lands at about 402 MW and test predictions are biased low by about 52 MW (test RMSE ≈ 52.7 MW instead of 4.9). Fix: centre y (and standardise X) and leave the intercept unpenalised, as scikit-learn's `Ridge` does; the intercept is then simply ȳ.

</details>
