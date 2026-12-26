# Knowledge check · Week 4 · Saturday · The week in five questions

Take this **after** the lab. 10–15 minutes, no notes.

**Scoring:** 5 → move on · 3–4 → re-read the weak day's README on Sunday · 0–2 → redo that day's notebook and add 30 min on Sunday.

**Q1 (Mon, calculation).** f(w) = w⁴ − 4w². Find every critical point, classify each with the second derivative, and give f at the minima. If you start gradient descent at exactly w = 0, where does it go?

**Q2 (Tue + Thu + today, calculation).** f(w₁, w₂) = (w₁ − 2)² + 10·w₂². (a) Compute ∇f at (0, 1). (b) Take one gradient-descent step with η = 0.05. (c) Give the Hessian, its condition number, and the largest η for which GD converges.

**Q3 (Wed, predict the output).**

```python
import numpy as np
X = np.array([[1., 2.], [1., -1.]])
y = np.array([1., 0.])
w = np.zeros(2)
p = 1 / (1 + np.exp(-X @ w))
print(X.T @ (p - y) / len(y))
```

**Q4 (Fri, calculation).** A classifier outputs logits z = (1000, 1001, 1002). (a) What does `np.exp(z) / np.exp(z).sum()` print, and why? (b) Compute the softmax probabilities the stable way, to 4 decimals. (c) Compute logsumexp(z).

**Q5 (Sat, what would go wrong if…).** (a) You reuse η = 0.1, which worked on standardised CCPP, on the **raw** CCPP features. (b) You train logistic regression on breast cancer with **no** penalty and run GD for 100,000 steps "to get the exact answer". What happens in each case, and why?

<details>
<summary>Answers</summary>

**Q1.** f′(w) = 4w³ − 8w = 4w(w² − 2) = 0 → **w = 0, +√2, −√2** (±1.414). f″(w) = 12w² − 8. At 0: f″ = −8 < 0 → **local maximum** (f = 0). At ±√2: f″ = 24 − 8 = 16 > 0 → **minima**, f = 4 − 8 = **−4**. GD started exactly at w = 0 **stays there forever**: the gradient is 0, so every step is 0, even though it is a maximum. In practice any tiny nudge (random initialisation, SGD noise) sends it rolling to −√2 or +√2. This is why networks are never initialised with all weights equal to 0.

**Q2.** (a) ∂f/∂w₁ = 2(w₁ − 2) = **−4**; ∂f/∂w₂ = 20·w₂ = **20**. ∇f = (−4, 20). (b) w ← (0, 1) − 0.05·(−4, 20) = **(0.2, 0)**. The w₂ part landed exactly on its minimum because η·20 = 1. (c) H = diag(2, 20), constant. κ = 20/2 = **10**. GD converges for **η < 2/λ_max = 2/20 = 0.1**. At η = 0.1, w₂ flips sign every step without shrinking (|1 − 0.1·20| = 1); above it, it grows.

**Q3.** Prints **`[ 0.   -0.75]`**. With w = 0, both probabilities are σ(0) = 0.5, so p − y = (−0.5, 0.5). Xᵀ(p − y) = (1·(−0.5) + 1·0.5, 2·(−0.5) + (−1)·0.5) = (0, −1.5). Divide by n = 2 → (0, −0.75). This is Wednesday's logistic gradient (1/n)Xᵀ(σ(Xw) − y), the exact line you used in Step 6.

**Q4.** (a) **`[nan nan nan]`**: e¹⁰⁰⁰ overflows float64 (limit about e⁷⁰⁹·⁸) to inf, and inf/inf = nan. (b) Subtract the max: z − 1002 = (−2, −1, 0); e^ values = 0.1353, 0.3679, 1; sum = 1.5032. Probabilities **(0.0900, 0.2447, 0.6652)**. Subtracting a constant from every logit does not change the softmax. (c) logsumexp(z) = 1002 + ln(1.5032) = 1002 + 0.4076 = **1002.4076**.

**Q5.** (a) On raw features the Hessian's largest eigenvalue is about 2.07 × 10⁶ (AP sits near 1,013 mbar, so its squared values are huge), so the safe step is below 2/2.07 × 10⁶ ≈ 9.7 × 10⁻⁷. η = 0.1 is about 100,000 times too big: the MSE is about 9 × 10¹⁵ after one step and grows about 10¹⁰-fold each step until it overflows to inf. And even at a safe η, κ ≈ 4.5 × 10¹⁰ means the flat directions barely move (MSE 39.6 instead of 20.9 after 10,000 steps). Fix: standardise first (κ ≈ 24). (b) Breast cancer is nearly linearly separable, so with no penalty there is no finite best w: the training loss can always drop a little more by scaling the weights up. In the lab ‖w‖ grew from 3.2 (100 steps) to 44.6 (100,000 steps), training loss fell from 0.056 to 0.016, but test log-loss rose from 0.085 to 0.355 and test accuracy fell from 97.4 % to 92.1 %. The model became overconfident. Fix: keep the L2 penalty (C = 1) or stop early using a validation set.

</details>
