# Knowledge check · Week 4 · Friday · Lagrange, KKT, log-sum-exp

Take it **after** the concept, book notes and hands-on (15 min).

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's notes and add 30 min on Sunday.

## Part A: quick check

**1. (Concept)** In KKT, what does complementary slackness say? If an inequality constraint is not tight at the optimum, what is its multiplier?

**2. (Calculation)** Maximise f(x, y) = x·y subject to x + 2y = 20. Find x, y, the best f and λ, and use λ to estimate the best f if the rule became x + 2y = 21.

**3. (Predict the output)**

```python
import numpy as np
from scipy.special import logsumexp
x = np.array([500., 500.])
print(np.log(np.exp(x).sum()))
print(np.log(np.exp(2 * x).sum()))
print(logsumexp(2 * x))
```

## Part B: post-learning analysis

**4. (Pick the right method)** For each, name the tool: (a) split exactly ₹1 lakh of ad budget across 3 channels with diminishing returns, all channels clearly worth funding; (b) the same, but each channel has a maximum spend and some may get nothing; (c) turning 50,000 vocabulary logits from a language model into probabilities in float16.

**5. (Real-life calculation)** Two generators: C₁ = 0.01P₁² + 8P₁ and C₂ = 0.02P₂² + 6P₂ (cost per hour), demand 300 MW. (a) Find the cheapest split and λ. (b) Unit 2 is now capped at 100 MW. Find the new split, λ and unit 2's multiplier μ₂.

**6. (From the book notes)** The IITD checklist names KKT but not Lagrange multipliers. Write the four KKT conditions for minimise f subject to g(**x**) ≤ 0, and say which two drop out when the only constraints are equalities.

**7. (Your hands-on)** With unit 2 capped at 350 MW and D = 950 MW, the solver gave λ ≈ 9.348 and unit 2's marginal cost at 350 MW is 9.208. What is μ₂, what does it mean in money, and why was μ₂ = 0 at D = 850 MW?

**8. (What would go wrong if…)** …you wrote the 350 MW cap in SciPy as `{'type': 'ineq', 'fun': lambda P: P[1] - 350}`?

<details>
<summary>Answers (open after you have tried all 8)</summary>

**1.** μᵢ·gᵢ(**x**) = 0 for every inequality: either the constraint is tight (gᵢ = 0) or its price is zero (μᵢ = 0), or both. A constraint with room to spare has **μ = 0**: loosening it further changes nothing.

**2.** L = xy − λ(x + 2y − 20). ∂/∂x: y = λ. ∂/∂y: x = 2λ. Rule: 2λ + 2λ = 20 → **λ = 5**, **x = 10, y = 5, f = 50**. Estimate at 21: 50 + 5 × 1 = **55**. (Exact: x = 10.5, y = 5.25, f = 55.125.)

**3.**
```
500.69314718055995
inf          (plus a RuntimeWarning: overflow encountered in exp)
1000.6931471805599
```
e⁵⁰⁰ ≈ 1.4 × 10²¹⁷ still fits in float64, so the first line works: log(2e⁵⁰⁰) = 500 + ln 2. e¹⁰⁰⁰ exceeds the float64 limit (≈ e^{709.78}) and becomes inf. `logsumexp` subtracts the max first: 1000 + ln 2.

**4.** (a) **Lagrange multipliers** (one equality, no binding bounds): equalise marginal return per rupee. (b) **KKT** with bounds 0 ≤ spend ≤ cap; in practice a solver like SLSQP or trust-constr. Channels at 0 or at their cap get non-zero multipliers. (c) **Stable softmax / log-sum-exp** (subtract the max; float16 overflows at e^{≈11}, since its largest value is 65,504).

**5.** (a) Marginal costs: 8 + 0.02P₁ = 6 + 0.04P₂ = λ, P₁ + P₂ = 300. P₁ = (λ − 8)/0.02 = 50λ − 400, P₂ = (λ − 6)/0.04 = 25λ − 150. Sum: 75λ − 550 = 300 → **λ = 11.33**, **P₁ = 166.7, P₂ = 133.3 MW**, cost 2766.7. (b) The free answer breaks the cap, so P₂ = **100**, P₁ = **200**. λ = MC₁ = 8 + 4 = **12**. MC₂ at 100 = 6 + 4 = 10, so **μ₂ = 12 − 10 = 2** ≥ 0 ✓. Cost rises to 2800.

**6.** (1) Stationarity ∇f + μ∇g = 0; (2) primal feasibility g ≤ 0; (3) dual feasibility μ ≥ 0; (4) complementary slackness μ·g = 0. With only equalities, **(3) and (4) drop out**: the multiplier can be any sign and the constraint is always tight, which is plain Lagrange.

**7.** **μ₂ = 9.348 − 9.208 ≈ 0.140** per MW per hour. Unit 2 is cheaper at the margin than the units forced to cover for it, so each extra MW of capacity on unit 2 would save about 0.14 cost units per hour (re-solving with a 351 MW cap saves 0.137). At D = 850 the free optimum ran unit 2 at 334.6 MW, under the cap: the constraint was slack, so complementary slackness forces μ₂ = 0.

**8.** SciPy reads 'ineq' as fun(x) ≥ 0, so this says **P₂ ≥ 350**, not ≤. At D = 950 the solver happily returns P₂ ≈ 372.4 MW (cost 9116.5), which looks cheaper than the true 9118.1 but **runs the derated unit above its safe limit**. Always write caps as `cap - P` and check feasibility of the answer.

</details>
