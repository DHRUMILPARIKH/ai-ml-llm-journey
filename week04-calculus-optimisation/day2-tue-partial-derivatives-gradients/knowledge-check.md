# Knowledge check · Week 4 · Tuesday · Partial derivatives and gradients

Take it **after** the concept, book notes and hands-on (15 min).

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book section and add 30 min on Sunday.

## Part A: quick check

**1. (Concept)** In plain words, what does ∂f/∂y measure, and what do you do with x while you compute it? How is the gradient ∇f built from the partials?

**2. (Calculation)** f(x, y) = 3x²y + 2y³. Find ∇f at (1, 2) and its length.

**3. (Predict the output)**

```python
import numpy as np
f = lambda v: v[0]**2 + 3*v[0]*v[1]
v = np.array([2.0, 1.0]); h = 1e-4
e = np.array([0.0, h])
print(round((f(v + e) - f(v - e)) / (2*h), 4))
```

## Part B: post-learning analysis quiz

**4. (Pick the method)** A model has 5 million weights and you need the gradient of its loss at every training step. Choose: (a) central differences for every weight, (b) an analytic or autograd gradient, (c) solve ∇L = 0 by hand. Say what (a) is still good for.

**5. (Real-life calculation)** A tea stall's weekly profit (in ₹100s) is P(x, y) = 40x + 30y − x² − y² − xy, where x is hundreds of cups of tea and y is hundreds of snacks. This week x = 10, y = 5. (a) Find ∇P. (b) If the owner can grow only one line slightly, which one? (c) What is the rate of profit gain if both grow equally, u = (1, 1)/√2, and what is the best possible rate?

**6. (From the book)** For the book's f(x, y) = x² + xy + y² at (0.5, −0.4), the gradient is (0.6, −0.3). (a) Which direction makes f *fall* fastest, and at what rate? (b) Compute the directional derivative along u = (1, 2)/√5 and say what it means.

**7. (Interpret your hands-on)** At w₁ = (450, −10, −5, 0, 0) (intercept, AT, V, AP, RH, standardised features) your gradient was (−8.862, 3.933, 2.814, −3.393, 0.647). (a) For each weight, should it go up or down to reduce the MSE? (b) The best weights are (454.431, −14.764, −2.950, 0.370, −2.312). The V partial says "decrease w_V", yet the best w_V (−2.95) is *higher* than −5. Is the gradient wrong?

**8. (What would go wrong if…)** You code the gradient as (2/n) Xᵀ(y − Xw) and train with w ← w − ηg. What happens to the loss, and how would a gradient check expose it?

---

<details>
<summary><b>Answers (open after you have tried all 8)</b></summary>

**1.** ∂f/∂y is the rate at which f changes when only y moves a little: the slope along the y direction. You hold x fixed and treat it as a constant. The gradient stacks every partial into one vector, ∇f = (∂f/∂x, ∂f/∂y, …). It points in the direction of steepest increase, and its length is that steepest rate.

**2.** ∂f/∂x = 6xy = 6 × 1 × 2 = **12**. ∂f/∂y = 3x² + 6y² = 3 + 24 = **27**. ∇f(1, 2) = (12, 27), length √(144 + 729) = √873 = **29.55**.

**3.** It prints **6.0**. e nudges only the second coordinate, so this is ∂f/∂y = 3x = 3 × 2 = 6. f is linear in y, so the central difference is exact (up to rounding, which `round` removes).

**4.** **(b).** (a) needs 2 × 5,000,000 = 10 million loss evaluations per step; autograd gets all 5 million partials for roughly the cost of a few loss evaluations. (c) is impossible: a network's ∇L = 0 has no closed-form solution. Central differences are still the right tool for *testing* the gradient code on a handful of weights.

**5.** (a) ∂P/∂x = 40 − 2x − y = 40 − 20 − 5 = **15**; ∂P/∂y = 30 − 2y − x = 30 − 10 − 10 = **10**. ∇P = (15, 10). (b) Tea: each extra 100 cups adds about ₹1,500 a week, against ₹1,000 for snacks. (c) Equal growth: (15 + 10)/√2 = **17.68** per unit step. Best possible rate = ‖∇P‖ = √325 = **18.03**, in direction (15, 10)/18.03 = (0.83, 0.55): grow tea a bit faster than snacks. (The peak is at x = 50/3, y = 20/3, where ∇P = 0.)

**6.** (a) Along −∇f = (−0.6, 0.3), as a unit vector (−0.894, 0.447). Rate −‖∇f‖ = **−0.6708**. The book's "direction of maximum change" means steepest *increase*; downhill is the minus sign. (b) (1 × 0.6 + 2 × −0.3)/√5 = 0/√5 = **0**. That direction runs along the contour line: f doesn't change at first.

**7.** (a) Move against the sign of each partial: intercept **up** (−8.862), w_AT **down** (+3.933), w_V **down** (+2.814), w_AP **up** (−3.393), w_RH **down** (+0.647). (b) No. The gradient is a *local* signpost: at this point, lowering w_V reduces the loss fastest. AT and V are strongly correlated (r = 0.84 on the training set), so the bowl is stretched diagonally, and the downhill path curves. As w_AT moves to −14.8, it takes over part of V's job and w_V has to come back up. Gradients point across contours, not at the minimum.

**8.** The sign is flipped, so each step goes **uphill** and the loss grows. In the notebook, one step with η = 0.1 from w₁ raises MSE from 48.39 to 61.27 instead of lowering it to 38.50. A gradient check compares your g with the central-difference slopes: every entry has the opposite sign, so the relative error is ‖−g − g‖/‖g‖ = **2**, far above 1e−6.

</details>
