# Knowledge check · Week 4 · Wednesday · Matrix calculus

Take it **after** the concept, book notes and hands-on (15 min).

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book section and add 30 min on Sunday.

## Part A: quick check

**1. (Concept)** In numerator layout, what is the shape of (a) ∂f/∂**x** for a scalar f of a 4-vector **x**, (b) the Jacobian of **f**: ℝ³ → ℝ², (c) ∂f/∂**X** for a scalar f of a 2 × 5 matrix **X**? What shape does PyTorch give `X.grad` in case (c)?

**2. (Calculation)** f(**x**) = **x**ᵀA**x** with A = [[3, 1], [1, 2]] and **x** = (2, −1). Find f and ∇f.

**3. (Predict the output)**

```python
import numpy as np
X = np.array([[1., 2.], [1., 0.], [1., -1.]])
y = np.array([3., 1., 0.])
w = np.array([1., 0.])
print(2 * X.T @ (X @ w - y))
```

## Part B: post-learning analysis quiz

**4. (Pick the method)** A bank fits a logistic model on 2 million customers × 50 features and needs the gradient at every step. Choose: (a) a Python loop over customers adding (pᵢ − yᵢ)**x**ᵢ, (b) the vectorised Xᵀ(σ(X**w**) − **y**), (c) central differences for each of the 51 weights. Say what (a) and (c) are still good for.

**5. (Real-life calculation)** A snack shop's weekly profit (₹) from tea and samosa prices **p** = (p_tea, p_samosa) is P(**p**) = **b**ᵀ**p** − **p**ᵀA**p**, with **b** = (200, 160) and A = [[4, 1], [1, 3]]. Today **p** = (15, 20). (a) Find ∇P. (b) Should the owner raise or lower each price? (c) Find the best prices and the profit there, and compare with today's profit.

**6. (From the book)** The book's scalar-by-matrix example is f(**X**) = ½(x₀x₃ + x₁x₂)² with **X** = [[x₀, x₁], [x₂, x₃]]. At **X** = [[1, 2], [3, 4]], give (a) the book's numerator-layout ∂f/∂**X** and (b) what `X.grad` would print in PyTorch. Why do they differ?

**7. (Interpret your hands-on)** On the standardised breast-cancer training set (455 rows, intercept + 30 features), at **w** = **0** you found mean log loss 0.6931, ∂L/∂w₀ = −0.1264 and ∂L/∂w_mean radius = +0.354. (a) Why exactly 0.6931? (b) Where does −0.1264 come from? (c) Which way should w_mean radius move, and what does that say about large tumours, given that label 1 = benign? (d) L-BFGS needed 59 function evaluations with your gradient and 2,144 without it. Why so many more?

**8. (What would go wrong if…)** You type `X @ (p - y)` instead of `X.T @ (p - y)`. What happens with the breast-cancer X (455 × 31)? What would happen if X happened to be square?

---

<details>
<summary><b>Answers (open after you have tried all 8)</b></summary>

**1.** (a) 1 × 4, a row (the gradient ∇f is its 4 × 1 transpose). (b) 2 × 3: one row per output, one column per input. (c) 5 × 2, arranged like **X**ᵀ. PyTorch gives `X.grad` the shape of **X**, 2 × 5: the transpose of the book's arrangement.

**2.** f = 3·2² + 2·1·(2)(−1) + 2·(−1)² = 12 − 4 + 2 = **10**. A is symmetric, so ∇f = 2A**x** = 2·(3·2 + 1·(−1), 1·2 + 2·(−1)) = 2·(5, 0) = **(10, 0)**. Check by partials: f = 3x₀² + 2x₀x₁ + 2x₁², ∂₀ = 6x₀ + 2x₁ = 10, ∂₁ = 2x₀ + 4x₁ = 0 ✓.

**3.** `[ -2. -10.]`. X**w** = (1, 1, 1); residual **r** = (1 − 3, 1 − 1, 1 − 0) = (−2, 0, 1); Xᵀ**r** = (−2 + 0 + 1, 2·(−2) + 0 + (−1)·1) = (−1, −5); times 2 = (−2, −10).

**4.** **(b)**. One matrix product over 2 million rows is fast and exact. (a) gives the same numbers but a Python loop over 2 million rows per step is far too slow; it is useful as a readable reference on a small sample. (c) needs 2 × 51 = 102 full loss evaluations per gradient and has rounding error; use it once, on a small sample, as a gradient check.

**5.** (a) ∇P = **b** − (A + Aᵀ)**p** = **b** − 2A**p**. A**p** = (4·15 + 20, 15 + 3·20) = (80, 75), so ∇P = (200 − 160, 160 − 150) = **(40, 10)**. (b) Both partials are positive: raise both prices (tea more urgently, ₹40 extra profit per ₹1, versus ₹10 for samosa). (c) Set ∇P = 0: 2A**p** = **b** → **p** = (2A)⁻¹**b** = **(₹20, ₹20)**. P(20, 20) = 4,000 + 3,200 − 3,600 = **₹3,600**, versus P(15, 20) = 3,000 + 3,200 − 2,700 = **₹3,500** today: ₹100 more per week.

**6.** g = 1·4 + 2·3 = 10, f = 50, df/dg = g = 10. (a) Book: g·[[x₃, x₁], [x₂, x₀]] = **[[40, 20], [30, 10]]**. (b) PyTorch: entry (i, j) = ∂f/∂Xᵢⱼ in **X**'s own seat: **[[40, 30], [20, 10]]**. They differ only by a transpose: numerator layout arranges ∂f/∂**X** like **X**ᵀ; autograd stores it like **X**.

**7.** (a) At **w** = 0 every p = σ(0) = 0.5, and −log 0.5 = log 2 = 0.6931 for every row, whatever its label. (b) ∂L/∂w₀ = mean(pᵢ − yᵢ) = 0.5 − mean(y) = 0.5 − 285/455 = 0.5 − 0.6264 = −0.1264. Negative → raise the intercept, because 63% of training tumours are benign (label 1). (c) The partial is positive, so **lower** w_mean radius. A negative weight means larger radius → lower probability of label 1 (benign) → more likely malignant. (d) Without a gradient, SciPy estimates it by finite differences: about 31 extra loss evaluations per step (one per weight) on top of the normal ones. 60 iterations × ~36 evaluations ≈ 2,100. Your analytic gradient costs about one loss evaluation.

**8.** NumPy raises `ValueError: matmul: ... mismatch in its core dimension` because (455 × 31) @ (455,) can't be multiplied: the shape check saved you. If X were square (n = d), the product would run, return a vector of the right length, and be **wrong without any warning**: gradient descent would wander or diverge. That is why you run a finite-difference gradient check once on every new gradient function.

</details>
