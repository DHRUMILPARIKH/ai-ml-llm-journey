# Knowledge check · Week 4 · Thursday · Jacobians, Hessians, convexity

Take it **after** the concept, book notes and hands-on (15 min).

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book section and add 30 min on Sunday.

## Part A: quick check

**1. (Concept)** At a critical point of a smooth function of three variables, the Hessian has eigenvalues 5, 2 and 0. What does the second-derivative test tell you?

**2. (Calculation)** f(x, y) = 3x² − 2xy + y². Find the Hessian, its eigenvalues and its condition number. What kind of point is (0, 0)?

**3. (Predict the output)**

```python
import numpy as np
X = np.array([[1., 0.], [1., 1.], [1., 2.]])
H = 2 * X.T @ X
print(H)
print(np.linalg.eigvalsh(H).min() > 0)
```

## Part B: post-learning analysis

**4. (Pick the right method)** Pick an optimiser for each and say why in one line: (a) a logistic regression with 30 standardised features where you need coefficients accurate to 6 decimals; (b) a 50-million-parameter image classifier.

**5. (Real-life calculation)** A boiler's running cost, in scaled units, depends on temperature t and pressure p: C(t, p) = 2t² + 2tp + 3p² − 20t − 26p. Find the critical point, show it is a minimum, and give the cost there.

**6. (From the book)** The book says Newton's method is out of reach for big networks because of the Hessian. For a 7-billion-parameter model, how many entries does the Hessian have and how much memory would it take in float32 (4 bytes)? If you double the parameters, how much slower is an O(k³) solve?

**7. (Your hands-on)** On CCPP, the Hessian of the MSE had condition number about 4.5 × 10¹⁰ with raw features and about 23.7 after standardising. Gradient descent with η = 1/λ_max converged in about 150 steps on scaled data, but after 20,000 steps on raw data the MSE was still about 38.9 (the minimum is 20.9) and the intercept was still near 0 instead of 454. Explain why.

**8. (What would go wrong if…)** …you ran Newton's method, **x** ← **x** − H⁻¹∇f, on f(x, y) = x² − y² starting from (1, 0.5), hoping to find a minimum?

<details>
<summary>Answers (open after you have tried all 8)</summary>

**1.** **Inconclusive.** Two eigenvalues are positive, but the zero eigenvalue means the surface is flat to second order in one direction. The point could be a minimum or a saddle; check higher-order terms or nearby values. (Example: x⁴ + y⁴ and −x⁴ − y⁴ both have a zero Hessian at the origin but are a min and a max.)

**2.** ∂²f/∂x² = 6, ∂²f/∂y² = 2, ∂²f/∂x∂y = −2, so H = [[6, −2], [−2, 2]]. trace = 8, det = 12 − 4 = 8, λ = 4 ± √(16 − 8) = 4 ± 2√2 = **6.828 and 1.172**. Both > 0 → PD → (0, 0) (where ∇f = (6x − 2y, −2x + 2y) = 0) is a **minimum**; since H is constant and PD, f is strictly convex and this is the global minimum. κ = 6.828/1.172 = **5.83**.

**3.**
```
[[ 6.  6.]
 [ 6. 10.]]
True
```
XᵀX = [[3, 3], [3, 5]] (3 rows; column sums 0 + 1 + 2 = 3; squares 0 + 1 + 4 = 5), doubled. Eigenvalues: trace 16, det 60 − 36 = 24 → 8 ± √40 = 1.675 and 14.325, both > 0, so `True`: this least-squares loss is strictly convex.

**4.** (a) **Newton (`newton-cg`) or L-BFGS** (scikit-learn's default `lbfgs`). The loss is convex and smooth, and a 31 × 31 Hessian is tiny, so second-order methods reach high precision in a handful of steps. (b) **A first-order method: SGD with momentum or Adam.** A 5 × 10⁷ square Hessian (2.5 × 10¹⁵ entries) can't be stored or solved, and the loss is non-convex anyway.

**5.** ∂C/∂t = 4t + 2p − 20 = 0 and ∂C/∂p = 2t + 6p − 26 = 0. From the first, p = 10 − 2t; substitute: 2t + 60 − 12t = 26 → t = **3.4**, p = **3.2**. H = [[4, 2], [2, 6]]: trace 10, det 24 − 4 = 20, λ = 5 ± √5 = 7.236 and 2.764, both > 0 → **minimum** (global, since H is constant PD). C = 2(11.56) + 2(10.88) + 3(10.24) − 68 − 83.2 = 23.12 + 21.76 + 30.72 − 151.2 = **−75.6**.

**6.** k² = (7 × 10⁹)² = **4.9 × 10¹⁹ entries**; × 4 bytes = 1.96 × 10²⁰ bytes ≈ **196 exabytes**. Doubling k: 2³ = **8× slower**.

**7.** The speed of gradient descent is set by the condition number. With η = 1/λ_max, the slowest direction (the eigenvector of λ_min) shrinks only by a factor (1 − 1/κ) per step. Scaled: κ ≈ 24, so the error falls about 4% per step, and ~150 steps suffice. Raw: κ ≈ 4.5 × 10¹⁰, so the slow direction shrinks by about 2 × 10⁻¹¹ per step. That is effectively frozen. The flattest direction is mostly the intercept, which is why it stays near 0 when it should be 454: the AP column (values around 1,010) dominates λ_max and forces a tiny step. Standardising makes the bowl round, so one step size suits every direction.

**8.** Newton finds where the **gradient is zero**, not where the function is lowest. Here ∇f = (2x, −2y) and H = diag(2, −2), so the step lands at (1, 0.5) − (2/2, −1/−2) = **(0, 0) in one step: the saddle point**, not a minimum (f has no minimum; it falls forever along y). The negative eigenvalue flips the y-step uphill. Gradient descent would instead move away from the saddle along y. This is why plain Newton is unsafe on non-convex losses and why practical variants modify H to make it positive definite.

</details>
