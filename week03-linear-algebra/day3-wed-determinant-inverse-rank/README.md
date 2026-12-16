# Week 3 · Wednesday · Determinant, inverse, rank, solving Ax = b

**Phase 1 · Maths** · 90 min · Reading: Kneusel, *Math for Deep Learning*, Ch 6 "More Linear Algebra", section "Square Matrices", printed pp 128–141 (PDF viewer pp 156–169), explained in [book-notes.md](book-notes.md) · BITS Course 1 (maths foundations) · Hands-on: [exercise.ipynb](exercise.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week03-linear-algebra/day3-wed-determinant-inverse-rank/exercise.ipynb) · Check: [knowledge-check.md](knowledge-check.md)

> "The purpose of computing is insight, not numbers." — Richard W. Hamming (*Numerical Methods for Scientists and Engineers*, 1962)

## Why this day matters

A huge share of applied maths ends in one line: **solve Ax = b**. Fitting a straight line to data, blending raw materials to hit a recipe, balancing currents in a circuit, finding where a robot arm is: all of them are "I know the matrix A and the result b; find the unknowns x". Today you learn the tools that tell you (1) whether there is an answer, (2) whether there is only one, (3) how to compute it safely and (4) how much to trust it. Linear regression's closed-form solution, the **normal equations**, is the first ML algorithm you will build from these parts.

## Start here: words you need today

| Term | Plain meaning |
| --- | --- |
| Linear system | A set of equations where each unknown is only multiplied by a number and added: 2x + y = 50, x + 3y = 60. Written as Ax = b. |
| Coefficient matrix A | The table of numbers multiplying the unknowns. For the system above, A = [[2, 1], [1, 3]]. |
| Square matrix | Same number of rows and columns (n × n). Only square matrices have a determinant and (ordinary) inverse. |
| Identity matrix I | Square, 1s on the diagonal, 0s elsewhere. Acts like the number 1: AI = IA = A. |
| Determinant det(A) | One number computed from a square matrix. Its size says how much A stretches areas (2-D) or volumes (3-D); zero means A squashes space flat. |
| Inverse A⁻¹ | The matrix that undoes A: A⁻¹A = I. Exists only when det(A) ≠ 0. |
| Singular | A square matrix with no inverse (det = 0). "Nonsingular" = invertible. |
| Linearly dependent | One column (or row) can be built from the others, e.g. column 3 = 2 × column 1 + column 2. It adds no new information. |
| Rank | The number of genuinely independent columns (equals the number of independent rows). "Full rank" = no redundancy. |
| Transpose Aᵀ | Rows become columns. |
| Design matrix X | The data table used for regression: one row per example, one column per feature, plus a column of 1s for the intercept. |
| Normal equations | XᵀX w = Xᵀy: the square system whose solution w is the least-squares line. |
| Residual | Actual minus predicted, y − Xw. |
| Condition number κ(A) | How much A can magnify small errors in b (or in A) into errors in x. κ ≈ 1 is perfect; κ ≈ 10ᵏ means you can lose about k significant digits. |
| Float64 precision | NumPy's default numbers carry about 16 significant decimal digits (machine epsilon ≈ 2.2 × 10⁻¹⁶). |

## Idea 1 — The determinant: "how much does this matrix stretch space?"

**Real life.** A photocopier set to 200 % width and 300 % height turns a 1 cm² square into a 6 cm² rectangle. That machine's matrix is [[2, 0], [0, 3]] and its determinant is 2 × 3 = **6**: the area scale factor. A copier whose height setting is 0 % flattens every page into a line; area becomes zero, and you can never recover the original page from the copy. **det = 0 means information was destroyed.**

**Core equations (plain text).**

```
2 × 2:  det([[a, b], [c, d]]) = a·d − b·c
n × n:  det(A) = Σ_j a_0j · C_0j      (cofactor expansion along the first row)
        C_ij = (−1)^(i+j) · det(minor with row i and column j removed)
Rules:  det(AB) = det(A)·det(B)    det(Aᵀ) = det(A)    det(A⁻¹) = 1/det(A)
        det(cA) = cⁿ·det(A) for an n × n matrix     triangular → product of the diagonal
```

**Worked calculation.**
- A = [[1, 2], [3, 4]]: det = 1·4 − 2·3 = 4 − 6 = **−2**. Size 2: areas double. Sign negative: the shape is also flipped (like a mirror image).
- A = [[2, 1], [4, 2]]: det = 2·2 − 1·4 = **0**. Column 1 is exactly 2 × column 2, so every output lands on one line.
- A = 3I (3 × 3): det = 3³ = **27**, not 3. Scaling every axis by 3 scales volume by 27. This is the det(cA) = cⁿ det(A) rule.

**Why use it.** Theory and small proofs: "is this matrix invertible?", the characteristic equation for eigenvalues (Thursday), the change-of-variables formula in probability (normalising flows in Week 15 use log-determinants), and the normalising constant of the multivariate normal (Week 10), where you use `np.linalg.slogdet` to avoid overflow.

**Not for.** Testing "nearly singular" in real data. The determinant depends on units: multiply a 5 × 5 matrix by 10 and det grows by 10⁵ though nothing about its solvability changed. On today's CCPP data a perfectly redundant design gave det ≈ −1.3 × 10¹⁹, nowhere near 0. Use rank and the condition number instead. And never compute a determinant by cofactor expansion for big n: it takes about n! steps (for n = 20 that is 2.4 × 10¹⁸). NumPy uses LU factorisation, about n³ steps.

## Idea 2 — The inverse: "the undo button"

**Real life.** A currency counter converts rupees to dollars. Its inverse converts dollars back. If two different rupee amounts gave the same dollar amount (a broken converter), there would be no way to undo it: no inverse.

**Core equations.**

```
A⁻¹ A = A A⁻¹ = I
2 × 2:  [[a, b], [c, d]]⁻¹ = (1 / (ad − bc)) · [[d, −b], [−c, a]]
(AB)⁻¹ = B⁻¹ A⁻¹   (order flips, like taking off socks and shoes)
diagonal: inverse = reciprocal of each diagonal entry
orthogonal Q (QᵀQ = I): Q⁻¹ = Qᵀ
```

**Worked calculation.** A = [[4, 7], [2, 6]]. det = 24 − 14 = 10. A⁻¹ = (1/10) · [[6, −7], [−2, 4]] = [[0.6, −0.7], [−0.2, 0.4]]. Check one entry of A·A⁻¹: row 1 · column 1 = 4·0.6 + 7·(−0.2) = 2.4 − 1.4 = 1 ✓.

**Why use it.** Writing formulas compactly (w = (XᵀX)⁻¹Xᵀy is how textbooks write regression), the Mahalanobis distance (Tuesday), covariance "precision" matrices in Gaussian models, and small fixed transforms (undoing a camera calibration, rotating back).

**Not for.** Actually solving Ax = b in code. `np.linalg.inv(A) @ b` does more work than `np.linalg.solve(A, b)` and is usually less accurate. Rule of thumb: **write A⁻¹ on paper, call `solve` in code.**

## Idea 3 — Rank: "how many independent pieces of information?"

**Real life.** A shop records two orders: "2 chai + 1 samosa = ₹50" and "4 chai + 2 samosa = ₹100". The second is just the first doubled. It feels like two equations but carries one piece of information, so you cannot work out both prices. The coefficient matrix [[2, 1], [4, 2]] has **rank 1**.

**Core idea.**

```
rank(A) = number of independent columns = number of independent rows
n × n matrix: rank n  ⇔  det ≠ 0  ⇔  invertible  ⇔  Ax = b has exactly one solution
rank < n:  Ax = b has either no solution or infinitely many
For data X (m rows × p columns, m > p):  full column rank (rank p)  ⇔  XᵀX is invertible
```

**Worked calculation.** The book's matrix [[9, 8, 7], [6, 5, 4], [3, 2, 1]]: row 1 − row 2 = (3, 3, 3) and row 2 − row 3 = (3, 3, 3). So row 1 = 2·row 2 − row 3. Only 2 independent rows: **rank 2**, det = 0. NumPy agrees: `np.linalg.matrix_rank` → 2.

**Why use it.** Spotting redundant features before regression (temperature in °C and in °F, "total = part A + part B", one-hot columns plus an intercept: the "dummy variable trap"). Low rank is also the key idea behind PCA (Thursday), SVD compression (Friday), recommender matrix factorisation (Week 11) and LoRA fine-tuning of LLMs (Week 20).

**Not for.** Measuring "how close" to dependent. Rank is all-or-nothing in exact maths; `matrix_rank` uses a tolerance on singular values. For "almost dependent", look at the condition number.

## Idea 4 — Solving Ax = b, and the normal equations of linear regression

**Real life (exact system).** "2 chai + 1 samosa = ₹50; 1 chai + 3 samosa = ₹60." A = [[2, 1], [1, 3]], b = (50, 60). det = 6 − 1 = 5. A⁻¹ = (1/5)[[3, −1], [−1, 2]]. x = A⁻¹b = (1/5)(3·50 − 60, −50 + 2·60) = (1/5)(90, 70) = (**18, 14**). Chai ₹18, samosa ₹14. Check: 36 + 14 = 50 ✓, 18 + 42 = 60 ✓.

**Real life (more equations than unknowns).** A power plant logs thousands of hours of temperature and output. You want one straight-line rule "output ≈ w₀ + w₁·temperature". No line passes through every point, so Xw = y has no exact solution. **Least squares** picks the w that makes the sum of squared residuals smallest. Setting the derivative to zero (you will derive this in Week 4) gives a small square system:

```
Normal equations:  (XᵀX) w = Xᵀy
X: m × (p+1) design matrix (first column all 1s)    XᵀX: (p+1) × (p+1), symmetric
```

**Worked calculation.** Three points (1, 2), (2, 3), (3, 5). X = [[1, 1], [1, 2], [1, 3]], y = (2, 3, 5).
- XᵀX = [[3, 1+2+3], [6, 1+4+9]] = [[3, 6], [6, 14]]. Xᵀy = (2+3+5, 2+6+15) = (10, 23).
- det(XᵀX) = 42 − 36 = 6. Inverse = (1/6)[[14, −6], [−6, 3]].
- w = (1/6)(14·10 − 6·23, −6·10 + 3·23) = (1/6)(2, 9) = (**0.333, 1.5**). Line: y ≈ 0.333 + 1.5x.
- Residuals: 2 − 1.833 = 0.167, 3 − 3.333 = −0.333, 5 − 4.833 = 0.167. They add to 0, as they must whenever there is an intercept.

**Why use it.** It is the exact, one-shot answer for linear regression: no learning rate, no iterations. It is used in calibration curves, quick baselines, econometrics and inside many other algorithms (Gauss–Newton, Kalman filters, ridge regression).

**When to use it (linear regression, closed form).** Use it when the number of features is modest (up to a few thousand) and the data fit in memory, as with the 5 columns of CCPP. Choose something else when the data are huge or streaming (use SGD, Week 4 Saturday), when the relationship is strongly non-linear with interactions (a gradient-boosted tree, Week 8, will usually beat it) or when features are nearly redundant (use `lstsq`/QR or ridge, Week 7).

**Not for.** Ill-conditioned or rank-deficient X. Forming XᵀX squares the condition number (κ(XᵀX) = κ(X)²), so you lose twice as many digits as necessary. `np.linalg.lstsq` (SVD based) or a QR solve works on X directly.

## Idea 5 — The condition number: "how much should I trust this answer?"

**Real life.** Locating your phone from two cell towers that sit almost on the same line from you: a tiny timing error moves the estimated position by kilometres. Two towers at right angles give a stable fix. Nearly parallel equations behave the same way.

**Core equation.**

```
κ(A) = σ_max / σ_min    (ratio of largest to smallest singular value; Friday explains σ)
relative error in x  ≲  κ(A) × relative error in b
digits lost ≈ log₁₀ κ(A)       float64 has about 16 digits to lose
```

**Worked calculation.** x + y = 2 and x + 1.001y = 2.001 → x = 1, y = 1. Change the right-hand side from 2.001 to 2.002 (a 0.05 % change) and the answer becomes x = 0, y = 2. The answer moved by 100 %. NumPy: κ = 4002. On CCPP with raw units, κ(XᵀX) ≈ 4.5 × 10¹⁰: about 10.7 of the 16 digits are at risk. After standardising each feature, κ ≈ 24: about 1.4 digits.

**Why use it.** A health check before trusting regression coefficients; the reason we standardise features (and the reason gradient descent crawls on badly scaled data, Week 4); the reason ridge regression adds λI (it lifts the smallest singular value).

**Not for.** Judging model accuracy. A well-conditioned problem can still be a bad model, and an ill-conditioned one can still predict well (the predictions are often stable even when individual coefficients are not).

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| Does this square system have exactly one answer? | rank = n (or det ≠ 0 in exact maths) | Two genuinely different shop orders |
| Are some of my features redundant? | `np.linalg.matrix_rank(X)` < number of columns | °C and °F columns side by side |
| How many digits can I trust? | `np.linalg.cond` | Two cell towers in a line |
| Square system, one answer | `np.linalg.solve(A, b)` | Chai and samosa prices |
| More equations than unknowns (fit a line) | `np.linalg.lstsq(X, y)` or normal equations on well-scaled X | Thousands of plant hours, 5 unknowns |
| Redundant or near-redundant X | `lstsq` / `pinv` (Friday), or ridge (Week 7) | Two sensors measuring almost the same thing |
| I need A⁻¹ itself (not just x) | `np.linalg.inv`, sparingly | Mahalanobis, covariance precision matrix |
| Data too big for memory | Gradient descent / SGD (Week 4) | A year of 1-second sensor data |

## Common mistakes

1. Using `np.linalg.inv(A) @ b` instead of `np.linalg.solve(A, b)`.
2. Using `det(A) == 0` (or "det is small") as the singularity test in floating point. Use rank/condition number.
3. Forgetting the column of 1s, so the line is forced through the origin. Check that your intercept is about 454.6 MW on CCPP, not 0.
4. Adding a column that is an exact combination of others (a °F copy, "total" columns, all one-hot dummies plus intercept). `solve` may raise `LinAlgError: Singular matrix`, or, worse, silently return large meaningless coefficients.
5. Reading raw coefficients as importance. −1.98 MW per °C and 0.062 MW per mbar are in different units; standardise to compare (−14.7 vs 0.37 MW per standard deviation).
6. Thinking (AB)⁻¹ = A⁻¹B⁻¹. The order flips.

## Free references

- Gilbert Strang, *MIT 18.06 Linear Algebra*, lectures 2–3 (elimination, inverses), 9–10 (rank), 15–16 (least squares): https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/
- 3Blue1Brown, *Essence of Linear Algebra*, ch. 6 (the determinant) and 7 (inverse, column space, rank): https://www.3blue1brown.com/topics/linear-algebra
- NumPy linear algebra reference (`solve`, `lstsq`, `cond`, `matrix_rank`, `slogdet`): https://numpy.org/doc/stable/reference/routines.linalg.html
- Boyd and Vandenberghe, *Introduction to Applied Linear Algebra* (free PDF), ch. 11–12 (inverses, least squares): https://web.stanford.edu/~boyd/vmls/
