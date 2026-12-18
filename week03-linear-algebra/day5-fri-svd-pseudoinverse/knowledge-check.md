# Knowledge check · Week 3 · Friday · SVD, pseudoinverse, low-rank approximation

Take it **after** the concept, book notes and hands-on. Part A is the quick check. Part B is the post-learning analysis quiz.

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book notes + 30 min extra on Sunday.

## Part A — Quick check

**1. (Concept)** (a) In A = U Σ Vᵀ, what does each of the three factors do to a vector x when you compute Ax? (b) A 3 × 3 matrix has singular values 7, 2, 0. What does the 0 tell you?

**2. (Calculation)** D = diag(6, 2, 1) (a 3 × 3 diagonal matrix). (a) Write the best rank-1 approximation D₁. (b) Find the Frobenius error ‖D − D₁‖_F. (c) What fraction of the "energy" (sum of squared singular values) does D₁ keep?

**3. (Predict the output)**

```python
import numpy as np
A = np.arange(6).reshape(2, 3)
U, s, Vt = np.linalg.svd(A)
print(U.shape, s.shape, Vt.shape)
U2, s2, Vt2 = np.linalg.svd(A, full_matrices=False)
print(Vt2.shape)
print(np.linalg.matrix_rank(A))
```

## Part B — Post-learning analysis quiz

**4. (Pick the method)** Choose from *`np.linalg.solve`*, *`np.linalg.lstsq` / `pinv`*, *truncated SVD*, *`np.linalg.eigh`*. (a) Three shop bills, three items, a square, well-conditioned 3 × 3 system: find each item's price. (b) 9,568 rows of 4 sensor readings: find the linear-regression weights that predict power output. (c) Store 1,000 grayscale product photos in about 10 % of the space. (d) The eigenvalues of a symmetric 13 × 13 covariance matrix.

**5. (Real-life calculation)** A phone app stores a 1000 × 1000 grayscale photo (10⁶ numbers) as a rank-k SVD. (a) How many numbers does rank k need? (b) What is the largest k that fits in 10 % of the original space? (c) What percentage is actually used at that k?

**6. (From the book)** In the book's pseudoinverse example, A = [[3, 2, 2], [2, 3, −2]] and A A⁺ comes out as the 2 × 2 identity. Is A⁺A (3 × 3) also the identity? Why or why not, and what is it?

**7. (Interpret your hands-on)** On the grayscale China photo (427 × 640), rank 5 keeps 96.5 % of the energy, yet the picture is badly blurred; rank 50 keeps 98.9 % and still has 10.4 % relative error. Why does "96.5 % of the energy" look so bad?

**8. (What would go wrong if…)** …you computed a pseudoinverse and kept a tiny singular value instead of treating it as zero? Use B = [[1, 1], [1, 1 + 10⁻¹⁰]], whose singular values are about 2 and 5 × 10⁻¹¹, and right-hand side b = (2, 2 + 10⁻⁶).

<details>
<summary><b>Answers (open after you've tried all 8)</b></summary>

**1.** (a) Vᵀ **rotates** (or reflects) x into a new set of axes, Σ **stretches** each axis by its singular value (and changes the dimension from n to m), U **rotates** the result into the output space. (b) The matrix has rank 2: one direction gets squashed to zero, so the matrix is singular (det = 0), has no inverse, and its data really live on a 2-D plane.

**2.** (a) D₁ = diag(6, 0, 0): keep the largest singular value, drop the rest. (b) ‖D − D₁‖_F = √(2² + 1²) = √5 ≈ 2.236 (Eckart–Young: the error is the square root of the sum of the dropped σ²). (c) 6² / (6² + 2² + 1²) = 36 / 41 ≈ 87.8 %.

**3.**
```
(2, 2) (2,) (3, 3)
(2, 3)
2
```
The full SVD gives a square 3 × 3 Vᵀ; `full_matrices=False` keeps only the 2 rows that matter. `s` is always a 1-D vector of min(m, n) = 2 values. The rows (0, 1, 2) and (3, 4, 5) are not multiples of each other, so the rank is 2.

**4.** (a) `np.linalg.solve`: square, full rank, exact answer, fastest. (b) `np.linalg.lstsq` (or `pinv(X) @ y`): more equations than unknowns, so you want the least-squares fit; `inv` doesn't even accept a 9,568 × 4 matrix. (c) Truncated SVD: keep k singular values per image. (d) `np.linalg.eigh`: symmetric input, real sorted output (Thursday).

**5.** (a) k columns of U (1000 each) + k rows of Vᵀ (1000 each) + k singular values = k(1000 + 1000 + 1) = 2001k. (b) 2001k ≤ 100,000 → k ≤ 49.98 → **k = 49**. (k = 50 needs 100,050, just over.) (c) 49 × 2001 = 98,049 numbers = 9.8 %.

**6.** No. A⁺A is a 3 × 3 matrix of rank 2 (its diagonal is 0.556, 0.556, 0.889), so it can't be the 3 × 3 identity. It is a **projection**: it keeps the part of a 3-D vector that A can "see" (the row space) and deletes the part A sends to zero. A A⁺ = I₂ only because A has full **row** rank: its two rows are independent. A 2 × 3 matrix can never have full column rank 3.

**7.** The energy is dominated by σ₁ (83,312, against 15,367 for σ₂ and fast-shrinking values after that). σ₁ mostly captures the overall light-and-dark layout of the scene. Edges, texture and fine detail are spread thinly across hundreds of small singular values: each one carries little energy, but your eye is very sensitive to them. So "% energy kept" overstates visual quality. Look at the images, the relative error (18.7 % at rank 5) or PSNR (about 18 dB at rank 5, 23 dB at rank 50).

**8.** Σ⁺ would contain 1 / (5 × 10⁻¹¹) = 2 × 10¹⁰, so any tiny noise in b along that direction gets multiplied by 20 billion. Checked: with the tiny value kept, `pinv(B) @ b` gives about (−9,998, +10,000); cutting it (`np.linalg.pinv(B, rcond=1e-8)`) gives (1.0000003, 1.0000003). A change of 10⁻⁶ in the data swung the weights by 10,000. This is exactly what happens with two nearly identical sensor columns in regression: wild, opposite-sign weights. Fixes: cut small singular values (a relative tolerance), drop the duplicate column, or use ridge regression (Saturday).

</details>
