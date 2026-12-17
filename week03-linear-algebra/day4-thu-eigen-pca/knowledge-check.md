# Knowledge check · Week 3 · Thursday · Eigenvalues/eigenvectors and PCA

Take it **after** the concept, book notes and hands-on. Part A is the quick check. Part B is the post-learning analysis quiz.

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book notes + 30 min extra on Sunday.

## Part A — Quick check

**1. (Concept)** In one or two sentences each: (a) what does it mean that v is an eigenvector of A with eigenvalue 0.5? (b) In PCA, what do the eigenvectors and the eigenvalues of the covariance matrix stand for?

**2. (Calculation)** A = [[4, 1], [2, 3]]. Find the characteristic polynomial, both eigenvalues, and an eigenvector for each. Check with trace and determinant.

**3. (Predict the output)**

```python
import numpy as np
S = np.array([[3., 1.], [1., 3.]])
vals, vecs = np.linalg.eigh(S)
print(vals)
print(vals / vals.sum())
print(np.allclose(S @ vecs, vecs * vals))
print(np.linalg.eig(S)[0].dtype)
```

## Part B — Post-learning analysis quiz

**4. (Pick the method)** Choose from: *PCA on standardised data*, *PCA on centred (unscaled) data*, *`np.linalg.eigh`*, *don't use PCA, keep the original features*. (a) 13 wine chemistry readings in mixed units (%, mg/L, absorbance), you want a 2-D map of the samples. (b) 8 × 8 digit images, 64 pixel intensities all on the same 0–16 scale, you want to compress them. (c) You only need the eigenvalues of a 500 × 500 covariance matrix. (d) A plant manager wants a model whose every input he can name and adjust ("raise the inlet temperature by 2 °C").

**5. (Real-life calculation)** Two JEE mock-test scores (Maths, Physics) have covariance C = [[16, 12], [12, 16]]. (a) Find both eigenvalues and the explained-variance ratio of PC1. (b) A student's centred scores are (+3, +1). Find her PC1 and PC2 scores. (c) Reconstruct her scores from PC1 only. What detail is lost?

**6. (From the book)** Run the book's Listing 6-1 today and you get a `ComplexWarning`. Why? What should you call instead, and what two things change about its output? Finally, why might your PC2 column have the opposite sign to scikit-learn's?

**7. (Interpret your hands-on)** On the **raw** Wine data, PC1 "explains" 99.8 % of the variance and its loading on proline is 0.9998. On the **standardised** data, PC1 explains 36.2 % and you need 10 components for 95 %. Which result describes the wines, and why are they so different?

**8. (What would go wrong if…)** …you skipped the centring step and took the top eigenvector of XᵀX/(n − 1) on raw iris data?

<details>
<summary><b>Answers (open after you've tried all 8)</b></summary>

**1.** (a) A leaves the direction of v unchanged and halves its length: Av = 0.5v. (b) Eigenvectors are the principal directions (new perpendicular axes, ordered by spread); each eigenvalue is the variance of the data along its eigenvector, so λᵢ / Σλ is the share of total variance it captures.

**2.** det(A − λI) = (4 − λ)(3 − λ) − 2 = λ² − 7λ + 10 = (λ − 5)(λ − 2). λ = **5**: A − 5I = [[−1, 1], [2, −2]] → v₀ = v₁, v = (1, 1). λ = **2**: A − 2I = [[2, 1], [2, 1]] → 2v₀ + v₁ = 0, v = (1, −2) (or (−1, 2)). Check: 5 + 2 = 7 = trace; 5 × 2 = 10 = 4·3 − 1·2 ✓. NumPy gives (0.7071, 0.7071) and (−0.4472, 0.8944), the same directions at length 1. Not symmetric, so the eigenvectors aren't perpendicular: (1, 1)·(1, −2) = −1.

**3.**
```
[2. 4.]
[0.33333333 0.66666667]
True
complex128
```
`eigh` sorts ascending (2 then 4: (3 − λ)² = 1). `vecs * vals` scales each column by its eigenvalue, so S·V = V·Λ holds. `eig` returns complex arrays in current NumPy even for a symmetric matrix.

**4.** (a) PCA on standardised data (mixed units). (b) PCA on centred data: same scale, and scaling would blow up near-constant border pixels. (c) `np.linalg.eigh` (or `eigvalsh`): symmetric, faster, real output. (d) Keep the original features: each PC is a blend of all inputs and can't be "adjusted" on the plant.

**5.** (a) (16 − λ)² = 144 → λ = 16 ± 12 → **28 and 4**. PC1 ratio = 28/32 = **87.5 %**. (b) PC1 = (1, 1)/√2 → (3 + 1)/√2 = **2.828**; PC2 = (1, −1)/√2 → (3 − 1)/√2 = **1.414**. (c) 2.828 × (0.707, 0.707) = **(2, 2)**. Lost: the (1, −1) part, i.e. "she is a bit stronger in Maths than Physics". Squared error 2.

**6.** `np.linalg.eig` handles general matrices, whose eigenvalues can be complex, so current NumPy returns complex128 arrays; writing them into the real array `d` discards the (zero) imaginary parts with a warning. Use `np.linalg.eigh(cv)`: output is real, and the eigenvalues come sorted **ascending** (reverse them). An eigenvector and its negative are the same axis, and different algorithms (scikit-learn uses SVD) can pick either sign; compare absolute values.

**7.** The standardised result. Proline is measured in the hundreds (SD ≈ 315) while most features have SD below 3, so proline alone is 99.77 % of the raw total variance; raw PCA just rediscovers "proline". After standardising, every feature has variance 1, PCA finds genuine shared patterns (PC1 mixes flavanoids, total phenols, OD280, proanthocyanins…), and the variance is spread out, so it takes 10 components for 95 %. Practical sign: a 5-NN classifier on the 2 standardised PCs scores about 0.97 (5-fold CV) vs about 0.69 on the 2 raw PCs.

**8.** The top eigenvector would point (almost) at the **mean** of the data, not along its spread: on iris its cosine with the mean vector is 0.9994, and it "explains" 96.5 % of the uncentred sum of squares. The true centred PC1 is a different direction (cosine 0.74 with it). You'd be summarising "where the cloud sits" instead of "how it is shaped".

</details>
