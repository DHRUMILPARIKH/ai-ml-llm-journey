# Book notes · Week 3 · Friday · SVD, pseudoinverse, low-rank approximation

You don't need to open the book. Each section is explained below in plain words, in the book's order, with every number re-checked in NumPy 2.5.3 / SciPy 1.18.1 / scikit-learn 1.9.1.

**Kneusel, *Math for Deep Learning*, Ch 6 "More Linear Algebra", printed pp 157–161 (PDF viewer pp 185–189).** For this book, PDF page = printed page + 28. The top of p 157 finishes the scikit-learn PCA example (Thursday). The chapter ends on p 161; Chapter 7 (differential calculus) starts next week.

**IITD M3** ("Mathematical Foundations for Machine Learning") lists SVD next to EVD (eigenvalue decomposition) and least squares under Linear Algebra. It does not name the pseudoinverse or low-rank approximation; today covers both because they are what SVD is used for.

## 1. Singular Value Decomposition: the definition (p 157)

**The idea.** Any real m × n matrix, square or not, can be written as a product of three special matrices (Equation 6.10):

A = U Σ Vᵀ

- **U** is m × m and **orthogonal** (its columns are perpendicular unit vectors, so UᵀU = I).
- **Σ** ("Sigma") is m × n and **rectangular diagonal**: only the entries Σ₁₁, Σ₂₂, … can be non-zero. The book's example is a 3 × 5 matrix with 1, 2, 3 on its diagonal and zeros everywhere else.
- **V** is n × n and orthogonal. You may see Vᵀ written V* (the conjugate transpose); for real numbers it is the same thing.

The diagonal entries of Σ are the **singular values** σ₁ ≥ σ₂ ≥ … ≥ 0. They are the square roots of the eigenvalues of AᵀA. The book skips the derivation and says that in deep learning you'll meet SVD mostly through the pseudoinverse.

**Analogy.** Any matrix acts on a vector in three moves: **turn** it (Vᵀ), **stretch** it along the axes (Σ), **turn** it again into the output space (U). Like a tailor who rotates the cloth to line it up with the grain, stretches it along the grain, then rotates it to fit the body.

**Why it matters for ML.** SVD works on **every** matrix: a data table (150 flowers × 4 features), an image, a weight matrix in a neural network. Eigendecomposition (Thursday) only works on square matrices and is only guaranteed to be nice for symmetric ones.

## 2. SVD in Action (pp 158–159)

**The idea.** The book decomposes A = [[3, 2, 2], [2, 3, −2]] (2 × 3) with `scipy.linalg.svd`, which returns `u`, the singular values `s` (a 1-D array, not the matrix Σ) and `vt` (Vᵀ, not V). It then checks three things: the singular values are square roots of the eigenvalues of AᵀA; U and V are orthogonal; and U Σ Vᵀ gives back A once you rebuild the 2 × 3 Σ from `s`.

**The book's example, checked by hand.** Work with AAᵀ (2 × 2, smaller than AᵀA):

- Row 1 · row 1 = 9 + 4 + 4 = 17; row 1 · row 2 = 6 + 6 − 4 = 8; row 2 · row 2 = 4 + 9 + 4 = 17. So AAᵀ = [[17, 8], [8, 17]].
- Eigenvalues: 17 + 8 = 25 and 17 − 8 = 9. Singular values: σ₁ = √25 = 5, σ₂ = √9 = 3 ✓ (book: `[5. 3.]`).
- AᵀA is 3 × 3 with eigenvalues 25, 9 and 0 ✓ (book: 25, 5.03e-15 ≈ 0, 9). The third is zero because a 2 × 3 matrix has rank at most 2.
- Check sums of squares: 9+4+4+4+9+4 = 34 = 25 + 9. The squared singular values always add up to the sum of all squared entries.

`u`, `s`, `vt` today match the book to every printed digit, apart from `vt[0, 2]`, a rounding-noise value (−6.48e-17 today vs −5.55e-17 in the book) that is zero in exact arithmetic. `u.T @ u` and `vt @ vt.T` are the identity up to ~1e-16 ✓. Rebuilding gives [[3, 2, 2], [2, 3, −2]] ✓, but as `float64`, not integers, which the book rightly flags.

**Analogy.** Checking `u.T @ u = I` is like checking a measuring tape against a steel rule: you're making sure the tool is true before you trust its readings.

**Why it matters for ML.** Two habits to keep: NumPy/SciPy return **s as a vector and Vᵀ, not V**; and a "zero" in floating point is something like 1e-15, so you need a tolerance.

## 3. Two Applications, part 1: SVD for PCA (pp 159–160)

**The idea.** Take the **centred** iris data X (150 × 4) from Listing 6-1. If X = U Σ Vᵀ, then:

- the rows of Vᵀ are the principal directions (the same as Thursday's eigenvectors of the covariance matrix, up to sign);
- the projected data (the "scores") are T = U Σ with only the first k columns kept, i.e. the first k columns of U multiplied by σ₁ … σₖ;
- the variance along PC i is σᵢ² / (n − 1).

The book builds the full 150 × 4 Σ in a loop, keeps its first two columns, and multiplies by the full 150 × 150 U.

**The book's example, checked.** Iris singular values: 25.100, 6.013, 3.414, 1.885. Squared and divided by 149: 4.228, 0.243, 0.078, 0.024, exactly Thursday's covariance eigenvalues ✓. The scores T match Thursday's eigenvector projection column for column, up to sign ✓.

**Analogy.** Thursday you found the main axes of the cloud by first summarising it (covariance) and then analysing the summary. Today you analyse the raw cloud directly. Same answer, one step fewer, and more accurate in floating point because you never square the numbers.

**Why it matters for ML.** This is how PCA is computed in practice for wide data and for big sparse data (`TruncatedSVD` for TF-IDF text, which is "latent semantic analysis"). The book says sklearn's PCA uses SVD under the hood; that is no longer always true (see errata).

## 4. Two Applications, part 2: the Moore–Penrose pseudoinverse (pp 160–161)

**The idea.** Only square, full-rank matrices have an inverse. The **pseudoinverse** A⁺ exists for every matrix and behaves like an inverse in the sense of Equation 6.11:

A A⁺ A = A

Recipe: take the SVD, A = U Σ Vᵀ. Build Σ⁺ by **transposing** Σ (so it is n × m) and replacing each non-zero singular value by its reciprocal, leaving zeros as zeros. Then

A⁺ = V Σ⁺ Uᵀ

**The book's example, checked.** Same A. Σ = [[5, 0, 0], [0, 3, 0]] → Σ⁺ = [[0.2, 0], [0, 0.3333], [0, 0]] ✓. A⁺ = [[0.1556, 0.0444], [0.0444, 0.1556], [0.2222, −0.2222]] ✓ (identical to `np.linalg.pinv(A)` and `scipy.linalg.pinv(A)`). A A⁺ A = A ✓. A A⁺ = I₂ ✓ (off-diagonals ~1e-16).

What the book doesn't say: A A⁺ = I here only because A has **full row rank** (2 independent rows). The other product, A⁺A, is a 3 × 3 matrix of rank 2, not the identity: its diagonal is 0.556, 0.556, 0.889. It is a **projection** onto the part of 3-D space that A can "see". Since AAᵀ is invertible, the same A⁺ also equals Aᵀ(AAᵀ)⁻¹ (checked).

**Analogy.** A one-way map: from a city to its postcode is easy; going back from a postcode gives you a whole area, not one house. The pseudoinverse picks the most "central" house (the smallest solution), and if there's no exact match at all, the closest one.

**Why it matters for ML.** `pinv(X) @ y` gives the **least-squares** weights of linear regression, even when X has more rows than columns or redundant columns. That is Saturday's lab on CCPP.

## 5. Chapter summary (p 161)

The book wraps up Chapters 5–6: square-matrix properties, eigenvalues and eigenvectors, norms and distances, PCA and SVD with two applications. Chapter 7 turns to differential calculus (Week 4).

## Errata and outdated code

| Page (printed / PDF) | What the book says | What is correct now |
| --- | --- | --- |
| 157 / 185 | In a rectangular diagonal matrix "the elements of what would be the diagonal are nonzero" | Only the **off-diagonal** entries must be zero; diagonal entries can be zero too (a rank-deficient matrix has zero singular values). |
| 157 / 185 | Singular values are "the square roots of the positive eigenvalues of AᵀA" | There are min(m, n) singular values: the square roots of the largest min(m, n) eigenvalues of AᵀA, **zeros included**. Only the non-zero ones count towards the rank. |
| 158 / 186 | `print(np.linalg.eig(a.T @ a)[0])` → `[2.5e+01 5.03e-15 9.0e+00]`; "eig returns a list" | NumPy 2.5.3 (checked): `[2.5e+01+0.j 5.03e-15+0.j 9.0e+00+0.j]` (complex128), and the result is a named tuple `EigResult`. For a symmetric matrix use `np.linalg.eigvalsh(a.T @ a)` → real, ascending: ~0, 9, 25. |
| 158 / 186 | "I interpret values below 10⁻⁹ to be zero" | A fixed cut-off depends on the units of A: multiply A by 10⁶ and the "zero" eigenvalue of AᵀA becomes about 0.008 (checked), far above 10⁻⁹. Use a **relative** tolerance: `np.linalg.matrix_rank` uses σ_max × max(m, n) × machine epsilon. |
| 159 / 187 | `u,s,vt = svd(ir)`, then build a 150 × 4 Σ in a loop and multiply by the full 150 × 150 U | Same result with no loop and a 150 × 4 U: `u, s, vt = np.linalg.svd(ir, full_matrices=False); T = u[:, :2] * s[:2]` (checked equal). On 1 million rows the full U would need 8 TB. |
| 159 / 187 | "The sklearn PCA class ... uses SVD under the hood" | Since scikit-learn 1.5, `svd_solver="auto"` picks `"covariance_eigh"` (eigendecomposition of the covariance matrix) for tall data: checked in 1.9.1, iris and Wine both use it. Wide data (e.g. 100 × 200) still uses full SVD. |
| 160 / 188 | U Σ gives "the exact same plot as the bottom part of Figure 6-2" | Same plot **up to the sign of each axis**: in a run today both SVD score columns came out flipped relative to `eigh`, and sklearn's PC2 differs again. Signs of singular vectors are arbitrary. |

**What today's brief adds beyond the book:** SVD as "rotate, stretch, rotate"; hand derivation of the book's singular values from AAᵀ; the Frobenius norm and "energy"; the rank-k truncated SVD and the Eckart–Young theorem (best rank-k approximation, error = √(sum of dropped σ²)); storage cost k(m + n + 1); image compression on a real photo; pseudoinverse as least squares and as the minimum-norm solution; why tiny singular values must be cut (a 10⁻⁶ change in the data turned weights of (1, 1) into ±10,000); A⁺A as a projection; and the link to LoRA (a 4096 × 4096 update with rank 8 needs 0.39 % of the parameters).
