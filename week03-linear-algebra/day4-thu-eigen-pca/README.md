# Week 3 · Thursday · Eigenvalues/eigenvectors and PCA

**Phase 1 · Maths** · 90 min · Reading: Kneusel, *Math for Deep Learning*, Ch 6 "More Linear Algebra", sections "Eigenvectors and Eigenvalues" and "Principal Component Analysis", printed pp 141–157 (PDF viewer pp 169–185), explained in [book-notes.md](book-notes.md) · BITS Course 2 (PCA) · Hands-on: [exercise.ipynb](exercise.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week03-linear-algebra/day4-thu-eigen-pca/exercise.ipynb) · Check: [knowledge-check.md](knowledge-check.md)

> "Perfection is achieved, not when there is nothing more to add, but when there is nothing left to take away." — Antoine de Saint-Exupéry (*Wind, Sand and Stars*, 1939)

## Why this day matters

Real datasets have many columns that say almost the same thing. Thirteen chemistry readings of a wine, thirty sensor tags on one machine, 784 pixels of a handwritten digit: most of that is overlap. **Principal Component Analysis (PCA)** finds a few new "summary directions" that keep most of the information and drop the overlap. The maths under PCA is the **eigenvector**: a direction a matrix only stretches, never turns. Today you learn both, build PCA by hand on the Wine dataset, and check it against scikit-learn.

## Start here: words you need today

| Term | Plain meaning |
| --- | --- |
| Eigenvector v | A non-zero direction that a square matrix A only stretches or shrinks (or flips), without turning: Av = λv. |
| Eigenvalue λ | The stretch factor for that direction. λ = 3: three times longer. λ = 0.5: half as long. λ = −1: flipped. λ = 0: squashed to nothing. |
| Characteristic polynomial | det(A − λI), a polynomial in λ. Its roots are the eigenvalues. Setting it to 0 is the **characteristic equation**. |
| Spectrum | The set of eigenvalues of a matrix. |
| Symmetric matrix | Aᵀ = A. Covariance matrices are symmetric (Tuesday, Wednesday). |
| Orthonormal | Vectors that are at right angles to each other (dot product 0) and have length 1. |
| Eigendecomposition | Writing A = VΛV⁻¹, with eigenvectors as the columns of V and eigenvalues on the diagonal of Λ. For a symmetric matrix this becomes A = QΛQᵀ with Q orthonormal. |
| Mean-centring | Subtracting each column's mean so every feature has mean 0. |
| Standardising (z-scores) | Centring and then dividing each column by its standard deviation, so every feature has SD 1 and no units. |
| Principal component (PC) | A new axis: an eigenvector of the covariance matrix. PC1 points where the data spreads most; PC2 is the next-most spread direction at right angles to PC1; and so on. |
| Loadings | The entries of a PC's eigenvector: how much each original feature contributes to that PC. |
| Scores | The coordinates of each sample on the new axes (the projected data). |
| Explained variance ratio | λᵢ / (λ₁ + … + λₚ): the share of the total spread captured by PC i. |
| Scree plot | Eigenvalues (or explained ratios) plotted in decreasing order; you look for the "elbow". |
| Dimensionality reduction | Replacing p features with k < p new ones while losing as little as possible. |

## Idea 1 — Eigenvectors: "the directions a matrix doesn't turn"

**Real life.** A roti being rolled with a rolling pin pushed only left–right. Dough along the left–right line just gets longer; dough along the up–down line barely changes; a dot placed diagonally ends up somewhere else at a new angle. The left–right and up–down lines are the *eigen-directions* of that rolling; how much each one stretches is its *eigenvalue*.

**Core equations (plain text).**

```
A v = λ v                     (v ≠ 0)
(A − λI) v = 0               rearranged
det(A − λI) = 0              characteristic equation: its roots are the λ's
2 × 2:  det([[a − λ, b], [c, d − λ]]) = λ² − (a + d)λ + (ad − bc)
Always: sum of eigenvalues = trace(A)    product of eigenvalues = det(A)
```

**Worked calculation 1 (symmetric).** A = [[2, 1], [1, 2]].
1. Characteristic polynomial: (2 − λ)(2 − λ) − 1·1 = λ² − 4λ + 3 = (λ − 3)(λ − 1). Eigenvalues **3 and 1**.
2. λ = 3: A − 3I = [[−1, 1], [1, −1]], so −v₀ + v₁ = 0, i.e. v₀ = v₁. Eigenvector (1, 1).
3. λ = 1: A − I = [[1, 1], [1, 1]], so v₀ = −v₁. Eigenvector (1, −1).
4. Check by multiplying: A(1, 1) = (3, 3) = 3·(1, 1) ✓. A(1, −1) = (1, −1) = 1·(1, −1) ✓. But A(1, 0) = (2, 1): it turned, so (1, 0) is not an eigenvector.
5. Check the shortcuts: 3 + 1 = 4 = trace ✓; 3 × 1 = 3 = det = 2·2 − 1·1 ✓.
6. The two eigenvectors are at right angles: (1, 1)·(1, −1) = 0. That always happens for symmetric matrices.

**Worked calculation 2 (the book's, not symmetric).** A = [[0, 1], [−2, −3]]: det(A − λI) = (−λ)(−3 − λ) + 2 = λ² + 3λ + 2 = (λ + 1)(λ + 2). Eigenvalues −1 and −2, eigenvectors (1, −1) and (−1, 2). Here the eigenvectors are **not** perpendicular: (1, −1)·(−1, 2) = −3.

**Scaling freedom.** If v is an eigenvector, so is 5v or −v. Libraries return length-1 vectors, and the **sign is arbitrary**: NumPy may give (0.707, −0.707) where you wrote (−1, 1). Both are right.

**Why use it.** Anything that repeats a linear step: Markov chains (the long-run state is the eigenvector with λ = 1; Google's original PageRank is exactly this), vibration modes of a bridge or a motor shaft, stability of a control loop (all |λ| < 1 means a repeated update dies out), the curvature of a loss surface (Hessian eigenvalues, Week 4), spectral clustering (Week 9) and, today, PCA.

**Not for.** Non-square matrices (use SVD, Friday). And don't find eigenvalues of big matrices through the characteristic polynomial: polynomial roots are numerically fragile. Libraries use the iterative QR algorithm.

## Idea 2 — Symmetric matrices are the friendly case (spectral theorem)

**Real life.** A trampoline: push down anywhere and it springs back along a few natural "modes" that are at right angles to each other. Symmetric matrices behave like that.

**Core equation.** For a real symmetric A: A = Q Λ Qᵀ, where
- all eigenvalues are **real**,
- the eigenvectors can be chosen **orthonormal** (QᵀQ = I),
- and for a covariance matrix (positive semidefinite, Wednesday) all eigenvalues are **≥ 0**.

**Worked calculation.** For A = [[2, 1], [1, 2]]: Q = [[0.707, 0.707], [0.707, −0.707]] (columns (1, 1)/√2 and (1, −1)/√2), Λ = diag(3, 1). Multiply Q·Λ·Qᵀ and you get back [[2, 1], [1, 2]].

**Why use it.** This is why PCA works: the covariance matrix is symmetric, so its eigenvectors form a clean set of perpendicular new axes, and its eigenvalues are real, non-negative "amounts of spread".

**In code.** Use `np.linalg.eigh` (h for Hermitian = symmetric) for symmetric matrices. It is faster, returns **real** arrays, guarantees orthonormal eigenvectors and sorts eigenvalues in **ascending** order. `np.linalg.eig` is for general square matrices; in current NumPy (checked in 2.5.3) it returns complex arrays even when every eigenvalue is real.

**Not for.** Non-symmetric matrices: `eigh` silently reads only one triangle and gives wrong answers. Check `np.allclose(A, A.T)` first.

## Idea 3 — PCA: "turn the camera to the most informative angle"

**Real life.** You are photographing a cricket bat for an online shop. From the end, it is a small rectangle; from the side, you see its full length and shape. PCA picks the camera angle that shows the **most spread**, then the next best angle at right angles to it, and so on. If two photos already show 95 % of the bat, you can skip the rest.

**Core equations.**

```
1. Centre:          Xc = X − mean(X)              (each column mean 0)
   (Standardise if features have different units: Z = Xc / sd)
2. Covariance:      C = Xcᵀ Xc / (n − 1)          (p × p, symmetric)
3. Eigen:           C = Q Λ Qᵀ, sort λ₁ ≥ λ₂ ≥ … ≥ λₚ ≥ 0
4. Keep k columns:  Wk = first k columns of Q     (p × k, the loadings)
5. Project:         T = Xc Wk                     (n × k, the scores)
6. Explained ratio: rᵢ = λᵢ / Σλ                  (Σλ = trace(C) = total variance)
7. Reconstruct:     X̂c = T Wkᵀ ;  mean squared error per sample = λ_(k+1) + … + λₚ
```

**Worked calculation (by hand).** A class's two mock-test scores, Maths and Physics, have covariance C = [[25, 20], [20, 25]] (each SD = 5 marks, correlation 0.8).
1. Eigenvalues: (25 − λ)² − 400 = 0 → 25 − λ = ±20 → **λ₁ = 45, λ₂ = 5**. Check: 45 + 5 = 50 = trace ✓.
2. Eigenvectors: λ = 45 gives (1, 1)/√2 = (0.707, 0.707): "overall ability". λ = 5 gives (1, −1)/√2: "Maths-minus-Physics strength".
3. Explained ratio: PC1 = 45/50 = **90 %**, PC2 = 10 %.
4. A student who is +4 above average in Maths and +2 in Physics (centred scores (4, 2)): PC1 score = (4·1 + 2·1)/√2 = 6/√2 = **4.243**; PC2 score = (4 − 2)/√2 = **1.414**.
5. Keep only PC1 and reconstruct: 4.243 × (0.707, 0.707) = **(3, 3)**. The error is (4, 2) − (3, 3) = (1, −1), squared length 2. One number (overall ability) summarises two scores and loses only the "slightly better at Maths" detail.

**Why use it.**
- **Visualise** many features in 2-D (today: 13 wine chemistry features → one scatter plot where the three cultivars separate).
- **Compress / speed up** models with many correlated inputs (sensor tags that move together, pixels).
- **Denoise**: the small components are often mostly noise.
- **Remove collinearity** before linear regression (principal component regression): PCs are uncorrelated by construction, which fixes the redundant-feature problem from Wednesday.
- **Anomaly detection** on sensor data: a reading with a big reconstruction error doesn't fit the normal "shape" of the process.
- Under the hood of **LoRA** and model compression: "most of the action lives in a few directions" (Friday, Week 20).

**Not for.**
- **Features in different units without standardising.** Today's hands-on: raw Wine PCA says PC1 explains 99.8 % of the variance. That is not insight; it is proline (measured in the hundreds) drowning out everything else.
- **Curved structure.** PCA finds flat directions only. For a 2-D picture of clusters that lie on curved surfaces (MNIST digits), t-SNE or UMAP show more (Week 9).
- **When the label lives in a low-variance direction.** PCA ignores labels. If the classes differ along a direction with little spread, PCA may throw it away; LDA (supervised) keeps it.
- **When you must explain each original feature.** A PC is a blend of all features, harder to explain to a plant manager than "temperature".
- **Tree models** (random forests, gradient boosting) usually don't need it.

**When to use it.** Use PCA when you have many correlated numeric features and want fewer, uncorrelated ones for plotting, speed or denoising; if the classes differ along a low-variance direction, or the structure is curved, a supervised method (LDA) or a non-linear map (t-SNE/UMAP) is the better choice.

## Idea 4 — How many components? Explained variance and the scree plot

**Real life.** Packing for a trip: the first few items (phone, wallet, clothes) cover most of your needs; each extra item adds less. You stop when the next item isn't worth the space.

**Core rule.** Cumulative explained ratio Σᵢ≤ₖ rᵢ. Common choices: the smallest k reaching 90 % or 95 %; the "elbow" of the scree plot; eigenvalue > 1 on standardised data (Kaiser rule, a rough guide); or simply k = 2 for a picture.

**Worked calculation (Wine, standardised).** The 13 eigenvalues sum to 13 (trace of a correlation matrix = number of features). The first three are 4.706, 2.497 and 1.446, so r = 36.2 %, 19.2 %, 11.1 %; cumulative 36.2 %, 55.4 %, 66.5 %. You need **8 PCs for 90 %** and **10 for 95 %**. Three eigenvalues exceed 1 (4.706, 2.497, 1.446; the 4th is 0.919), so the Kaiser rule keeps 3.

**Why use it.** It turns "how much did I throw away?" into one number, and the reconstruction error is exactly the sum of the dropped eigenvalues.

**Not for.** Deciding k for a downstream model on its own: the k that gives the best test accuracy is found by cross-validation (Week 6), not by a variance threshold.

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| Eigenvalues of a covariance / correlation / any symmetric matrix | `np.linalg.eigh` (or `eigvalsh` for values only) | "the matrix equals its transpose" |
| Eigenvalues of a general square matrix (Markov chain, dynamics) | `np.linalg.eig` (expect complex output) | "a transition table where rows ≠ columns" |
| Reduce many correlated numeric features, same units | PCA on centred data | pixels, spectra, the same sensor at many points |
| Reduce features with different units | PCA on standardised data (correlation-matrix PCA) | °C, bar, %, ppm side by side |
| Pretty 2-D picture of curved clusters | t-SNE / UMAP (Week 9) | "the groups look like curled ribbons" |
| Separate known classes as well as possible | LDA (supervised) | "I have labels and want the axis that splits them" |
| Low-rank approximation of any (non-square) matrix | SVD (Friday) | image compression, recommender tables |

## Common mistakes

- **Forgetting to centre.** Without centring, the first "component" mostly points at the mean of the data, not along its spread. On iris, the top eigenvector of XᵀX is 0.9994 aligned with the mean vector.
- **Not standardising mixed units** (raw Wine: 99.8 % "explained" by proline).
- **Using `eig` on a symmetric matrix** and getting complex arrays and unsorted eigenvalues; with `eigh` remember the order is ascending, so reverse it.
- **Rows vs columns of the eigenvector matrix.** Eigenvectors are the **columns** of `vecs`; `vecs[0]` is a row and is wrong.
- **Comparing signs.** A PC and its negative are the same axis. Compare with sklearn using absolute values or by aligning signs.
- **`ddof` mismatch.** `StandardScaler` divides by n (ddof = 0); `np.std(..., ddof=1)` and `np.cov` use n − 1. The explained ratios agree; the eigenvalues differ by n/(n − 1) (on Wine, 4.7324 vs 4.7059).
- **Fitting PCA on all data before a train/test split.** The test set then leaks into the axes. Fit on train, `transform` the test (Week 6).
- **Reading loadings as causes.** A big loading says a feature moves with that PC, not that it drives it.

## Free references

- 3Blue1Brown, *Eigenvectors and eigenvalues* (Essence of Linear Algebra, chapter 14): https://www.3blue1brown.com/lessons/eigenvalues
- scikit-learn user guide, PCA: https://scikit-learn.org/stable/modules/decomposition.html#pca
- NumPy `linalg.eigh`: https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html
- Jonathon Shlens, *A Tutorial on Principal Component Analysis* (arXiv:1404.1100): https://arxiv.org/abs/1404.1100
- Wine dataset (UCI, also `sklearn.datasets.load_wine`): https://archive.ics.uci.edu/dataset/109/wine
