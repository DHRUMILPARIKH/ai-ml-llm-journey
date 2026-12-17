# Book notes · Week 3 · Thursday · Eigenvalues/eigenvectors and PCA

You don't need to open the book. Each section is explained below in plain words, in the book's order, with every number re-checked in NumPy 2.5.3 / scikit-learn 1.9.1.

**Kneusel, *Math for Deep Learning*, Ch 6 "More Linear Algebra", printed pp 141–157 (PDF viewer pp 169–185).** For this book, PDF page = printed page + 28. The top of p 141 finishes "definiteness" (Wednesday). Pages 144–153 (norms, covariance, Mahalanobis, KL) were taught in full on **Tuesday**; they get a short recap here because PCA is built on the covariance matrix. The bottom of p 157 opens "Singular Value Decomposition", which is Friday's topic.

## 1. Eigenvectors and eigenvalues (p 141)

**The idea.** A square matrix sends an n-D vector to another n-D vector. Equation 6.4, Av = λv, picks out the special non-zero vectors that come back pointing the same way (or exactly the opposite way), just scaled by the number λ. "Eigen" is German for "own" or "characteristic". The book makes three small points: v must be non-zero but λ may be zero; the identity matrix keeps every vector, so all its eigenvalues are 1 and one eigenvalue can belong to many eigenvectors; and a rotation "has no eigenvectors" because it turns everything.

**The book's example, checked.** Identity: `np.linalg.eigh(np.eye(3))` gives 1, 1, 1 ✓. Rotation by θ = 0.5 rad: eigenvalues 0.878 ± 0.479i, i.e. no **real** eigenvectors (see errata: at θ = 180° every vector is an eigenvector).

**Analogy.** A rolling pin pushed left–right: dough on the left–right line only gets longer (eigenvector, λ > 1); a dot placed at an angle ends up at a new angle (not an eigenvector).

**Why it matters for ML.** Eigenvectors are the "natural axes" of a matrix. For a covariance matrix they are the directions of spread (PCA, below); for a Hessian they are the directions of steepest and flattest curvature of a loss (Week 4).

## 2. Finding eigenvalues and eigenvectors (pp 141–144)

**The idea.** Move λv to the left: (A − λI)v = 0 (Equation 6.5). A non-zero v can only be sent to zero if A − λI is singular, i.e. det(A − λI) = 0. For 2 × 2 that is (a − λ)(d − λ) − bc = 0, a quadratic. In general it is a degree-n polynomial (the **characteristic polynomial**), so an n × n matrix has at most n distinct eigenvalues. For a triangular or diagonal matrix the eigenvalues are simply the diagonal entries. Once you have each λ, substitute it back and solve for v; you only get a *relationship* between the components, because any multiple of an eigenvector is also one.

**The book's example, checked.** A = [[0, 1], [−2, −3]]: (−λ)(−3 − λ) + 2 = λ² + 3λ + 2 = (λ + 1)(λ + 2), so λ = −1, −2 ✓ (`np.poly(A)` gives the coefficients 1, 3, 2 ✓). λ = −1 gives v₀ = −v₁, eigenvector (1, −1); λ = −2 gives 2v₀ = −v₁, eigenvector (−1, 2) ✓. NumPy returns unit-length columns (0.7071, −0.7071) and (−0.4472, 0.8944), which are the book's vectors divided by √2 and √5 ✓. Bonus checks the book doesn't mention: trace = 0 + (−3) = −3 = (−1) + (−2), and det = 0·(−3) − 1·(−2) = 2 = (−1)(−2).

Today's NumPy prints these results differently from the book: `[-1.+0.j -2.+0.j]` and complex eigenvectors. See errata.

**Analogy.** Solving for v is like being told "the two openers scored in the ratio 2 : 1": you know the shape of the answer, not the exact runs. NumPy picks the version with length 1.

**Why it matters for ML.** You will rarely solve the polynomial by hand beyond 2 × 2, but the two facts trace = Σλ and det = Πλ are used constantly: total variance in PCA is the trace of the covariance matrix, and a zero eigenvalue means a singular matrix (Wednesday's redundant column).

## 3. Vector norms and distance metrics, recap (pp 144–146)

**The idea.** L1, L2 and L∞ norms and the distances built from them (Manhattan, Euclidean, Chebyshev); L2 and L1 penalties on weights as regularisers. **Full notes: Tuesday's book-notes**, including two typos found then (a missing "+" in the L2 formula; "L∞" should be written ‖x‖∞).

**Why it matters today.** PCA keeps the directions that preserve the most squared **L2** distance from the mean. Scaling one feature by 1000 multiplies its squared distances by a million, which is why units dominate unstandardised PCA.

## 4. Covariance matrices, recap (pp 146–148)

**The idea.** Equation 6.8: Σᵢⱼ = (1/(n − 1)) Σₖ (xₖᵢ − x̄ᵢ)(xₖⱼ − x̄ⱼ). Diagonal = variances; off-diagonal = covariances; always symmetric. `np.cov` needs `rowvar=False` for ML-style data (rows = samples), and `np.std` needs `ddof=1` to match its diagonal.

**The book's example, re-checked.** First five iris flowers, first row of Σ = (0.0430, 0.0365, −0.0025, 0.0000) ✓. Full notes: Tuesday.

**Why it matters today.** This matrix is step 2 of PCA. It is symmetric and positive semidefinite, so its eigenvalues are real and ≥ 0, and its eigenvectors are perpendicular: exactly what you want from a set of new axes.

## 5. Mahalanobis distance, recap (pp 148–151)

**The idea.** D_M = √((x − μ)ᵀ Σ⁻¹ (x − μ)): distance that accounts for spread and correlation. The book's nearest-centroid classifier on breast-cancer data scored about 0.96 vs 0.89 for Euclidean; re-run on Tuesday as 0.9618 vs 0.8931 ✓. Full notes and two errata (label names reversed; ill-conditioned Σ): Tuesday.

**Link to today.** Tuesday promised the "whitening" matrix W with Σ⁻¹ = WᵀW. With Σ = QΛQᵀ, take W = Λ^(−1/2) Qᵀ: rotate onto the principal axes, then divide each axis by its standard deviation √λᵢ. Mahalanobis distance is plain Euclidean distance in PCA coordinates scaled to unit variance.

## 6. Kullback–Leibler divergence, recap (pp 151–153)

**The idea.** D_KL(P‖Q) = Σ P log(P/Q), not symmetric, so not a true distance. The book's numbers (1.1826, 0.6218) are in nats although the printed formula uses log₂. Full notes: Tuesday and Week 2 Friday. Not used by PCA; the book simply finishes its distance tour here.

## 7. Principal Component Analysis: the idea (pp 153–155)

**The idea.** Think of each sample as a point in p-dimensional space: you get a cloud, more stretched in some directions than others. PCA finds the direction of greatest scatter (the first principal component), then the direction of greatest remaining scatter that is perpendicular to it, and so on. Figure 6-2 (top) shows the first two iris features as a tilted cloud with two arrows; the long arrow is PC1. The book's use cases: **dimensionality reduction** (if 2 of 100 components carry 95 % of the scatter, keep 2) and data augmentation for continuous features.

**The book's seven steps, in plain words.**
1. Subtract each feature's mean (centre the cloud on the origin).
2. Compute the covariance matrix of the centred data.
3. Find its eigenvalues and eigenvectors.
4. Sort them from biggest eigenvalue to smallest.
5. Optionally drop the weakest ones.
6. Stack the kept eigenvectors as the rows of a matrix W.
7. Multiply each centred sample by W: x′ = Wx. The results are the new "derived variables".

**Analogy.** Photographing a cricket bat for a catalogue: the side view (PC1) shows most of its shape, the face view (PC2) adds the width, the end view adds almost nothing.

**What the book doesn't say.** Step 1 is not optional, and step 7 must use the *centred* sample (the code does this; the step list doesn't say it). And the book never mentions **scaling**: iris is fine because all four features are in centimetres, but with mixed units (the Wine data in today's hands-on) you must standardise first, or PCA just finds the feature with the biggest numbers.

**Why it matters for ML.** PCA is the first unsupervised learning algorithm in this course: no labels, just structure. It is used for visualisation, compression, denoising, removing collinearity, and as a baseline every fancier embedding method is compared against.

## 8. PCA in code: Listing 6-1 and scikit-learn (pp 155–157)

**The idea.** The listing loads iris (150 × 4), centres it, computes `np.cov(ir, rowvar=False)` (4 × 4), calls `np.linalg.eig`, takes absolute values, sorts in decreasing order with `np.argsort(val)[::-1]`, prints the explained fractions, stacks the top two eigenvectors into a 2 × 4 matrix `w`, and projects each sample in a loop. The fraction explained by each component is its eigenvalue divided by the sum of all eigenvalues. Then the same in three lines with `sklearn.decomposition.PCA(n_components=2)`. The book closes with a fair warning: PCA can throw away the very feature that separates the classes, so experiment.

**The book's example, checked.** Fraction explained: 0.92461872, 0.05306648, 0.01710261, 0.00521218 ✓ exactly. The eigenvalues behind them are 4.228, 0.243, 0.078 and 0.024 (sum 4.572 = total variance). Two PCs keep 97.8 % ✓ ("nearly 98 percent"). scikit-learn's `explained_variance_ratio_` gives the same two numbers ✓, and its projected data match the listing's up to the **sign of each column** (in this run PC2 came out flipped). Signs are arbitrary; both are correct.

But the listing, run today, prints a `ComplexWarning` ("Casting complex values to real discards the imaginary part") because `np.linalg.eig` now returns complex arrays (see errata). The numbers are still right because the imaginary parts are all zero, but `np.linalg.eigh` is the correct tool for a covariance matrix, and the loop is one line: `d = ir @ w.T`.

**Analogy.** Doing the listing by hand vs calling `PCA` is like computing a bill with a calculator vs scanning it at the till: same answer, but you should know how the till works.

**Why it matters for ML.** In the hands-on you write the listing's steps yourself, then check with sklearn. Learn the sklearn pattern properly: `fit` learns the axes on training data, `transform` projects any data, and `fit_transform` does both on the same data.

## 9. Singular Value Decomposition, the opening (p 157)

**The idea.** Any m × n matrix (square or not) factors as A = UΣVᵀ (Equation 6.10): U is m × m orthogonal, Σ is m × n "rectangular diagonal", V is n × n orthogonal. The singular values on Σ's diagonal are the square roots of the non-zero eigenvalues of AᵀA. The book says you'll meet SVD mainly through the pseudoinverse. **Friday's topic**; one link to today: PCA can be computed by SVD of the centred data matrix instead of the eigendecomposition of its covariance, and that is what scikit-learn actually does.

## Errata and outdated code

| Page (printed / PDF) | What the book says | What is correct now |
| --- | --- | --- |
| 141 / 169 | A 2-D rotation matrix "has no eigenvectors" | No **real** eigenvectors unless θ = 0° or 180° (at 180°, R = −I and every vector is an eigenvector, λ = −1). For other θ the eigenvalues are complex: cos θ ± i sin θ (0.878 ± 0.479i for θ = 0.5). |
| 142 / 170 | "Equation 6.5 is the characteristic equation" | Equation 6.5 is (A − λI)v = 0, the eigen equation rearranged. The **characteristic equation** is det(A − λI) = 0. |
| 143 / 171 | `print(np.linalg.eig(a)[0])` → `[-1. -2.]`; eigenvectors printed as real | In NumPy 2.5.3 (checked): `[-1.+0.j -2.+0.j]`, and the eigenvector matrix is complex128, even when everything is real. Use `np.linalg.eigh` for symmetric matrices, or `.real` after checking `np.allclose(vals.imag, 0)`. |
| 143 / 171 | "The np.linalg.eig function returns a list" | It returns a named tuple, `EigResult(eigenvalues, eigenvectors)` (NumPy ≥ 2.0). Unpacking `val, vec = ...` and `[0]`/`[1]` still work; `.eigenvalues` / `.eigenvectors` are clearer. |
| 155 / 183 | Listing 6-1: `np.linalg.eig(cv)` then `np.abs(val)` on a covariance matrix | Raises `ComplexWarning` on `d[i,:] = np.dot(w, ir[i])` today (checked). For a symmetric covariance use `val, vec = np.linalg.eigh(cv)`: real, orthonormal, ascending order (reverse with `[::-1]`). The eigenvalues are ≥ 0, so `abs` only hides tiny rounding negatives. |
| 155 / 183 | Listing 6-1 projects row by row in a Python loop | Same result in one vectorised line: `d = ir @ w.T`. |
| 155 / 183 | Step 7: "x′ = Wx" | Apply it to the **mean-centred** x (the code does, the step list doesn't say so). |
| 153–156 / 181–184 | PCA steps with no mention of feature scaling | Fine for iris (all cm). With mixed units, standardise first: raw Wine PCA gives PC1 = 99.8 % "explained", with a loading of 0.9998 on proline; standardised, PC1 = 36.2 %. |
| 156–157 / 184–185 | `pca.fit(ir)` then `d = pca.fit_transform(ir)`; "uses fit to set up the transformation ... then apply the transform by calling fit_transform" | The first `fit` is wasted: `fit_transform` fits again. Use `d = pca.fit_transform(ir)`, or `pca.fit(train)` then `pca.transform(new_data)`. Column signs can differ from Listing 6-1 (PC2 is flipped in a run with sklearn 1.9.1); both are valid. |

**What today's brief adds beyond the book:** the spectral theorem (why symmetric matrices give real eigenvalues and perpendicular eigenvectors), trace = Σλ and det = Πλ, `eig` vs `eigh`, the need to standardise mixed units (shown on real Wine data), choosing k with cumulative explained variance and the scree plot, reconstruction error = sum of dropped eigenvalues, the Mahalanobis–PCA "whitening" link, the `ddof` mismatch between `StandardScaler` and `np.cov`, and when **not** to use PCA (curved structure, label-relevant low-variance directions, explainability, trees).
