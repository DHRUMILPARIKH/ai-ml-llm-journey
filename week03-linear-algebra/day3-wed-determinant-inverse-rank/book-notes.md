# Book notes · Week 3 · Wednesday · Determinant, inverse, rank, solving Ax = b

You don't need to open the book. Each section is explained below in plain words, in the book's order, with every number re-checked in NumPy 2.5.

**Kneusel, *Math for Deep Learning*, Ch 6 "More Linear Algebra", section "Square Matrices", printed pp 128–141 (PDF viewer pp 156–169).** For this book, PDF page = printed page + 28. The chapter opening on p 127 only lists the chapter's plan. The last third of p 141 starts "Eigenvectors and Eigenvalues", which is tomorrow's topic. Rank, solving Ax = b and the condition number are **not** in these pages; the README teaches them.

## 1. Why square matrices? (pp 128–129)

**The idea.** Multiplying a matrix by a vector moves a point to a new point. A 2 × 4 matrix sends a point in 4-D to a point in 2-D; a square n × n matrix sends n-D back to n-D, so you can apply it again and again, undo it, rotate with it. The book gives the 2-D rotation matrix R(θ) = [[cos θ, −sin θ], [sin θ, cos θ]] (Eq 6.1) and the three 3-D rotations about the x, y and z axes. It then shows the **affine transformation** y = Ax + b (a linear map plus a shift) and the trick of folding b into one bigger matrix by appending a 1 to every point: [x′, y′, 1] = [[a, b, i], [c, d, j], [0, 0, 1]] · [x, y, 1].

**The book's example, checked.** [[1, 2, 3, 4], [5, 6, 7, 8]] · (11, 12, 13, 14) = (130, 330) ✓. [[1, 2, 3], [4, 5, 6], [7, 8, 9]] · (11, 12, 13): the book prints (74, 182, **209**). The last entry is wrong: 7·11 + 8·12 + 9·13 = 77 + 96 + 117 = **290** (digits swapped; see errata).

**Analogy.** A rotation is turning a map on the table; the affine version is turning it and then sliding it across.

**Why it matters for ML.** The book's key point: one dense layer is an affine map, W·x + b, and the "bias trick" (append a constant 1 to the input, add b as an extra column of W) is exactly the column of 1s you add to the design matrix today. The non-linear activation between layers is what stops a stack of affine maps collapsing into one.

## 2. Transpose, trace and powers (pp 129–131)

**The idea.** The transpose flips a matrix across its main diagonal (aᵢⱼ → aⱼᵢ), so n × m becomes m × n; `a.T` in NumPy. The **trace** is the sum of the diagonal. It is linear, tr(A) = tr(Aᵀ), and tr(AB) = tr(BA). NumPy's `np.trace` and `np.diag` also work on non-square arrays. A **matrix power** Aⁿ means multiplying A by itself n times, which is not the same as raising each entry to a power.

**The book's example, checked.** [[1, 2], [3, 4]]² = [[7, 10], [15, 22]] (not [[1, 4], [9, 16]]) ✓. `matrix_power(a, 10)` = [[4783807, 6972050], [10458075, 15241882]] ✓. `np.trace([[1,2,3,4],[5,6,7,8]])` = 1 + 6 = 7 ✓.

**Analogy.** Aⁿ is like compounding: applying the same monthly growth rule n times. Squaring each entry would be a different rule entirely.

**Why it matters for ML.** The trace equals the sum of the eigenvalues (Thursday) and appears in matrix calculus (Week 4). Matrix powers describe Markov chains and the repeated multiplication in recurrent networks, where powers of a matrix either blow up or shrink to zero (exploding and vanishing gradients, Week 14).

## 3. Special square matrices: zeros, ones and data types (pp 131–132)

**The idea.** Zeros and ones matrices (`np.zeros`, `np.ones`); multiply the ones matrix by c for a constant matrix. The book's practical point: NumPy defaults to 64-bit floats, but most deep-learning models are happy with 32-bit floats (half the memory), and 16-bit floats are increasingly used.

**The book's example, checked.** `np.zeros((3,5))` ✓. `np.ones(3,3)` **fails** in every NumPy version: the second argument is the dtype, so you get `TypeError: Cannot interpret '3' as a data type`. Write `np.ones((3, 3))`.

**Analogy.** Choosing float32 over float64 is like choosing a 6-digit odometer instead of a 12-digit one: plenty for the job and half the space.

**Why it matters for ML.** Memory and speed. A 7-billion-parameter model is 28 GB in float32 and 14 GB in float16/bfloat16 (Weeks 15 and 22 cover quantisation). But today's lesson is the flip side: low precision makes ill-conditioning worse, because float32 has only about 7 digits to lose.

## 4. The identity matrix (pp 132–133)

**The idea.** I has 1s on the diagonal and 0s elsewhere, and AI = IA = A. `np.identity` and `np.eye` both create it (`identity` calls `eye` internally).

**The book's example, checked.** An integer matrix times `np.identity(2)` comes back as **float64**, because the identity defaults to floats. Confirmed in NumPy 2.5: int64 @ float64 → float64. The book's int64 default is now true on every platform (NumPy 2 changed Windows from int32 to int64).

**Analogy.** Multiplying by I is like a "no change" setting on a photo editor.

**Why it matters for ML.** I shows up whenever you "add a little to the diagonal": ridge regression solves (XᵀX + λI)w = Xᵀy (Week 7), and it is also the starting point of residual connections in deep nets (output = x + f(x)). Watch silent dtype changes: they cost memory and can break code that expects integers (e.g. indexing).

## 5. Triangular matrices (pp 133–134)

**The idea.** Upper triangular: zeros below the diagonal. Lower triangular: zeros above. Only the diagonal: a diagonal matrix. `np.triu` and `np.tril` keep the upper or lower part.

**The book's example, checked.** `np.triu(np.arange(16).reshape(4,4))` and `np.tril(...)` print as shown ✓.

**Analogy.** A tournament table where each team is only listed against teams below it in the ranking.

**Why it matters for ML.** Triangular systems are trivial to solve one unknown at a time (back-substitution), which is why solvers first factor A into triangular pieces (LU, Cholesky, QR). `np.tril` is also exactly how a GPT builds its **causal mask** so a token cannot look at future tokens (Week 17).

## 6. Determinants (pp 134–137)

**The idea.** The determinant maps a square matrix to one number. The book lists 8 properties: a zero row or column → det 0; two identical rows → det 0; triangular or diagonal → product of the diagonal; det(I) = 1; det(AB) = det(A)det(B); det(Aᵀ) = det(A); det(Aⁿ) = det(A)ⁿ. It then computes det by **recursion**, warming up with the factorial (n! = n·(n−1)!, base case 0! = 1), and defines the **minor** Aᵢⱼ (delete row i and column j) and the **cofactor** Cᵢⱼ. Eq 6.3 expands along the first row: det(A) = Σⱼ a₀ⱼ C₀ⱼ. For a 2 × 2 matrix this gives ad − bc. Finally it notes NumPy does not use the recursion: it factors A into a permutation, a lower triangular and an upper triangular matrix (LU) and multiplies the diagonals.

**The book's example, checked.**
- Minor A₁₁ of [[9, 8, 7], [6, 5, 4], [3, 2, 1]] with **zero-based** indices (delete the middle row and column) = [[9, 7], [3, 1]] ✓. (This matrix is itself singular: det 0, rank 2.)
- `np.linalg.det([[1,2],[3,4]])` → −2.0000000000000004 in NumPy 2.5 too ✓. The tiny error comes from the LU arithmetic, which is why you should never test `det == 0`.
- The cofactor sign. The book writes Cᵢⱼ = (−1)^(i+j+2) det(Aᵢⱼ) and says the "+2" is needed because it counts from 0. In fact (−1)^(i+j+2) = (−1)^(i+j) · (−1)² = (−1)^(i+j): adding 2 never changes the sign. The usual formula (−1)^(i+j) gives the same checkerboard (+ − + …) whether you count from 0 or from 1. The book's formula is not wrong, just unnecessary, and its explanation is misleading.

**Analogy.** The area scale factor of a photocopier (README Idea 1). Zero: the page was squashed flat.

**Why it matters for ML.** The book says the main use in deep learning is finding eigenvalues. That is true on paper (Thursday's characteristic equation), but real software never finds eigenvalues through determinants; it uses iterative methods such as the QR algorithm. Where you will genuinely meet determinants: log-likelihoods of multivariate Gaussians (`slogdet`), and normalising flows.

## 7. Inverses (pp 137–139)

**The idea.** For a number x ≠ 0 there is 1/x with x·(1/x) = 1. For a matrix, A⁻¹ satisfies AA⁻¹ = A⁻¹A = I, but many square matrices have none. The book's rules: det(A) = 0 → no inverse; det(A⁻¹) = 1/det(A); (A⁻¹)⁻¹ = A; (AB)⁻¹ = B⁻¹A⁻¹; a diagonal matrix inverts entry by entry. A matrix with no inverse is **singular**, otherwise **nonsingular**. Row operations and cofactors can compute an inverse by hand; in code use `np.linalg.inv`.

**The book's example, checked.** A = [[1, 2, 1], [2, 1, 2], [1, 2, 2]]: det = −3 and A⁻¹ = [[2/3, 2/3, −1], [2/3, −1/3, 0], [−1, 0, 1]], matching the printed decimals ✓. A @ A⁻¹ and A⁻¹ @ A both give I (to rounding) ✓.

**Analogy.** Unlocking a padlock with its key. A singular matrix is a lock that maps two different keys to the same position: there is no unique way back.

**Why it matters for ML.** The textbook formula for linear regression, w = (XᵀX)⁻¹Xᵀy, and Tuesday's Mahalanobis distance both contain an inverse. The book doesn't say the practical rule: in code, solve the system (`np.linalg.solve`) rather than forming the inverse, and check the condition number rather than the determinant.

## 8. Symmetric, orthogonal and unitary matrices (pp 139–140)

**The idea.** **Symmetric**: Aᵀ = A (mirror image across the diagonal); diagonal matrices are symmetric, and the inverse of a symmetric matrix is symmetric. **Orthogonal**: AAᵀ = AᵀA = I, so A⁻¹ = Aᵀ and det(A) = ±1 (rotations and reflections). **Unitary**: the complex-number version, U*U = I, where U* is the conjugate transpose (transpose and flip the sign of every imaginary part). A matrix equal to its conjugate transpose is **Hermitian**; a real symmetric matrix is Hermitian.

**The book's example, checked.**
- The 4 × 4 example [[1, 2, 3, 4], [2, 5, 6, 7], [3, 6, 8, 9], [4, 7, 9, 1]] is symmetric ✓, and its inverse is symmetric ✓ (det = 7).
- The conjugate transpose of [[1+3i, 2−3i], [3+2i, 3+2i]] is [[1−3i, 3−2i], [2+3i, 3−2i]] ✓. (That U only illustrates the operation; it is not itself unitary.)
- **Error:** the book says the product of two symmetric matrices commutes, AB = BA. That is false in general. A = [[1, 2], [2, 3]], B = [[0, 1], [1, 0]]: AB = [[2, 1], [3, 2]] but BA = [[2, 3], [1, 2]]. The correct statement: (AB)ᵀ = BA, so AB is symmetric **only if** A and B commute.

**Analogy.** A symmetric matrix is a distance table between cities (Mumbai→Pune = Pune→Mumbai). An orthogonal matrix is a rigid turn of a camera: lengths and angles don't change.

**Why it matters for ML.** Covariance matrices, XᵀX and Hessians are symmetric, which gives them real eigenvalues and orthogonal eigenvectors (Thursday's PCA relies on this). Orthogonal matrices are perfectly conditioned (κ = 1), which is why QR-based least squares is so stable and why orthogonal weight initialisation is used in RNNs.

## 9. Definiteness of a symmetric matrix (pp 140–141)

**The idea.** For a symmetric B, look at the single number xᵀBx for every non-zero x. Always > 0: **positive definite**. Always < 0: negative definite. ≥ 0 or ≤ 0: positive or negative **semidefinite**. Mixed signs: **indefinite**. A positive definite matrix has all eigenvalues positive, and so on.

**The book's example, checked.** The book gives definitions only. Check: [[2, 1], [1, 2]] has eigenvalues 1 and 3, so positive definite; [[1, 2], [2, 1]] has eigenvalues −1 and 3, so indefinite (x = (1, −1) gives xᵀBx = −2).

**Analogy.** A positive definite matrix describes a bowl: from the bottom, every direction goes up. Indefinite is a saddle (a horse saddle or a Pringle): up one way, down another.

**Why it matters for ML.** This links straight to today's hands-on. XᵀX is always positive **semi**definite, because xᵀ(XᵀX)x = ‖Xx‖² ≥ 0. It is positive **definite** exactly when X has full column rank, and that is when the least-squares bowl has one unique bottom. In Week 4 you will use the same test on Hessians to check whether a loss function is convex.

## 10. Eigenvectors and eigenvalues, the opening (p 141)

**The idea.** Av = λv: a vector that A only stretches or shrinks, without turning. The identity matrix keeps every vector, so all its eigenvalues are 1. Tomorrow covers this section properly.

**One correction to note now.** The book says a 2-D rotation matrix "has no eigenvectors". Precisely: it has no **real** eigenvectors unless θ is 0° or 180°. At 180°, R = −I and every vector is an eigenvector with λ = −1. For other angles the eigenvalues are complex, cos θ ± i sin θ (θ = 0.5 rad: 0.878 ± 0.479i in NumPy).

## Errata and outdated code

| Page (printed / PDF) | What the book says | What is correct now |
| --- | --- | --- |
| 128 / 156 | [[1,2,3],[4,5,6],[7,8,9]] · (11,12,13) = (74, 182, **209**) | (74, 182, **290**): 7·11 + 8·12 + 9·13 = 290. Checked in NumPy. |
| 132 / 160 | `np.ones(3,3)` | `TypeError: Cannot interpret '3' as a data type`. Use `np.ones((3, 3))`. |
| 136 / 164 | Cofactor needs exponent i + j + 2 "so the pattern … is correct" with zero-based indices | (−1)^(i+j+2) = (−1)^(i+j). The +2 changes nothing; the usual (−1)^(i+j) works with either indexing. |
| 134 / 162 | "The primary use of the determinant in deep learning is to compute the eigenvalues" | True only on paper. Libraries compute eigenvalues with iterative methods (QR algorithm, `np.linalg.eig`/`eigh`), never via det. In practice you meet `slogdet` in Gaussian log-likelihoods and normalising flows. |
| 138 / 166 | "invertable" | Spelling: **invertible**. |
| 138 / 166 | det(A) = 0 is the test for "no inverse" | Exact in theory; unreliable in floating point (det scales with units). Use `np.linalg.matrix_rank` and `np.linalg.cond`. A rank-deficient CCPP design gave det ≈ −1.3 × 10¹⁹. |
| 139 / 167 | "the product of two symmetric matrices is commutative: AB = BA" | **False** in general: [[1,2],[2,3]]·[[0,1],[1,0]] = [[2,1],[3,2]] ≠ [[2,3],[1,2]]. AB is symmetric only when A and B commute. |
| 141 / 169 | A 2-D rotation matrix "has no eigenvectors" | No **real** eigenvectors for θ ≠ 0°, 180°; it has complex ones (λ = cos θ ± i sin θ). At 180°, R = −I and every vector is an eigenvector. |

**What today's brief adds beyond the book:** rank and linear dependence, the three outcomes of Ax = b (one, none, infinitely many solutions), `solve` versus `inv`, the normal equations of linear regression on real CCPP data, the condition number and "digits lost", why κ(XᵀX) = κ(X)², why standardising features fixes conditioning, why the determinant is a poor singularity test, and the link from definiteness to "least squares has one best answer".
