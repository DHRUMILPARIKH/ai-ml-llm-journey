# Week 3 · Friday · SVD, pseudoinverse, low-rank approximation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week03-linear-algebra/day5-fri-svd-pseudoinverse/exercise.ipynb)

**Reading:** Kneusel, *Math for Deep Learning*, Ch 6, printed pp 157–161 (PDF viewer pp 185–189), explained in [book-notes.md](book-notes.md). IITD M3 (Mathematical Foundations: SVD, EVD, least squares).
**Hands-on:** compress a real photo with SVD at ranks 5 / 20 / 50, then use the pseudoinverse for least squares and count LoRA parameters. [exercise.ipynb](exercise.ipynb)
**Check:** [knowledge-check.md](knowledge-check.md)

---

## 1. Start here: words you need today

| Term | Plain meaning |
| --- | --- |
| **Orthogonal matrix** | A square matrix whose columns are perpendicular unit vectors. QᵀQ = I, so Qᵀ is its inverse. It only rotates or reflects: lengths and angles don't change. (Met on Wednesday/Thursday.) |
| **Rectangular diagonal matrix** | An m × n matrix whose only possibly non-zero entries sit at positions (1,1), (2,2), …, up to min(m, n). |
| **Singular values** σ₁ ≥ σ₂ ≥ … ≥ 0 | How much a matrix stretches space along its main directions. There are min(m, n) of them. |
| **Left / right singular vectors** | Columns of U (output directions) and columns of V (input directions). |
| **Rank** | Number of independent directions = number of non-zero singular values. (Wednesday.) |
| **Outer product** u vᵀ | Column times row = a full matrix with rank 1. (Monday.) |
| **Frobenius norm** ‖A‖_F | √(sum of squares of all entries). The L2 norm of the matrix flattened into one long vector. ‖A‖²_F = σ₁² + σ₂² + … |
| **Energy** kept by rank k | (σ₁² + … + σₖ²) / (σ₁² + … + σᵣ²): the share of ‖A‖²_F a rank-k approximation keeps. |
| **Low-rank approximation** | Replacing A by a matrix of small rank k that is as close as possible to A. |
| **Pseudoinverse** A⁺ | The "best possible inverse" of any matrix, square or not, singular or not. |
| **Least squares** | Choosing weights w that make ‖Xw − y‖² as small as possible. (Wednesday, via the normal equations.) |

## 2. SVD: rotate, stretch, rotate

**Everyday example.** A photocopier set to "fit A4 onto A5, landscape": it turns the page (rotation), shrinks it differently along width and height (stretch), and turns it again to feed the tray (rotation). Every linear map, whatever its shape, is exactly this.

**Equation.** A (m × n) = U (m × m) · Σ (m × n) · Vᵀ (n × n), with U, V orthogonal and Σ rectangular diagonal.

Equivalent "sum of layers" form (the one to remember for compression):

A = σ₁ u₁v₁ᵀ + σ₂ u₂v₂ᵀ + … + σᵣ uᵣvᵣᵀ   (r = rank)

Each term is a rank-1 "layer" (an outer product) and the layers are sorted from most to least important.

**Where σ comes from.** AᵀA = V Σᵀ Σ Vᵀ, so the columns of V are eigenvectors of AᵀA and σᵢ² are its eigenvalues. Likewise AAᵀ = U Σ Σᵀ Uᵀ. And uᵢ = A vᵢ / σᵢ.

**Worked example (the book's matrix).** A = [[3, 2, 2], [2, 3, −2]].

1. AAᵀ = [[17, 8], [8, 17]] (row dot products: 9+4+4, 6+6−4, 4+9+4).
2. For a matrix [[a, b], [b, a]] the eigenvalues are a ± b: 25 and 9. So σ₁ = 5, σ₂ = 3.
3. Eigenvectors of AAᵀ: u₁ = (1, 1)/√2 (for 25), u₂ = (1, −1)/√2 (for 9).
4. v₁ = Aᵀu₁ / σ₁ = (5, 5, 0)/√2 / 5 = (1, 1, 0)/√2.
   v₂ = Aᵀu₂ / σ₂ = (1, −1, 4)/√2 / 3 = (1, −1, 4)/(3√2). Length check: (1 + 1 + 16)/18 = 1 ✓.
5. Best rank-1 approximation: A₁ = 5 u₁v₁ᵀ = 5 × ½ × [[1, 1, 0], [1, 1, 0]] = [[2.5, 2.5, 0], [2.5, 2.5, 0]].
6. Error: A − A₁ = [[0.5, −0.5, 2], [−0.5, 0.5, −2]]; squares add to 0.25+0.25+4+0.25+0.25+4 = 9, so ‖A − A₁‖_F = 3 = σ₂ ✓.
7. ‖A‖²_F = 34 = 25 + 9; rank 1 keeps 25/34 = 73.5 % of the energy.

NumPy may return u₁ = (−0.707, −0.707) and v₁ with a minus sign too: flipping the sign of both uᵢ and vᵢ gives the same product.

**Why use it.** Works on any matrix; numerically stable; gives rank, PCA, least squares, compression and conditioning from one computation. Condition number (Wednesday) = σ_max / σ_min.

**Not for.** Very large matrices when you need all of it (cost grows like m·n·min(m, n)). Use truncated or randomized SVD (`sklearn.utils.extmath.randomized_svd`, `TruncatedSVD`, `scipy.sparse.linalg.svds`) when you only need the top k.

## 3. Low-rank approximation (Eckart–Young)

**Everyday example.** A shop's sales table: 500 products × 365 days. Most of the pattern is "weekend high, weekday low" × "how popular is this product". That is one row pattern times one column pattern, a rank-1 matrix. A few more layers capture festivals and seasons. The rest is noise.

**Theorem (Eckart–Young–Mirsky).** Keep the top k layers: Aₖ = Σᵢ₌₁ᵏ σᵢ uᵢvᵢᵀ. No other rank-k matrix is closer to A, and the error is

‖A − Aₖ‖_F = √(σₖ₊₁² + … + σᵣ²)

**Storage.** Rank k of an m × n matrix needs k(m + n + 1) numbers instead of m·n. For the 427 × 640 photo in the hands-on:

| k | Numbers stored | % of original | Relative error | Energy kept | PSNR |
| --- | --- | --- | --- | --- | --- |
| 5 | 5,340 | 1.95 % | 18.7 % | 96.5 % | 18.3 dB |
| 20 | 21,360 | 7.82 % | 13.9 % | 98.1 % | 20.9 dB |
| 50 | 53,400 | 19.5 % | 10.4 % | 98.9 % | 23.3 dB |

(Grayscale `china.jpg` from `sklearn.datasets.load_sample_image`, luminance weights 0.299/0.587/0.114. Relative error = ‖A − Aₖ‖_F / ‖A‖_F.)

**Why use it.** Denoising, compression, recommender systems (users × movies is roughly low rank, Week 11), latent semantic analysis on text, and fast approximate layers in neural networks.

**The LoRA link.** Fine-tuning a 4096 × 4096 weight matrix W directly means learning 16,777,216 numbers. LoRA freezes W and learns an update ΔW = B A with B (4096 × r) and A (r × 4096). For r = 8 that is 8 × (4096 + 4096) = 65,536 numbers, 0.39 %. LoRA does not compute an SVD: it learns B and A by gradient descent. SVD is the reason we believe it can work: if fine-tuning changes only a few "directions", a rank-8 update captures most of it. (Week 20 in depth.)

**Not for.** Images or data with sharp, scattered detail (text in a photo, sparse spikes): their singular values decay slowly, so low rank blurs the very thing you want. JPEG (local cosine transforms) beats SVD for real photo compression.

## 4. The Moore–Penrose pseudoinverse

**Everyday example.** You measured an auto-rickshaw fare three times: 1 km → ₹2, 2 km → ₹3, 3 km → ₹5 (in units of ₹10, say). Three equations, two unknowns (base fare b, rate per km r): b + r = 2, b + 2r = 3, b + 3r = 5. No exact solution. The pseudoinverse gives the best compromise.

**Equation.** A⁺ = V Σ⁺ Uᵀ, where Σ⁺ is Σ transposed with every non-zero σᵢ replaced by 1/σᵢ. Properties: A A⁺ A = A, A⁺ A A⁺ = A⁺, and A A⁺ and A⁺ A are symmetric (the four Penrose conditions).

**What w = A⁺ y means.**
- More equations than unknowns (tall A): w is the **least-squares** solution, minimising ‖Aw − y‖. If A has full column rank, A⁺ = (AᵀA)⁻¹Aᵀ: Wednesday's normal equations.
- Fewer equations than unknowns (wide A): among infinitely many exact solutions, w is the one with the **smallest length** ‖w‖. If A has full row rank, A⁺ = Aᵀ(AAᵀ)⁻¹.
- Square and invertible: A⁺ = A⁻¹.

**Worked example (fare).** X = [[1, 1], [1, 2], [1, 3]], y = (2, 3, 5).
1. XᵀX = [[3, 6], [6, 14]], Xᵀy = (10, 23).
2. det = 3·14 − 6·6 = 6; (XᵀX)⁻¹ = (1/6)[[14, −6], [−6, 3]].
3. w = (1/6)(14·10 − 6·23, −6·10 + 3·23) = (1/6)(2, 9) = (0.333, 1.5).
4. Fitted fares 1.833, 3.333, 4.833; residuals +0.167, −0.333, +0.167 (they add to 0, as least squares always gives with an intercept).
`np.linalg.pinv(X) @ y` and `np.linalg.lstsq(X, y)` both give (0.3333, 1.5) ✓.

**Minimum-norm example.** One equation x₁ + x₂ = 2: `pinv([[1, 1]]) @ [2]` = (1, 1), the shortest of all solutions (0, 2), (2, 0), (5, −3), …

**Why use it.** Linear regression in closed form; solving any linear system safely; the analysis of linear layers; "minimum-norm" solutions explain why over-parameterised models still generalise in some settings.

**Not for.** Big regression problems: forming A⁺ explicitly is wasteful; call `np.linalg.lstsq` or `scipy.linalg.lstsq`, or use iterative solvers / gradient descent. And with nearly dependent columns, use a cut-off or ridge regression, because 1/σ for a tiny σ explodes (see knowledge check Q8: a 10⁻⁶ change in data gave weights of ±10,000).

## 5. Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| Square system, full rank, exact answer? | `np.linalg.solve` | 3 bills, 3 unknown prices |
| More equations than unknowns, want best fit? | `np.linalg.lstsq` (or `pinv`) | Many fare readings, 2 unknowns |
| Fewer equations than unknowns, want the simplest answer? | `pinv` (minimum norm) | One total, many contributors |
| Compress / denoise a matrix? | truncated SVD (`svd`, keep k) | Photo, sales table |
| Only the top k of a huge or sparse matrix? | `TruncatedSVD`, `randomized_svd`, `svds` | TF-IDF of millions of documents |
| Symmetric matrix (covariance), need eigenvalues? | `np.linalg.eigh` | PCA on a feature table |
| How fragile is my system? | condition number σ_max/σ_min (`np.linalg.cond`) | Two nearly identical sensors |

**When to use it.** SVD/truncated SVD: use it when you need the dominant structure of any matrix (compression, PCA on wide or sparse data, recommenders). When data have curved structure or you need features a person can name, a simpler choice (feature selection, or keeping the original columns) is better.

## 6. Common mistakes

- Treating `s` as the matrix Σ: it is a 1-D vector. Use `U[:, :k] * s[:k] @ Vt[:k]` or `np.diag`.
- Forgetting `svd` returns **Vᵀ**, not V.
- Computing the full U for a tall data matrix: use `full_matrices=False`.
- Comparing singular vectors between libraries without allowing for sign flips.
- Running SVD for PCA on **uncentred** data: the first component then just points at the mean.
- Using an absolute "zero" threshold (1e-9) instead of one relative to σ_max.
- Thinking "98 % energy" means "looks 98 % as good" (see the image table).

## 7. Free references

- Gilbert Strang, *MIT 18.06 Linear Algebra*, lecture 29 "Singular value decomposition" (MIT OpenCourseWare).
- Gilbert Strang, *MIT 18.065 Matrix Methods in Data Analysis*, lectures on SVD and low rank (MIT OpenCourseWare).
- 3Blue1Brown, *Essence of Linear Algebra* (YouTube), for the rotate-stretch picture.
- NumPy docs: `numpy.linalg.svd`, `numpy.linalg.pinv`, `numpy.linalg.lstsq`.
- Hu et al. (2021), "LoRA: Low-Rank Adaptation of Large Language Models", arXiv:2106.09685.
