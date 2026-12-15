# Book notes · Week 3 · Tuesday · Dot product, norms, distance metrics, cosine similarity

You don't need to open the book. Each section is explained below in plain words, in the book's order, with every number re-checked in NumPy 2.5 / SciPy 1.18.

**Kneusel, *Math for Deep Learning*, Ch 6 "More Linear Algebra", section "Vector Norms and Distance Metrics", printed pp 144–153 (PDF viewer pp 172–181).** For this book, PDF page = printed page + 28. The top of p 144 finishes the eigenvector example (Thursday's topic) and the bottom of p 153 starts PCA (also Thursday); both are left for Thursday.

## 1. Vector norms and distance metrics, the opening (p 144)

**The idea.** The book admits that deep-learning people use "norm" and "distance" loosely. A norm turns one vector into a non-negative number. A distance takes two vectors. The book singles out the property that matters most in practice: symmetry, f(x, y) = f(y, x). It warns that KL divergence is often called a "distance" although it is not symmetric.

**Analogy.** "How long is this road?" (norm) versus "how far is Vadodara from Ahmedabad?" (distance). The second should not depend on which city you start from.

**Why it matters for ML.** Loss functions, regularisers, nearest-neighbour search and anomaly scores are all built from norms and distances. Knowing which ones are true metrics tells you which tricks (like triangle-inequality search shortcuts) are safe.

## 2. L-norms and distance metrics (pp 145–146)

**The idea.** Equation 6.6 defines the p-norm: raise each absolute entry to the power p, add, take the p-th root. p = 2 gives the familiar length, which equals √(xᵀx), the square root of the dot product of x with itself. p = 1 adds absolute values. L∞ takes the biggest absolute entry. Replace x by x − y (Equation 6.7) and each norm becomes a distance: L2 = Euclidean, L1 = Manhattan (also city-block or taxicab), L∞ = Chebyshev.

**The book's example, checked.** The book gives formulas only here, no numbers. Check with x = (3, −4, 12): `np.linalg.norm(x, 1)` = 19, `np.linalg.norm(x)` = 13, `np.linalg.norm(x, np.inf)` = 12. SciPy's `cityblock`, `euclidean` and `chebyshev` give the same answers on x − y.

**Analogy.** The delivery rider, the drone and the chess king from section 3.

**Why it matters for ML.** The book links L2 to weight decay and L1 to an alternative regulariser. You will use both in Week 7 (ridge and lasso).

## 3. Covariance matrices (pp 146–148)

**The idea.** Standard deviations tell you how each feature spreads on its own. The covariance matrix also tells you how each *pair* moves together. Equation 6.8: Σᵢⱼ = (1/(n − 1)) Σₖ (xₖᵢ − x̄ᵢ)(xₖⱼ − x̄ⱼ), with rows as observations. The diagonal holds variances, the off-diagonal holds covariances, and the matrix is symmetric.

**The book's example, checked.** The first 5 iris flowers (sepal length, sepal width, petal length, petal width). Means: (4.86, 3.28, 1.40, 0.20). First row of Σ: 0.0430, 0.0365, −0.0025, 0.0000. Re-run in NumPy 2.5: identical. The last row and column are all zero because petal width is 0.2 for all five flowers: no spread, so nothing to co-vary.

The book then makes two important practical points, both correct:

- `np.cov` treats **rows as variables** by default. A dataset stored the ML way (rows = samples) needs `rowvar=False`. Forget it on a (9568, 4) array and you get a 9568 × 9568 matrix of nonsense (about 732 MB).
- `np.std(X, axis=0)**2` gives (0.0344, 0.0536, 0.004, 0), not the diagonal, because `np.std` divides by n by default. Add `ddof=1` to divide by n − 1 and you get (0.043, 0.067, 0.005, 0). Checked. (pandas `.std()` already uses n − 1, which is a common source of mismatches.)

**Analogy.** A cricket team sheet: the diagonal is how much each player's score varies; the off-diagonal says whether two openers tend to fail on the same day.

**Why it matters for ML.** The covariance matrix drives Mahalanobis distance (next), PCA (Thursday), Gaussian models (Week 10) and the Hessian-like curvature you will meet in Week 4.

## 4. Mahalanobis distance (pp 148–151)

**The idea.** Equation 6.9: D_M = √((x − μ)ᵀ Σ⁻¹ (x − μ)). It uses the **inverse** of Σ. With no covariance and equal unit variances, Σ = I and it becomes Euclidean distance. Replace μ by another sample y and it measures the distance between two samples "taking the variance of the dataset into account".

The book builds a **nearest-centroid classifier**: compute each class's mean vector (centroid), then give a new sample the label of the nearest centroid. It compares Mahalanobis with Euclidean on scikit-learn's breast-cancer data (569 samples, 30 features), training on 400 random rows and testing on 169.

**The book's example, checked.** The book reports 0.9595 ± 0.0142 (Mahalanobis) and 0.8914 ± 0.0185 (Euclidean) over 100 runs. Re-run 100 times with NumPy 2.5 and SciPy 1.18: 0.9618 ± 0.0133 and 0.8931 ± 0.0207. Same story, about 7 percentage points better.

Two things the book does not say. First, the label meaning is reversed in the text (see errata): in scikit-learn 0 = malignant and 1 = benign. The accuracy is unaffected because the code never uses the names. Second, the covariance of those 30 raw features is badly conditioned (condition number about 6 × 10¹¹), so `np.linalg.inv` is working near its limits. Standardising first, or `np.linalg.pinv`, is safer. The book also uses one pooled Σ from the whole training set, not one per class. That is a reasonable choice (it is close to what linear discriminant analysis does) but worth knowing.

**Analogy.** A doctor reading a height–weight chart: 180 cm and 75 kg is normal, 160 cm and 95 kg is unusual, even if both are "the same number of units" from average.

**Why it matters for ML.** The book mentions using it on a network's top embedding layer to detect out-of-domain and adversarial inputs. That is a real, widely used idea for monitoring models in production.

## 5. Kullback–Leibler divergence (pp 151–153)

**The idea.** D_KL(P‖Q) = Σ P(x) log(P(x)/Q(x)). Lower means the distributions are more alike. With log₂ it is in bits, with ln in nats. SciPy's `scipy.special.rel_entr` returns the terms (in nats); you add them up. It is not symmetric, so not a metric. (You studied KL in depth in Week 2 Friday; this is a recap.)

**The book's example, checked.** One million draws from a uniform distribution on {0, …, 12} (P), from B(12, 0.9) (Q) and from B(12, 0.4) (W). The book reports D_KL(Q‖P) = 1.1826 and D_KL(W‖P) = 0.6218. Exact values from the binomial formula: **1.1847 and 0.6194 nats**, and a simulated re-run gave 1.1847 and 0.6199. The book's numbers are right **in nats**, although the formula printed just above them uses log₂ (in bits they are 1.709 and 0.894). B(12, 0.4) is closer to uniform because it is centred and spread over more values; B(12, 0.9) piles up at 10–12.

**Analogy.** A weather forecaster who always predicts "rain likely" in a dry city is badly calibrated: KL measures how many extra bits of surprise you pay for using the wrong forecast.

**Why it matters for ML.** Cross-entropy loss is KL plus a constant, the VAE loss has a KL term (Week 15), and RLHF/DPO keep a fine-tuned LLM close to the original with a KL penalty (Week 21).

## Errata and outdated code

| Page | What the book says | What is correct now |
| --- | --- | --- |
| p 145 | L2 formula written "x₂² + ⋯ x²ₙ₋₁" (and the same in the L2-distance formula) | Missing plus sign: "x₂² + ⋯ + x²ₙ₋₁" |
| p 145 | "L∞ = max \|xᵢ\|" | Should be written ‖x‖∞ = maxᵢ \|xᵢ\|: it is a norm of x, like ‖x‖₁ and ‖x‖₂ |
| p 146 | "the standard deviation of each of the features, the columns of A" | The matrix is called X, not A |
| p 149 | "two classes: benign (0) and malignant (1)" | In scikit-learn, 0 = malignant, 1 = benign (`bc.target_names` → ['malignant', 'benign']; 212 malignant, 357 benign) |
| p 150 | `SI = np.linalg.inv(S)` on the raw 30-feature covariance | Works, but Σ has condition number ≈ 6 × 10¹¹. Standardise features first, or use `np.linalg.pinv` |
| p 151–152 | KL formula printed with log₂ (bits), then results 1.1826 and 0.6218 from `rel_entr` | `rel_entr` uses ln, so those numbers are **nats**. In bits: 1.709 and 0.894 |
| p 152 | "This gives us a 12-element vector in p" | 13 elements: the values 0 to 12 inclusive |
| pp 149, 152 | `np.random.random`, `np.random.randint`, `np.random.binomial`; "NumPy uses the Mersenne Twister" | Still works, but legacy. Modern NumPy: `rng = np.random.default_rng(seed)`, then `rng.permutation`, `rng.integers(0, 13, N)`, `rng.binomial(...)`. The new default generator is PCG64, not Mersenne Twister |
| p 152 | `np.bincount(q)` | Add `minlength=13` so every histogram has 13 bins even if a value never appears; otherwise `rel_entr` can fail on mismatched lengths |

**What today's brief adds beyond the book:** cosine similarity and TF-IDF (the book's pages do not cover them), the unit-vector identity ‖a − b‖² = 2 − 2 cos θ, the metric rules, the units trap and standardisation, a hand-worked 2-D Mahalanobis example, and the warning that scikit-learn's `EmpiricalCovariance.mahalanobis` returns **squared** distances.
