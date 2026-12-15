# Week 3 · Tuesday · Dot product, norms, distance metrics, cosine similarity

**Phase 1 · Maths** · 90 min · Reading: Kneusel, *Math for Deep Learning*, Ch 6 "More Linear Algebra", section "Vector Norms and Distance Metrics", printed pp 144–153 (PDF viewer pp 172–181), explained in [book-notes.md](book-notes.md) · Hands-on: [exercise.ipynb](exercise.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week03-linear-algebra/day2-tue-norms-distances-cosine/exercise.ipynb) · Check: [knowledge-check.md](knowledge-check.md)

> "There is no royal road to geometry." — Euclid, as reported by Proclus (*Commentary on Euclid's Elements*, 5th century AD)

## Why this day matters

Almost every ML method has to answer "how similar are these two things?": k-nearest neighbours, k-means, anomaly detection, recommenders, and the vector search behind every RAG system. The answer is always a norm, a distance or a cosine. Pick the wrong one and the model is confidently wrong.

## Start here: words you need today

| Term | Plain meaning |
| --- | --- |
| Norm ‖x‖ | The "size" of a vector: one number, never negative, zero only for the all-zero vector. |
| Distance d(x, y) | How far apart two vectors are. Usually the norm of their difference: d(x, y) = ‖x − y‖. |
| Metric | A distance that obeys 4 rules: never negative; zero only when x = y; symmetric, d(x, y) = d(y, x); triangle inequality, d(x, z) ≤ d(x, y) + d(y, z) (a detour is never shorter). |
| Lp norm | A family of norms with a dial p: p = 1 (sum of sizes), p = 2 (straight line), p = ∞ (biggest single size). |
| Dot product a · b | Multiply matching entries and add (Monday). Equals ‖a‖‖b‖ cos θ. |
| Angle θ | How differently two vectors point. 0° = same direction, 90° = unrelated (orthogonal), 180° = opposite. |
| Cosine similarity | cos θ = a · b / (‖a‖‖b‖). Compares direction only, ignores length. |
| Cosine distance | 1 − cos θ. Small means "pointing the same way". Not a true metric (it can break the triangle rule). |
| TF-IDF | A way to turn a document into a vector: word counts, boosted for rare words, shrunk for words found everywhere. |
| Covariance matrix Σ | All variances (diagonal) and covariances (off-diagonal) of a dataset's features in one square table. You computed covariance between two columns in Week 2 Tuesday; this is all pairs at once. |
| Inverse Σ⁻¹ | The matrix that "undoes" Σ, like dividing by a number. Wednesday covers it properly; today just use `np.linalg.inv`. |
| Mahalanobis distance | A distance that measures in "standard deviations", and also knows which features move together. |
| Centroid | The mean vector of a group of points: its "centre of gravity". |
| KL divergence | How badly distribution Q stands in for P (Week 2 Friday). Not symmetric, so not a metric. |

## Idea 1 — Norms: three ways to measure "how big"

**Real life.** A delivery rider in a city with a grid of streets has to go 3 blocks east and 4 blocks north.

- Riding the streets: 3 + 4 = **7 blocks** (L1, "Manhattan" or "taxicab").
- A drone flying straight: √(3² + 4²) = **5 blocks** (L2, "Euclidean").
- A chess king, who can move one step in any direction including diagonals, needs max(3, 4) = **4 moves** (L∞, "Chebyshev").

**Core equations (plain text).**

```
Lp norm:   ||x||_p = ( |x1|^p + |x2|^p + ... + |xn|^p )^(1/p)
L1:        ||x||_1 = |x1| + |x2| + ... + |xn|
L2:        ||x||_2 = sqrt( x1^2 + x2^2 + ... + xn^2 ) = sqrt(x . x)
L-inf:     ||x||_inf = max( |x1|, |x2|, ..., |xn| )
```

**Worked calculation.** x = (3, −4, 12).

1. L1: |3| + |−4| + |12| = 3 + 4 + 12 = **19**.
2. L2: 3² + (−4)² + 12² = 9 + 16 + 144 = 169, and √169 = **13**.
3. L∞: the biggest of 3, 4, 12 = **12**.

Notice L∞ ≤ L2 ≤ L1 always holds (12 ≤ 13 ≤ 19). As p grows, the biggest entry takes over.

**Why use it.** L2 is the default "length" (k-nearest neighbours, k-means, squared error loss). In training, the L2 norm of the weights is penalised as **weight decay** (ridge), the L1 norm as **lasso** (pushes weights to exactly zero), and the L2 norm of the gradient is what **gradient clipping** caps. L∞ is used for worst-case checks: "no single dimension is off by more than 0.05 mm".

**Not for.** Raw features in different units. A norm just adds numbers; it does not know that one is in °C and another in mbar (Idea 2).

## Idea 2 — Distance = norm of the difference, and the units trap

**Real life.** Two hours in a power plant log: hour A (AT 20 °C, AP 1010 mbar), hour B (AT 30 °C, AP 1012 mbar). The difference is (10, 2). L2 distance = √(100 + 4) = 10.2. Temperature dominates only because its numbers swing more, not because it matters more. Measure temperature in kelvin×10 and the answer changes completely.

**Core equation.** d_p(x, y) = ‖x − y‖_p. For L2: d = √(Σ (xᵢ − yᵢ)²).

**Worked calculation.** Divide each feature by its standard deviation first (z-scores). On CCPP (Week 2 numbers), sd(AT) = √55.539 = 7.45 °C and sd(AP) = √35.269 = 5.94 mbar. The difference (10, 2) becomes (10/7.45, 2/5.94) = (1.34, 0.34), so the standardised distance is √(1.80 + 0.11) = **1.38** "standard deviations".

**Why use it.** Every distance-based method (k-NN, k-means, SVM with RBF kernel, PCA) needs features on a comparable scale. Standardising is step one.

**Not for.** Correlated features. If two features measure nearly the same thing, standardised L2 counts that thing twice. Mahalanobis (Idea 4) fixes this.

## Idea 3 — Cosine similarity: same direction, any length

**Real life.** Three posts, counting the words (cricket, match, bat, price):

- A, a short cricket post: (3, 2, 1, 0)
- B, a long cricket article with the same mix, three times as long: (9, 6, 3, 0)
- C, a shopping post: (1, 0, 0, 3)

By L2 distance, A is *closer* to the shopping post C (√18 = 4.24) than to the cricket article B (√56 = 7.48). That is plainly wrong: B is about the same thing. The problem is length, not topic.

**Core equation.** cos θ = (a · b) / (‖a‖ ‖b‖). Range −1 to 1; for word counts (all ≥ 0) it is 0 to 1.

**Worked calculation.**

1. A · B = 3·9 + 2·6 + 1·3 + 0·0 = 27 + 12 + 3 = 42. ‖A‖ = √14 = 3.742, ‖B‖ = √126 = 11.225. cos = 42 / (3.742 × 11.225) = 42 / 42 = **1.000**: same direction.
2. A · C = 3·1 + 0 + 0 + 0 = 3. ‖C‖ = √10 = 3.162. cos = 3 / (3.742 × 3.162) = 3 / 11.83 = **0.254**: mostly different.

**A useful identity.** If both vectors have length 1 (unit vectors), then ‖a − b‖² = 2 − 2 cos θ. So after normalising rows to length 1, Euclidean distance and cosine give the **same ranking** of neighbours. scikit-learn's `TfidfVectorizer` normalises each row to length 1 by default, which is why the two agree in today's hands-on.

**Why use it.** Text search, recommendation ("users who liked this"), and every embedding search in LLM systems (retrieval-augmented generation in Week 19 ranks chunks by cosine similarity).

**Not for.** When length itself carries meaning: a ₹100 basket and a ₹10,000 basket with the same mix are "identical" by cosine, but a fraud model should treat them very differently.

## Idea 4 — Mahalanobis distance: measure in standard deviations, and respect correlation

**Real life.** Your phone logs each commute as (distance, time), both turned into z-scores, and they are strongly correlated (ρ = 0.8): long trips take long. Day A is (1, 1): a bit longer and a bit slower than usual. Day B is (1, −1): a bit longer but much *faster* than usual. Both are √2 = 1.41 from the average in plain L2. But day B is strange (wrong GPS? a taxi instead of the bus?). Mahalanobis sees that.

**Core equation.** D_M(x) = √( (x − μ)ᵀ Σ⁻¹ (x − μ) ), where μ is the mean vector and Σ the covariance matrix.

**Worked calculation.** μ = (0, 0), Σ = [[1, 0.8], [0.8, 1]].

1. Inverse of a 2 × 2 [[a, b], [c, d]] is (1 / (ad − bc)) · [[d, −b], [−c, a]]. Here ad − bc = 1 − 0.64 = 0.36, so Σ⁻¹ = (1/0.36) · [[1, −0.8], [−0.8, 1]] = [[2.778, −2.222], [−2.222, 2.778]].
2. Day A, v = (1, 1): vᵀΣ⁻¹v = (1·1 + 1·1 − 2·0.8·1·1) / 0.36 = (2 − 1.6) / 0.36 = 0.4 / 0.36 = 1.111. D = √1.111 = **1.05**.
3. Day B, v = (1, −1): (1 + 1 + 1.6) / 0.36 = 3.6 / 0.36 = 10. D = √10 = **3.16**.

Same L2 distance, but day B is three times further in Mahalanobis terms: it breaks the usual pattern.

**Two special cases.** If Σ = I (no correlation, all variances 1), Mahalanobis is plain L2. If Σ is diagonal, it is L2 on z-scores (Idea 2). So Mahalanobis is "standardise, then also undo correlation".

**Why use it.** Multivariate outlier and anomaly detection on sensor data, quality control, nearest-centroid classifiers, and detecting out-of-distribution inputs from a network's embedding layer.

**Not for.** Very many features with few rows, or features that are almost copies of each other: Σ becomes nearly impossible to invert (on the book's breast-cancer data the condition number of Σ is about 6 × 10¹¹). Also not for curved, multi-cluster data: Σ describes one ellipse.

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| How far apart in straight-line terms, features already on one scale? | L2 (Euclidean) | Drone flight |
| Movement along a grid, or want less sensitivity to one big difference? | L1 (Manhattan) | Rider on city streets |
| Is *any single* dimension out of tolerance? | L∞ (Chebyshev) | Machined part within ±0.05 mm everywhere |
| Same topic or taste, regardless of size? | Cosine similarity | Short post vs long article on cricket |
| Is this sample unusual for *this* dataset, given correlations? | Mahalanobis | Long trip that took no time |
| How different are two probability distributions? | KL divergence (not a metric) | Forecast vs actual rain-day pattern |

**When to use it (nearest neighbours and nearest centroid).** Use k-NN or a nearest-centroid classifier when you have a good distance and a modest number of well-scaled features: similar-document lookup, "find past cases like this one", a quick baseline. A simpler or different tool is better when there are hundreds of raw features of mixed quality: a linear or logistic model learns which features matter, while k-NN treats every feature as equally important and gets slow at prediction time on large datasets.

## Derivations worth doing once on paper

**Why L∞ ≤ L2 ≤ L1.** Let m = max |xᵢ|. Then m² ≤ Σ xᵢ², so m ≤ ‖x‖₂. And (Σ |xᵢ|)² = Σ xᵢ² + (cross terms, all ≥ 0) ≥ Σ xᵢ², so ‖x‖₂ ≤ ‖x‖₁. Example: (3, −4, 12) gives 12 ≤ 13 ≤ 19.

**Cosine from the dot product.** The law of cosines for the triangle with sides a, b and a − b says ‖a − b‖² = ‖a‖² + ‖b‖² − 2‖a‖‖b‖ cos θ. Expanding the left side with dot products gives ‖a‖² + ‖b‖² − 2 a·b. Match the two: a·b = ‖a‖‖b‖ cos θ.

**Unit vectors: Euclidean and cosine agree.** If ‖a‖ = ‖b‖ = 1, the same expansion gives ‖a − b‖² = 1 + 1 − 2 cos θ = 2 − 2 cos θ. Distance goes down exactly when cosine goes up, so the ranking of neighbours is identical.

**Mahalanobis = Euclidean after "whitening".** Write Σ⁻¹ = WᵀW (for example W = Σ^(−1/2)). Then (x − μ)ᵀΣ⁻¹(x − μ) = ‖W(x − μ)‖². So Mahalanobis is plain L2 after a linear change of coordinates that makes the data uncorrelated with unit variance. Thursday's eigenvectors show how to build W.

## TF-IDF in one formula

scikit-learn's default (`smooth_idf=True`, `norm='l2'`):

```
tf(t, d)   = number of times term t appears in document d
idf(t)     = ln( (1 + n) / (1 + df(t)) ) + 1      n = number of documents, df = documents containing t
tfidf(t,d) = tf(t, d) * idf(t), then each document row is divided by its L2 norm
```

With n = 3 documents: a word in only 1 document gets idf = ln(4/2) + 1 = 1.693; a word in all 3 gets ln(4/4) + 1 = 1. Rare words count for more.

## Common mistakes

- **Forgetting to scale.** Euclidean distance on raw features in mixed units measures the units, not the data.
- **`np.cov(X)` without `rowvar=False`.** NumPy assumes rows are variables. Check `C.shape` is (features, features).
- **`ddof` mismatches.** `np.std` and `np.var` divide by n by default; `np.cov` and pandas divide by n − 1; scikit-learn's `EmpiricalCovariance` divides by n.
- **Squared vs not.** `EmpiricalCovariance.mahalanobis` and many k-means "inertia" values are *squared* distances.
- **Cosine on vectors with negative entries.** Fine mathematically (range −1 to 1), but "0" then means unrelated and "−1" opposite; for counts the range is only 0 to 1.
- **Zero vectors.** A document with no kept words has norm 0, and cosine divides by zero. Filter or handle them.
- **Inverting an ill-conditioned Σ.** Many correlated features or few rows make `inv` unreliable; standardise, drop duplicates, use `pinv` or a shrinkage estimator (`sklearn.covariance.LedoitWolf`).
- **Calling KL a distance.** D_KL(P‖Q) ≠ D_KL(Q‖P). Say which direction you mean.

## Free references

- NumPy `linalg.norm`: https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html
- SciPy distance functions: https://docs.scipy.org/doc/scipy/reference/spatial.distance.html
- scikit-learn TF-IDF term weighting: https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting
- scikit-learn 20 Newsgroups loader: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html
- scikit-learn covariance estimation (empirical, shrinkage, robust): https://scikit-learn.org/stable/modules/covariance.html
