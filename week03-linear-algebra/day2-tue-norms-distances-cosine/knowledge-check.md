# Knowledge check · Week 3 · Tuesday · Dot product, norms, distance metrics, cosine similarity

Take it **after** the concept, book notes and hands-on. Part A is the quick check. Part B is the post-learning analysis quiz.

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book notes + 30 min extra on Sunday.

## Part A — Quick check

**1. (Concept)** What does the Mahalanobis distance become (a) when Σ is the identity matrix, (b) when Σ is diagonal with variances σ₁², …, σₙ²?

**2. (Calculation)** For x = (2, −3, 6), compute ‖x‖₁, ‖x‖₂ and ‖x‖∞. Then compute the cosine similarity of (1, 2, 2) and (2, 1, 2).

**3. (Predict the output)**

```python
import numpy as np
a = np.array([3., 4.]); b = np.array([6., 8.])
print(np.linalg.norm(a - b, ord=1), np.linalg.norm(a - b))
print(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
print(np.linalg.norm(a, np.inf))
```

## Part B — Post-learning analysis quiz

**4. (Pick the method)** Match each situation to L1, L2, L∞, cosine or Mahalanobis: (a) find past support tickets similar to a new one, though tickets vary from one line to two pages; (b) flag a sensor hour whose temperature–vacuum combination is unusual even though each value is normal on its own; (c) a warehouse robot that can only move along aisles; (d) a machined part passes only if every dimension is within 0.05 mm of spec.

**5. (Real-life calculation)** Commute z-scores (distance, time) have correlation 0.6: Σ = [[1, 0.6], [0.6, 1]], mean (0, 0). Compute the plain L2 and the Mahalanobis distance of day P = (2, 2) and day Q = (2, −2). Which day is suspicious?

**6. (From the book)** The book reports D_KL = 1.1826 and 0.6218 for B(12, 0.9) and B(12, 0.4) against a uniform distribution, computed with `rel_entr`. What units are these in, and roughly what are they in bits? Why does B(12, 0.4) score lower?

**7. (From your hands-on)** In Step 4 the TF-IDF neighbours by Euclidean distance were exactly the cosine neighbours. Why? If two TF-IDF rows have cosine similarity 0.3, what is their Euclidean distance?

**8. (What would go wrong if…)** You ran `np.cov(X)` on the CCPP feature array of shape (9568, 4), forgetting `rowvar=False`, and then tried to compute Mahalanobis distances.

<details>
<summary>Answers (open after you have tried all 8)</summary>

**1.** (a) Plain Euclidean (L2) distance, because I⁻¹ = I. (b) Euclidean distance on z-scores: D = √(Σ ((xᵢ − μᵢ)/σᵢ)²), because the inverse of a diagonal matrix just divides by each variance.

**2.** ‖x‖₁ = 2 + 3 + 6 = **11**; ‖x‖₂ = √(4 + 9 + 36) = √49 = **7**; ‖x‖∞ = **6**. Cosine: dot = 2 + 2 + 4 = 8; both lengths are √9 = 3; cos = 8/9 = **0.889**.

**3.** Output:

```
7.0 5.0
1.0
4.0
```

a − b = (−3, −4): L1 = 7, L2 = 5. b = 2a, so they point the same way: cosine exactly 1.0 (a·b = 50, lengths 5 and 10). L∞ of a = max(3, 4) = 4.

**4.** (a) Cosine (topic, not length; usually on TF-IDF or embeddings). (b) Mahalanobis (unusual *combination*, given correlation). (c) L1 (grid movement). (d) L∞ (worst single dimension).

**5.** Both have L2 = √(4 + 4) = **2.83**. det = 1 − 0.36 = 0.64, Σ⁻¹ = (1/0.64)[[1, −0.6], [−0.6, 1]] = [[1.5625, −0.9375], [−0.9375, 1.5625]]. P: (4 + 4 − 2·0.6·4)/0.64 = (8 − 4.8)/0.64 = 3.2/0.64 = 5 → D = √5 = **2.24**. Q: (8 + 4.8)/0.64 = 12.8/0.64 = 20 → D = √20 = **4.47**. **Q is suspicious**: a long trip done in very little time breaks the usual pattern. (Checked with `scipy.spatial.distance.mahalanobis`.)

**6.** Nats, because `rel_entr` uses the natural log (the exact values are 1.1847 and 0.6194). In bits divide by ln 2 = 0.693: about **1.71 and 0.89 bits**. B(12, 0.4) is centred and spread over more of the 13 values, so it looks more like the flat uniform distribution than B(12, 0.9), which piles up at 10–12.

**7.** `TfidfVectorizer` scales every row to length 1, and for unit vectors ‖a − b‖² = 2 − 2 cos θ. Distance falls exactly as cosine rises, so the order of neighbours is the same. With cos = 0.3: ‖a − b‖ = √(2 − 0.6) = √1.4 = **1.18**.

**8.** NumPy treats each of the 9,568 rows as a *variable*, so you get a 9568 × 9568 matrix (about 732 MB in float64) describing covariances between hours, not between features. Its rank is at most 3 (only 4 observations per "variable", minus one for the mean), so it is singular: `inv` either fails or returns garbage, and in any case the shapes no longer match a 4-feature vector, so `(x − μ)ᵀ Σ⁻¹ (x − μ)` errors out. Always check `C.shape == (4, 4)`.

</details>
