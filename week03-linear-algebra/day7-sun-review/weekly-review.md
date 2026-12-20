# Week 3 · Sunday · Weekly review: linear algebra

Take 30 minutes. Work through the checklist, read the errata, then take the 10-question check. Answers are collapsed at the end.

## 1. Quote

> "The essence of mathematics lies in its freedom."
> — **Georg Cantor**, *Grundlagen einer allgemeinen Mannigfaltigkeitslehre*, 1883

This week you met a lot of new objects: vectors, matrices, eigenvectors, singular values. Each one is a choice of how to look at the same table of numbers. Pick the view that makes the problem easy.

## 2. Today at a glance

| | |
| --- | --- |
| **Topic** | Weekly review: linear algebra (Week 3, Days 1–6) |
| **Phase** | 1 · Maths |
| **Reading** | None new. Optional re-read of the week's book-notes in the repo: MDL Ch 5, printed pp 103–126 (PDF viewer pp 131–154); MDL Ch 6, printed pp 128–161 (PDF viewer pp 156–189). Summarised in section 3, so you don't need to open the book |
| **Time budget** | 30 min: 10 min checklist · 5 min errata · 15 min knowledge check (10 questions) |

## 3. Review checklist: the week's ideas

Tick a line only if you can explain it out loud in two sentences *and* do the small example without notes. Anything you can't tick: open that day's README in the repo.

### Monday: scalars, vectors, matrices, tensors, broadcasting

- [ ] **Four objects**: scalar (one number, order 0), vector (a list, order 1), matrix (a grid, order 2), tensor (any number of axes). A batch of MNIST images is a tensor of shape (N, 28, 28).
- [ ] **Shape first**: before any operation, write down the shapes. Most bugs are shape bugs.
- [ ] **Broadcasting rule**: line the shapes up from the right; each pair of sizes must be equal or one of them must be 1; the size-1 axis is stretched. (3, 1) + (2,) → (3, 2).
- [ ] **uint8 trap**: image pixels are stored as 0–255 integers; 200 + 100 wraps round to 44. Convert with `.astype(np.float32)` before doing maths.
- [ ] **Dot product** a·b = Σ aᵢbᵢ; **outer product** abᵀ gives a matrix; **projection** of a onto b = (a·b / b·b) b.
- [ ] **Matrix product** (m × n)(n × p) → (m × p): the inner sizes must match. AB ≠ BA in general. *Real life:* orders (shops × cakes) times recipes (cakes × ingredients) = ingredients per shop.
- [ ] Use `@` for batches: (4, 2, 3) @ (4, 3, 5) → (4, 2, 5). `np.dot` does something different above 2-D.

### Tuesday: dot product, norms, distances, cosine similarity

- [ ] **Norms**: L1 = Σ|xᵢ| (city blocks), L2 = √Σxᵢ² (straight line), L∞ = max|xᵢ| (the worst single component).
- [ ] **Distance** = norm of the difference. Features in different units (°C vs mbar) must be standardised first, or the biggest numbers decide everything.
- [ ] **Cosine similarity** = a·b / (‖a‖‖b‖): same direction, any length. Use it for documents (TF-IDF) and embeddings, where a long text shouldn't look "far" just because it is long.
- [ ] For unit vectors: ‖a − b‖² = 2 − 2 cos θ, so nearest neighbours by cosine and by L2 agree after normalising.
- [ ] **Mahalanobis distance** √((x − μ)ᵀ Σ⁻¹ (x − μ)): distance in standard deviations that respects correlation. On breast cancer, nearest-centroid accuracy 0.962 vs 0.893 for Euclidean. scikit-learn's `EmpiricalCovariance.mahalanobis` returns the **squared** distance.

### Wednesday: determinant, inverse, rank, solving Ax = b

- [ ] **Determinant**: how much a matrix scales area (2-D) or volume. det = 0 means space is squashed flat, so no inverse.
- [ ] **Inverse**: the undo button, A⁻¹A = I. Exists only for square matrices with full rank.
- [ ] **Rank**: number of independent rows (or columns). A column that is a copy or a mix of others adds no information (AT in °F next to AT in °C).
- [ ] **Ax = b has one, none or infinitely many solutions.** Use `np.linalg.solve`, not `inv(A) @ b`.
- [ ] **Normal equations** of linear regression: XᵀX w = Xᵀy.
- [ ] **Condition number** κ: roughly, you lose log₁₀ κ digits of accuracy. κ(XᵀX) = κ(X)², which is why forming XᵀX is risky. Standardising features shrinks κ a lot (CCPP raw 2.12 × 10⁵ → 4.87).
- [ ] Never test `det == 0` in floating point; check `matrix_rank` and `cond`.

### Thursday: eigenvalues, eigenvectors, PCA

- [ ] **Eigenvector**: a direction the matrix only stretches, Av = λv. λ is the stretch factor.
- [ ] Find them from det(A − λI) = 0 (the characteristic equation). Quick checks: trace = sum of λ, det = product of λ.
- [ ] **Symmetric matrices** (like a covariance matrix) have real eigenvalues and perpendicular eigenvectors. Use `np.linalg.eigh`, not `eig`.
- [ ] **PCA in 4 lines**: centre (and usually standardise) → covariance → `eigh` → sort and project onto the top k eigenvectors.
- [ ] **Explained variance** of component i = λᵢ / Σλ. Choose k from the cumulative curve (e.g. 80–95 %) or the elbow of the scree plot.
- [ ] **Scaling matters**: raw Wine PCA gives PC1 = 99.8 %, almost all proline (values in the hundreds); standardised, PC1 = 36.2 %.

**When to use it (PCA):** many correlated numeric features you want to compress, plot in 2-D or de-correlate before a linear model. Not the right tool when the label depends on a low-variance direction, when the structure is curved (use t-SNE/UMAP for plots), or when you need to explain the model in original features: then select features instead.

### Friday: SVD, pseudoinverse, low-rank approximation

- [ ] **SVD** A = U Σ Vᵀ works for *any* matrix: rotate, stretch, rotate. Singular values σ are ≥ 0 and sorted.
- [ ] **Rank-k approximation**: keep the top k σ's. It is the best possible rank-k matrix (Eckart–Young); error = √(sum of the dropped σ²). Storage k(m + n + 1) instead of m·n.
- [ ] **Pseudoinverse** A⁺ = V Σ⁺ Uᵀ (reciprocals of the non-zero σ's). `pinv(X) @ y` gives least-squares weights even when X is tall or has redundant columns.
- [ ] Cut tiny singular values: dividing by a near-zero σ blows up the answer.
- [ ] **Link to LoRA**: a 4096 × 4096 weight update written as a rank-8 product needs 0.39 % of the parameters.

**When to use it (truncated SVD):** compressing images or big sparse matrices such as TF-IDF text (latent semantic analysis), and computing PCA on wide data. For a small dense table where you just want components, `PCA` in scikit-learn is simpler.

### Saturday: lab, regression by pseudoinverse, MLE and MAP

- [ ] CCPP by `pinv`: test RMSE ≈ 4.50 MW, R² ≈ 0.930, against 17.03 MW for "always predict the mean".
- [ ] **Least squares = Gaussian MLE**: if errors are N(0, σ²), maximising the likelihood is the same as minimising the sum of squared errors, and σ̂ = RMSE.
- [ ] **Ridge = MAP** with a Gaussian prior wⱼ ~ N(0, τ²): minimise RSS + λ‖w‖² with **λ = σ²/τ²**.
- [ ] With thousands of rows the prior barely matters; with 8 rows ridge cut the test RMSE from 7.67 to 6.73 MW. *Real life:* a new batter's first innings of 100 doesn't make his average 100.

### Which one do I pick? (whole week)

| Question | Tool | Real-life cue |
| --- | --- | --- |
| Do these two arrays fit together? | Broadcasting rule (align from the right) | Adding one price list to every shop's order |
| How big is this vector / error? | L2 (typical), L1 (robust), L∞ (worst case) | Straight-line distance vs city blocks vs biggest single delay |
| Are two documents or embeddings alike? | Cosine similarity | Two recipes with the same proportions, one for 2 people, one for 20 |
| Is this sensor reading unusual? | Mahalanobis distance | 160 cm and 95 kg is odder than 180 cm and 75 kg |
| Solve a square system | `np.linalg.solve` | Prices of tea and samosa from two receipts |
| Can I trust this answer? | `np.linalg.cond`, `matrix_rank` | A wobbly table: a tiny push moves it a lot |
| What are the main directions of spread? | PCA (`eigh` of the covariance) | Photographing a cricket bat from its most informative side |
| Compress a matrix or image | Truncated SVD | Keep the few strong patterns of a photo |
| Fit least squares, maybe rank-deficient | `np.linalg.lstsq` / `pinv` | Best-fit line through receipts that don't agree |
| Few rows, many or correlated features | Ridge (MAP) | Trust the league average until the new batter has played more |

## 4. Book errata found this week

All from Kneusel, *Math for Deep Learning*. Page offset: printed page = PDF viewer page − 28. Every item was checked by running code during the week (NumPy 2.5, SciPy 1.18, scikit-learn 1.9). The full explanations are in each day's `book-notes.md`.

| Printed p (PDF p) | What the book says | What is correct now |
| --- | --- | --- |
| 119 (147), Eq 5.6 | Middle component of a × b is a₀b₂ − a₂b₀ | **a₂b₀ − a₀b₂**: (1,2,3) × (4,5,6) = (−3, **6**, −3), as `np.cross` gives |
| 107–116 (135–144) | Echoes like `70`, `0.0` | NumPy 2 shows `np.int64(70)`, `np.float64(0.0)`; values and `print()` unchanged |
| 122 (150), `matrixmul` | Result array uses `dtype=A.dtype` | Integer A times float B is silently truncated; use `np.result_type(A, B)` |
| 124 (152) | Bare `except:` in the `dot` helper | Catch `ValueError` only |
| 124 (152) | dot vs matmul above 2-D "won't matter here" | It matters for image batches: use `@` |
| 145 (173) | L2 formula "x₂² + ⋯ x²ₙ₋₁" | Missing "+": x₂² + ⋯ + x²ₙ₋₁ |
| 145 (173) | "L∞ = max \|xᵢ\|" | Write it as the norm ‖x‖∞ = maxᵢ \|xᵢ\| |
| 146 (174) | "the columns of A" | The matrix is called X |
| 149 (177) | Breast cancer classes "benign (0) and malignant (1)" | In scikit-learn **0 = malignant, 1 = benign** |
| 150 (178) | `np.linalg.inv(S)` on the raw 30-feature covariance | κ ≈ 6 × 10¹¹; standardise first or use `pinv` |
| 151–152 (179–180) | KL in log₂, results 1.1826 / 0.6218 | Those are **nats** (also noted in Week 2); 12-element vector is really 13; add `minlength=13` to `bincount`; `default_rng` uses PCG64 |
| 128 (156) | [[1,2,3],[4,5,6],[7,8,9]] · (11,12,13) = (74, 182, **209**) | (74, 182, **290**) |
| 132 (160) | `np.ones(3,3)` | `TypeError`; write `np.ones((3, 3))` |
| 136 (164) | Cofactor exponent needs "+2" for zero-based indexing | (−1)^(i+j+2) = (−1)^(i+j): the +2 changes nothing |
| 134 (162) | Determinant's main use in DL is finding eigenvalues | Libraries use iterative methods (QR algorithm); you meet `slogdet` in Gaussian likelihoods |
| 138 (166) | "invertable" | **invertible** |
| 138 (166) | det = 0 as the practical no-inverse test | Unreliable in floating point; use `matrix_rank` and `cond` |
| 139 (167) | Two symmetric matrices commute, AB = BA | **False**: [[1,2],[2,3]]·[[0,1],[1,0]] = [[2,1],[3,2]] ≠ [[2,3],[1,2]] |
| 141 (169) | A 2-D rotation has no eigenvectors | No **real** ones unless θ = 0° or 180°; complex λ = cos θ ± i sin θ |
| 142 (170) | Eq 6.5 is "the characteristic equation" | Eq 6.5 is (A − λI)v = 0; the characteristic equation is det(A − λI) = 0 |
| 143 (171) | `eig` prints `[-1. -2.]` and "returns a list" | NumPy 2 prints complex `[-1.+0.j -2.+0.j]` and returns a named tuple `EigResult` |
| 155 (183), Listing 6-1 | `eig` + `np.abs` on a covariance matrix; row-by-row loop | `ComplexWarning` today; use `eigh`, and project with `ir @ w.T` |
| 155 (183) | Step 7 "x′ = Wx" | Apply W to the **centred** x |
| 153–156 (181–184) | No mention of scaling before PCA | Mixed units need standardising (Wine: 99.8 % → 36.2 %) |
| 156–157 (184–185) | `fit` then `fit_transform` | The first `fit` is wasted; signs may differ from Listing 6-1 |
| 157 (185) | Diagonal entries of a rectangular diagonal matrix are non-zero | Only off-diagonal entries must be zero |
| 157 (185) | Singular values = √(positive eigenvalues of AᵀA) | There are min(m, n) of them, zeros included |
| 158 (186) | `eig(a.T @ a)` prints real values | Complex128 today; use `eigvalsh` for symmetric matrices |
| 158 (186) | Treat values below 10⁻⁹ as zero | Use a relative tolerance (as `matrix_rank` does) |
| 159 (187) | Build the full 150 × 150 U and a Σ loop | `svd(..., full_matrices=False)`; `u[:, :k] * s[:k]` |
| 159 (187) | sklearn PCA "uses SVD under the hood" | Since 1.5, `svd_solver="auto"` uses a covariance eigendecomposition for tall data |
| 160 (188) | U Σ gives "the exact same plot" | Same **up to the sign** of each axis |

The pattern worth remembering: the book's linear-algebra maths is mostly sound, but its claims about numerical practice (det = 0 tests, fixed 10⁻⁹ cut-offs, `eig` on symmetric matrices, no scaling before PCA) are where real projects go wrong.

## 5. Sunday routine (instead of hands-on)

1. **Redo one missed question** from any day's knowledge check this week (each day folder has one). Write the corrected working in your notes. *Why:* the mistake you fix yourself is the one you don't repeat.
2. **Finish the Saturday lab README**, especially Step 10 (when the prior matters). [Open the lab in Colab](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week03-linear-algebra/day6-sat-regression-mle-map/lab.ipynb).
3. **Push your notebooks** to GitHub (your solutions go in the TODO cells or a `solutions/` folder).

Done = one corrected question in your notes, the lab README committed, and the 10-question check below taken.

## 6. Notes prompts

- Draw one picture that shows an eigenvector of a covariance matrix and say, in one sentence, why PCA uses it.
- Why is `solve` (or `lstsq`) better than `inv`, and what does the condition number tell you about your own sensor data?
- In your own words: why is minimising squared error the same as assuming Gaussian noise, and what extra belief does ridge add?

## 7. Knowledge check: whole week (10 questions, 15 min)

1. **Predict the output (Mon).**
   ```python
   import numpy as np
   a = np.arange(3).reshape(3, 1)
   b = np.array([10, 20])
   c = a + b
   print(c.shape, c[2])
   x = np.array([200, 100], dtype=np.uint8)
   print(x + x)
   ```
2. **Calculation (Tue).** a = (3, 4), b = (4, 3). Compute ‖a‖₁, ‖a‖₂, ‖a‖∞, the cosine similarity and the Euclidean distance ‖a − b‖₂.
3. **Pick the method (Tue).** (a) You want to find news articles similar to a given one; some are 200 words, some 5,000. (b) You want to flag unusual hours in plant data with temperature in °C, pressure in mbar and humidity in %, where temperature and humidity are correlated. Which distance or similarity for each, and why?
4. **Real-life calculation (Wed).** Receipt 1: 2 teas + 1 samosa = ₹50. Receipt 2: 1 tea + 3 samosas = ₹75. Write it as Ax = b, compute det(A), and solve for the prices. Then: what if receipt 2 had been 4 teas + 2 samosas = ₹100?
5. **What would go wrong if… (Wed).** You fit CCPP on the raw (unstandardised) features by computing `np.linalg.inv(X.T @ X) @ X.T @ y` in float32. κ(X) = 2.12 × 10⁵. What goes wrong, and what should you do instead?
6. **Eigen by hand (Thu).** Σ = [[2, 1], [1, 2]] is a covariance matrix. Find its eigenvalues and unit eigenvectors, check trace and determinant, and say what fraction of the variance PC1 explains.
7. **Interpret a result (Thu).** On the raw Wine data, PCA says PC1 explains 99.8 % of the variance and its loading on proline is 0.9998. After standardising, PC1 explains 36.2 %. Which is the honest summary of the data, and why?
8. **SVD compression (Fri).** A matrix has singular values 10, 5, 2, 1. (a) What fraction of the energy (Σσ²) does a rank-2 approximation keep, and what is its Frobenius error? (b) A 1000 × 800 greyscale image is stored at rank 20. How many numbers does that need, as a percentage of the original?
9. **Book point (Fri).** The book builds the full 150 × 150 U for iris and treats eigenvalues below 10⁻⁹ as zero. Give one problem with each and the fix.
10. **Interpret the lab (Sat).** (a) Four residuals are 1, −2, 1, 0 (MW). Under the Gaussian MLE, what is σ̂, and what is the negative log-likelihood at the optimum? (b) In the lab, σ̂ = 4.5709 and the prior τ = 1 gave λ = σ²/τ² ≈ 20.9, yet the weights barely moved. Why, and when did ridge actually help?

**Scoring:** 9–10 → start Week 4 as planned · 6–8 → re-read the weak day's README tonight · 0–5 → redo the weak day's book-notes and add 30 min before Monday's session.

## 8. Next week (Week 4: calculus and optimisation): preview

This week you learned to describe a model as matrices. Next week answers the question "how does the model *learn*?" Learning means adjusting the weights to make the error smaller, and calculus tells you which way and how far to adjust them.

| Day | Topic | Reading | In one beginner line |
| --- | --- | --- | --- |
| Mon | Derivatives, minima and maxima | MDL Ch 7, printed pp 164–181 (PDF viewer pp 192–209); BITS C1 maths | A derivative is a speedometer: how fast the error changes when you nudge one weight |
| Tue | Partial derivatives and gradients | MDL Ch 7, printed pp 181–191 (PDF viewer pp 209–219) | Turning one knob at a time on a mixing desk; the gradient is the arrow pointing most steeply uphill |
| Wed | Matrix calculus: formulas and identities | MDL Ch 8, printed pp 194–205 (PDF viewer pp 222–233) | The gradient of ‖Xw − y‖² in one line, so you never differentiate weight by weight |
| Thu | Jacobians, Hessians, convexity, second-derivative test | MDL Ch 8, printed pp 205–220 (PDF viewer pp 233–248); BITS convexity; IITD Hessian/PD | Is the valley a round bowl or a long narrow ditch? This week's eigenvalues answer that |
| Fri | GAP: Lagrange multipliers, KKT; log-sum-exp stability | BITS C3 optimisation; IITD M3 KKT | The best answer under a budget (generators with a capacity limit), and computing softmax without overflow |
| Sat | Lab: gradient descent from scratch | BITS C1 GD/SGD | Walking downhill in fog, one step at a time, on CCPP and breast-cancer data |

Two words to meet before Monday: a **function** turns an input into an output (the loss turns weights into one error number); its **minimum** is the input where the output is lowest (the best weights). The Hessian you'll meet on Thursday is 2XᵀX for linear regression: the same matrix whose condition number you computed on Wednesday.

<details>
<summary><b>Answers (open after you've tried all 10)</b></summary>

1. Prints `(3, 2) [12 22]` then `[144 200]`. Shapes (3, 1) and (2,) align from the right: 1 vs 2 → stretch to 2; 3 vs (missing) → 3. Row 2 is 2 + [10, 20] = [12, 22]. In uint8, 200 + 200 = 400 wraps to 400 − 256 = **144**; 100 + 100 = 200 fits. No error, no warning: that is the trap.
2. ‖a‖₁ = 3 + 4 = **7**; ‖a‖₂ = √(9 + 16) = **5**; ‖a‖∞ = **4**. a·b = 12 + 12 = 24; ‖b‖₂ = 5; cos θ = 24 / 25 = **0.96**. a − b = (−1, 1), so ‖a − b‖₂ = √2 = **1.414**. Check with the unit-vector identity: both have length 5, and ‖â − b̂‖² = 0.08 = 2 − 2 × 0.96 ✓.
3. (a) **Cosine similarity** on TF-IDF vectors: it compares the direction (which words, in what proportions), not the length, so a long article on the same topic isn't penalised. (b) **Mahalanobis distance** (or standardise and then Euclidean, if the features were uncorrelated): it measures in standard deviations, so mbar doesn't swamp %, and it uses the covariance so an hour that is "hot *and* humid" when those usually go the other way is flagged.
4. A = [[2, 1], [1, 3]], x = (tea, samosa), b = (50, 75). det(A) = 2 × 3 − 1 × 1 = **5** ≠ 0, so one solution. A⁻¹ = (1/5)[[3, −1], [−1, 2]]. Tea = (3 × 50 − 75) / 5 = **₹15**; samosa = (−50 + 2 × 75) / 5 = **₹20**. Check: 30 + 20 = 50 ✓, 15 + 60 = 75 ✓. With receipt 2 = 4 teas + 2 samosas = ₹100, row 2 is exactly 2 × row 1: det = 0, rank 1. The second receipt adds no information, so there are **infinitely many** answers (any tea, samosa with 2·tea + samosa = 50).
5. Forming XᵀX squares the condition number: κ(XᵀX) = (2.12 × 10⁵)² ≈ **4.5 × 10¹⁰**, so you lose about 10.7 significant digits. float32 only has about 7, so the weights can be pure rounding noise (float64's ~16 digits leave ~5). Instead: standardise the features (κ drops to about 4.9) and use `np.linalg.lstsq`, `pinv`, or `solve` in float64; never compute an explicit inverse.
6. det(Σ − λI) = (2 − λ)² − 1 = 0 → λ = **3 and 1**. λ = 3: (2 − 3)v₀ + v₁ = 0 → v₁ = v₀, unit vector **(1, 1)/√2 ≈ (0.707, 0.707)**. λ = 1: v₁ = −v₀, unit vector **(1, −1)/√2**. Trace 4 = 3 + 1 ✓; det 3 = 3 × 1 ✓; the eigenvectors are perpendicular (dot product 0), as the spectral theorem promises. PC1 explains 3 / (3 + 1) = **75 %**. (NumPy's `eigh` may print the vectors with flipped signs: both are correct.)
7. The **standardised** result. Proline is measured in the hundreds to over a thousand, while other features are below 15, so in raw units its variance dwarfs everything and PCA just rediscovers "proline is big". That 99.8 % is about units, not structure. After standardising, every feature has variance 1, and PC1 = 36.2 % (PC1–PC5 together ≈ 80 %) describes how the features genuinely vary together.
8. (a) Energy = 100 + 25 + 4 + 1 = 130; rank 2 keeps (100 + 25) / 130 = **96.2 %**. Frobenius error = √(2² + 1²) = √5 ≈ **2.24** (Eckart–Young: the square root of the dropped σ²). (b) k(m + n + 1) = 20 × (1000 + 800 + 1) = **36,020** numbers vs 800,000, i.e. **4.5 %**.
9. Full U: it is n × n, so on a million rows it would need about 8 TB, and the extra columns multiply by zeros anyway. Fix: `np.linalg.svd(X, full_matrices=False)` and scores `u[:, :k] * s[:k]`. Fixed 10⁻⁹ cut-off: it depends on the units; scaling A by 10⁶ turns the "zero" eigenvalue of AᵀA into about 0.008. Fix: a **relative** tolerance, as `np.linalg.matrix_rank` uses (σ_max × max(m, n) × machine epsilon).
10. (a) RSS = 1 + 4 + 1 + 0 = 6; σ̂² = RSS / n = 6 / 4 = 1.5; **σ̂ = 1.225 MW** (the RMSE). NLL = (n/2)(ln(2π σ̂²) + 1) = 2 × (ln(9.425) + 1) = 2 × (2.243 + 1) = **6.487**. (b) λ = 20.9 sounds big, but it is compared with s², the squared singular values of 7,654 standardised rows (smallest s = 28.05, s² ≈ 787). The shrinkage factor s²/(s² + λ) is at worst 0.974, so the weights moved by at most 2.6 %: thousands of hours of evidence swamp the prior. Ridge helped only on tiny training sets: with 8 rows, test RMSE fell from 7.67 MW (OLS) to 6.73 MW (λ = 1); from 15 rows up, plain least squares was as good or better.

</details>
