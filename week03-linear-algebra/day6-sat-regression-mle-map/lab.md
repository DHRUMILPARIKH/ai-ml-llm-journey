# Week 3 · Saturday lab · Regression by pseudoinverse, and why least squares = Gaussian MLE and ridge = MAP

**Phase 1 — Maths** · 3 hours · Dataset: UCI Combined Cycle Power Plant (CCPP), 9,568 hourly rows · Starter notebook: [lab.ipynb](lab.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week03-linear-algebra/day6-sat-regression-mle-map/lab.ipynb)

> "Mathematics is the queen of the sciences." — Carl Friedrich Gauss, as reported by Wolfgang Sartorius von Waltershausen (*Gauss zum Gedächtniss*, 1856). Gauss is also the man behind both halves of today: the method of least squares and the bell curve that justifies it.

## Goal

Predict the plant's net power output (PE, MW) from four weather readings using only this week's linear algebra, then answer the question every ML course skips: **why squared error?** You will show, on paper and in code, that

1. least squares is exactly what you get when you assume the errors are Gaussian and pick the most likely weights (**maximum likelihood, MLE**), and
2. ridge regression is exactly what you get when you also hold a Gaussian prior belief that weights are small and pick the most probable weights given the data (**maximum a posteriori, MAP**).

## Why this lab matters

Every loss function you will meet hides a probability assumption. Squared error assumes Gaussian noise; cross-entropy (Week 2 Friday, Week 7) assumes a Bernoulli or categorical outcome; an L2 penalty assumes a Gaussian prior; an L1 penalty (Lasso, Week 7) assumes a Laplace prior. Once you see this, "which loss should I use?" turns into "what do I believe about my noise and my weights?", which is a question you can answer by looking at data. Fine-tuning an LLM with weight decay (Week 20) is the same MAP idea at a billion parameters.

## Words used today

Taught this week: vector, matrix, design matrix, norm ‖w‖, transpose, inverse, rank, condition number κ, SVD, pseudoinverse A⁺. New today:

| Word | Plain meaning | Everyday picture |
| --- | --- | --- |
| Train/test split | Fit on one part of the data, judge on rows the model never saw | Practise on old exam papers, then sit a new one |
| RMSE | √(mean of squared errors), in the target's units (MW) | "Typically off by about this much" |
| R² | 1 − (model's squared error ÷ squared error of always predicting the mean) | 0 = no better than guessing the average; 1 = perfect |
| Likelihood L(w) | How probable the data you actually saw are, if the weights were w | Which dial setting makes what you saw least surprising |
| MLE | The w with the largest likelihood | The detective's "most consistent explanation" |
| Prior p(w) | What you believed about w *before* seeing data | A new batter's average is probably near the league's ~30 |
| Posterior p(w \| data) | Belief after seeing the data: prior × likelihood, rescaled (Bayes, Week 1 Friday) | Updated opinion after his first innings |
| MAP | The w with the largest posterior | Best single guess combining prior and evidence |
| Ridge regression | Least squares + λ‖w‖²; λ ≥ 0 sets how hard weights are pulled to 0 | A spring that pulls each weight back toward zero |
| Shrinkage factor | How much ridge scales each SVD direction: s²/(s² + λ) | Weak, poorly-measured directions get squeezed most |

## Dataset

CCPP, UCI id 294: AT ambient temperature (°C), V exhaust vacuum (cm Hg), AP ambient pressure (mbar), RH relative humidity (%), PE net output (MW, the target). The notebook loads it with `ucimlrepo` and caches it in your Drive. You can repeat every step on your own sensor data.

Expected values below were computed on the standard 9,568-row table with NumPy 2.5, SciPy 1.18 and scikit-learn 1.9. Deterministic numbers (weights, RMSE, singular values) should match to the decimals shown; random ones (Step 10's experiment) should land within about ±0.2 MW.

## Steps

Rule for every step: **derive on paper → code in NumPy → check against SciPy / scikit-learn.**

### Step 1 — Load and split (10 min)

Shape (9568, 5), 0 missing, 41 duplicate rows (keep them). Split with `train_test_split(X, y, test_size=0.2, random_state=42)`: **7,654 train / 1,914 test** rows.

*Why:* the practice-paper rule. A model judged on the rows it was fitted on always looks better than it is. Every number that says "test" today comes from the 1,914 rows you never fit on.

Done when: both shapes printed, and you have written in one line why you never standardise using the test rows (their mean and SD would leak information from the "exam").

### Step 2 — Least squares by pseudoinverse on paper (10 min)

Reuse Wednesday's three points: x = (1, 2, 3), y = (2, 3, 5). Design matrix A = [[1, 1], [1, 2], [1, 3]].

- Normal equations: AᵀA = [[3, 6], [6, 14]], Aᵀy = (10, 23), so w = (0.333, 1.5).
- The pseudoinverse A⁺ = (AᵀA)⁻¹Aᵀ = [[1.333, 0.333, −0.667], [−0.5, 0, 0.5]]. Check that A⁺y = (0.333, 1.5).
- Residuals r = (0.167, −0.333, 0.167). RSS = rᵀr = **0.1667**.

*Why:* the shopkeeper fitting "bill ≈ fixed charge + rate × items" to three receipts that don't line up exactly. A⁺ is the matrix that turns receipts into the best fixed charge and rate in one multiplication.

Done when: `np.linalg.pinv(A) @ y` matches your paper numbers.

### Step 3 — Fit CCPP with pinv and check three other ways (15 min)

Raw design Xa = [1, AT, V, AP, RH] on the training rows. Compute `w = np.linalg.pinv(Xa) @ y_train`, then the same with `lstsq`, with `solve(XaᵀXa, Xaᵀy)` and with `LinearRegression`.

Expected weights: intercept **454.569**, AT **−1.98590**, V **−0.23209**, AP **+0.06220**, RH **−0.15812**. All four methods agree to about 1e−12.

| Metric | Train | Test |
| --- | --- | --- |
| RMSE (MW) | 4.571 | **4.503** |
| R² | 0.9283 | **0.9301** |
| MAE (MW) | — | 3.596 |
| Baseline RMSE (always predict the training mean) | — | 17.034 |

Two checks that must hold for any least-squares fit with an intercept: the residuals sum to 0 (≈ 2e−10) and Xaᵀr ≈ 0 (the residual is perpendicular to every column: that is what "projection" means).

*Why:* in plain words the model says "each extra °C costs about 2 MW". Test RMSE close to train RMSE means no overfitting: four weights cannot memorise 7,654 rows.

Done when: the table is filled and you can say what R² = 0.93 means in one sentence.

### Step 4 — Build the pseudoinverse yourself from the SVD (15 min)

Standardise the four features with the **training** mean and SD, add the column of 1s, take `U, s, Vt = np.linalg.svd(A, full_matrices=False)`, and compute w = V · diag(1/s) · Uᵀy.

Expected singular values: **136.66, 87.49, 83.33, 64.89, 28.05**, so κ = 136.66 / 28.05 = **4.87**. On the raw design, κ = **2.12 × 10⁵** (square it: 4.5 × 10¹⁰, Wednesday's κ(XᵀX)). Standardised weights: intercept **454.431**, AT **−14.764**, V **−2.950**, AP **+0.370**, RH **−2.312** (MW per one SD of each feature).

A neat check: 87.49 = √7654. The column of 1s is perpendicular to the centred feature columns, so it is its own singular direction with length √n.

*Why:* Friday's "rotate, stretch, rotate" picture. Inverting means dividing by each stretch s; a tiny s would blow up noise. Standardising made the smallest stretch 28 instead of 0.42.

Done when: your SVD weights match `pinv` to 1e−10 and you can say why the intercept changed (454.569 → 454.431) while predictions did not.

### Step 5 — Derive: least squares = Gaussian MLE (on paper, 20 min)

Assume each hour's output is the line plus a random error: yᵢ = wᵀxᵢ + εᵢ, with εᵢ ~ N(0, σ²), independent.

1. One hour's probability density: p(yᵢ | w, σ) = (1 / √(2πσ²)) · exp(−(yᵢ − wᵀxᵢ)² / (2σ²)).
2. Independent hours multiply: L(w, σ) = ∏ᵢ p(yᵢ | w, σ).
3. Take logs (products become sums, and the best w does not move):
   log L = −(n/2) · log(2πσ²) − RSS(w) / (2σ²), where RSS(w) = Σ (yᵢ − wᵀxᵢ)².
4. For any fixed σ, the only part that depends on w is −RSS(w)/(2σ²). Making log L as large as possible = making RSS as small as possible. **That is least squares.**
5. Now set the derivative with respect to σ² to zero: −n/(2σ²) + RSS/(2σ⁴) = 0 → **σ̂² = RSS / n**.

Paper check on Step 2's points: RSS = 0.1667, n = 3 → σ̂² = 0.0556. The "unbiased" estimate divides by n − p = 3 − 2 = 1 instead: 0.1667. With n = 3 they differ a lot; with n = 7,654 they don't.

*Why:* your commute. The bus timetable says 40 min; actual trips scatter around it. If small misses are common and big ones rare in a bell-curve way, then the timetable that makes your logbook most probable is the one with the smallest sum of squared misses.

Done when: the five lines are in your notebook in your own handwriting (photo is fine) and you can say which assumption, if broken, breaks the argument.

### Step 6 — Confirm the MLE numerically (20 min)

Write the negative log-likelihood NLL(w, log σ) in NumPy and minimise it with `scipy.optimize.minimize(..., method='BFGS')`, starting from w = 0, σ = 10. Optimise log σ, not σ, so σ stays positive.

Expected: the optimiser's w matches Step 4's standardised weights to about **4e−7**; σ̂ = **4.5709 MW** (= train RMSE, as Step 5 predicts); NLL at the optimum = **22,492.47**. Closed form check: (n/2) · (log(2π · RSS/n) + 1) gives the same. RSS = 159,918.1; unbiased σ = √(RSS/(n − 5)) = 4.5724.

*Why:* a derivation you only believe on paper is a derivation you'll forget. Here a general-purpose optimiser that knows nothing about "least squares" lands on the same weights.

Done when: one printed line comparing the two weight vectors and the two σ values.

### Step 7 — Is the noise really Gaussian? (10 min)

Plot a histogram of the training residuals with the N(0, 4.571²) curve on top, and a Q-Q plot (`scipy.stats.probplot`).

Expected: skew **−0.38**, excess kurtosis **3.58** (a normal curve has 0 and 0). 68.5 % of residuals fall within ±1σ (normal: 68.3 %) and 96.8 % within ±2σ (normal: 95.4 %). 1st/99th percentiles: −9.82 / +10.14 MW.

*Why:* be frank: the residuals are peakier in the middle and have fatter tails than a bell curve, so the Gaussian story is an approximation. The weights are still a good estimate of the average relationship, but a "±2σ = ±9.1 MW" band will be a bit off in the tails. If tails were much heavier (sensor spikes), the MLE under Laplace noise is least *absolute* deviations, which outliers move less (`sklearn.linear_model.QuantileRegressor` at the median).

Done when: one sentence in your README on how Gaussian the noise looks and what that means for error bars.

### Step 8 — Derive: ridge = MAP with a Gaussian prior (on paper, 20 min)

Add a prior belief: each standardised weight wⱼ ~ N(0, τ²), independent. The intercept gets no prior (flat): we have no reason to pull the plant's average output toward 0 MW.

1. Bayes: posterior ∝ likelihood × prior, so log posterior = log L(w) + log p(w) + constant.
2. log p(w) = −‖w‖² / (2τ²) + constant.
3. log posterior = −RSS(w)/(2σ²) − ‖w‖²/(2τ²) + constant.
4. Multiply by −2σ²: maximise the posterior ⇔ minimise **RSS(w) + (σ²/τ²) ‖w‖²**. That is ridge, with **λ = σ²/τ²**.
5. Set the gradient to zero: −2Xᵀ(y − Xw) + 2λw = 0 → **w = (XᵀX + λI)⁻¹ Xᵀy** (on centred y and standardised X, so the intercept is just ȳ).

Read λ = σ²/τ² out loud: noisy data (big σ) or a strong belief that weights are small (small τ) → more shrinkage.

Paper check, one feature, Step 2's points centred: x_c = (−1, 0, 1), y_c = (−1.333, −0.333, 1.667). Σx_c·y_c = 3, Σx_c² = 2. Slope = 3 / (2 + λ): λ = 0 → **1.5** (OLS), λ = 1 → **1.0**, λ = 2 → **0.75**. Prediction at x = 4 (intercept ȳ = 3.333, x̄ = 2): 3.333 + 1.5 · 2 = 6.333 without ridge, 3.333 + 1.0 · 2 = 5.333 with λ = 1.

*Why:* a new batter scores 100 in his first innings. You don't conclude his true average is 100; your prior (most batters average around 30) pulls the estimate down, and the pull fades as he plays more innings. Ridge does the same to weights fitted on little data.

Done when: the five lines are written and the paper check matches `Ridge(alpha=1).fit(x.reshape(-1, 1), y).coef_`.

### Step 9 — Confirm MAP numerically (20 min)

Use σ = 4.5709 from Step 6 and a prior τ = 1 (MW per SD), so λ = σ²/τ² = **20.893**. Minimise the negative log posterior ½·RSS/σ² + ½·‖w‖²/τ² with BFGS on standardised features and centred y; compare with the closed form and with `Ridge(alpha=20.893)`.

Expected MAP weights: AT **−14.550**, V **−3.078**, AP **+0.415**, RH **−2.235** (optimiser vs closed form ≈ 1e−6; closed form vs scikit-learn ≈ 1e−13). Intercept 454.431, the training mean of PE.

Then do it a third way, through Friday's SVD of the standardised features (no intercept column): w = V · diag(s / (s² + λ)) · Uᵀy_c. Singular values **136.66, 83.33, 64.89, 28.05**; shrinkage factors s²/(s² + λ) = **0.9989, 0.9970, 0.9951, 0.9741**.

*Why:* τ = 1 is a strong prior (it says weights are probably within ±2), yet the weights barely moved. With 7,654 hours of evidence the data swamp the prior; the pull is strongest (2.6 %) only along the weakest direction, s = 28.05.

Done when: three weight vectors (optimiser, closed form, SVD) agree, and you can explain why ridge shrinks the smallest-s direction most.

### Step 10 — When does the prior matter? (20 min)

**(a) Full training set, ridge path.** For λ in 0, 1, 10, 100, 1,000, 10,000, fit ridge on standardised features and record test RMSE and ‖w‖:

| λ | AT | V | AP | RH | ‖w‖ | Test RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | −14.764 | −2.950 | 0.370 | −2.312 | 15.24 | 4.5026 |
| 10 | −14.660 | −3.012 | 0.392 | −2.275 | 15.14 | 4.5016 |
| 100 | −13.828 | −3.504 | 0.571 | −1.971 | 14.41 | 4.5081 |
| 1,000 | −9.908 | −5.322 | 1.465 | −0.463 | 11.35 | 4.9256 |
| 10,000 | −4.793 | −4.176 | 1.981 | 1.108 | 6.75 | 8.1130 |

`RidgeCV(alphas=np.logspace(-3, 4, 50))` picks α ≈ **0.19**, test RMSE 4.5026: no meaningful gain. Note how, at large λ, weight moves from AT onto V (they are correlated, r = 0.84) and RH even flips sign: shrinkage spreads credit across correlated features.

**(b) Tiny training sets.** Draw m training rows at random (`rng = np.random.default_rng(0)`, 1,000 repeats per m), standardise with those m rows, fit with λ = 0 and λ = 1, 3, 10, and score on the full test set. Expected mean test RMSE (MW):

| m rows | λ = 0 (OLS) | λ = 1 | λ = 3 | λ = 10 |
| --- | --- | --- | --- | --- |
| 8 | 7.67 | **6.73** | 7.14 | 8.92 |
| 15 | **5.54** | 5.57 | 5.94 | 7.11 |
| 30 | **4.96** | 4.98 | 5.20 | 5.92 |
| 100 | **4.62** | 4.62 | 4.67 | 4.93 |

*Why:* the batter again. After one innings the prior is worth a lot; after a full season it is worth nothing. Honest finding: on CCPP, with 4 strong features, ridge only helps when you have very few rows (8). It earns its keep when features are many, correlated or noisy relative to rows (Week 7's housing data, text features, LLM fine-tuning).

Done when: both tables are in your notebook and you've written one sentence on when you'd reach for ridge.

### Step 11 — Optional: the °F trap, solved by pinv (10 min)

Add AT_F = 1.8·AT + 32 as a sixth feature. Rank = 5 of 6 columns, κ ≈ 1.8 × 10¹⁸, smallest singular value ≈ 5e−14 (zero in practice).

- `pinv` / `lstsq` return the **minimum-norm** solution: AT −27.444, AT_F +14.143 (‖w‖ = 30.9). Effective effect per °C: −27.444 + 1.8 × 14.143 = **−1.986**, the same as Step 3.
- scikit-learn returns a different split (AT −0.468, AT_F −0.843, intercept 481.5) with the same effective −1.986.
- `solve(XᵀX, Xᵀy)` may raise `LinAlgError` or return wild weights depending on your machine (here: intercept −2,420).
- All give test RMSE 4.5026: predictions are pinned, individual weights are not.

*Why:* two salespeople who always work the same shifts: you can measure their joint effect on sales, never how to split the credit. pinv picks the smallest-norm split; ridge (any λ > 0) also gives one stable answer.

### Step 12 — Write the one-page README (10 min)

Use the template below.

## README template

```markdown
# CCPP power output: least squares, MLE and MAP

**Problem.** Predict net output PE (MW) from AT, V, AP, RH (9,568 hourly rows; 80/20 split, seed 42).

**Method.** Linear regression solved by the pseudoinverse (and checked with lstsq, normal
equations, scikit-learn and an SVD built by hand). Derived least squares as Gaussian MLE
and ridge as MAP with a N(0, τ²) prior; confirmed both with a general optimiser.

**Metric.** Test RMSE and R², against a predict-the-mean baseline.

**Result.** Test RMSE ___ MW (baseline ___), R² ___. Each +1 °C of ambient temperature
costs ___ MW. σ̂ (MLE) = ___ MW. Ridge with λ = σ²/τ² = ___ changed the weights by at
most ___ %.

**What I learned.** (2–3 lines: why squared error, what λ means as a prior, when ridge helps.)

**What failed / caveats.** Residuals are not quite Gaussian (skew ___, excess kurtosis ___).
Ridge only helped with ___ rows. (Anything that broke in your code.)
```

## Success criteria

- [ ] Four solvers + your hand-built SVD give the same weights (to 1e−10).
- [ ] Test RMSE ≈ 4.50 MW, R² ≈ 0.930, and the baseline 17.03 MW are reported.
- [ ] Both derivations (Steps 5 and 8) are written out by you, in order, with no step skipped.
- [ ] The BFGS optimiser reproduces the MLE and MAP weights (to 1e−5 or better).
- [ ] You can say in one sentence each: why squared error, what σ²/τ² means, when ridge helps.
- [ ] README written; residual caveats stated honestly.

## Free references

- Bishop, *Pattern Recognition and Machine Learning*, §1.2.5 and §3.1–3.3 (free PDF from Microsoft Research): MLE and MAP for regression.
- Deisenroth, Faisal & Ong, *Mathematics for Machine Learning*, Ch. 9 "Linear Regression" (free at mml-book.github.io).
- scikit-learn user guide: "Linear Models → Ridge regression and classification".
