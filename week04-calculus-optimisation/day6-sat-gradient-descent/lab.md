# Week 4 · Saturday lab · Gradient descent from scratch

**Phase 1 — Maths** · 3 hours · Datasets: UCI Combined Cycle Power Plant (CCPP, 9,568 hourly rows) for linear regression; Wisconsin breast cancer (569 tumours, 30 features) for logistic regression · Starter notebook: [lab.ipynb](lab.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week04-calculus-optimisation/day6-sat-gradient-descent/lab.ipynb)

> "A journey of a thousand miles begins with a single step." — Laozi, *Tao Te Ching*, chapter 64 (the common English rendering). Gradient descent is exactly this: no map, no shortcut, just one small step downhill, repeated.

## Goal

Write gradient descent yourself in NumPy, in three flavours (**batch**, **mini-batch**, **stochastic**), and prove it works by landing on answers you already trust:

1. On CCPP (linear regression, mean squared error), GD must reach the **closed-form** least-squares weights from Week 3 to 1e−8.
2. On breast cancer (logistic regression, log-loss + a small L2 penalty), where no closed form exists, GD must reach **scikit-learn's** `LogisticRegression` weights to about 1e−6.
3. A **learning-rate sweep** must show the three regimes (too slow, just right, blows up), and you must predict the blow-up point *before* you see it, from Thursday's Hessian eigenvalues.

## Why this lab matters

Everything you trained this week had a formula for the answer. Almost nothing you will train from Week 6 on does: logistic regression, neural networks, transformers and every LLM are fitted by some version of the loop you write today: *compute the gradient, take a small step against it, repeat*. Adam (Week 5 Friday) and the optimisers inside PyTorch are this loop with extra bookkeeping. If you understand why η = 0.41 explodes on CCPP and η = 0.39 is the fastest, you understand most of what "tuning the learning rate" means at any scale.

**When to use it.** Use gradient descent when there is no closed form (logistic regression, neural nets) or when the data are too big to form XᵀX in memory, so you must stream mini-batches. When a closed form is cheap, as on CCPP with 5 weights, `np.linalg.lstsq` is the better tool: exact, instant, no learning rate to tune. Today you use GD on CCPP only because the known answer lets you check your code.

## Words used today

Taught this week: derivative, gradient ∇f, partial derivative, Hessian H, eigenvalues of H, convex, condition number κ = λ_max/λ_min, sigmoid σ(z) = 1/(1 + e⁻ᶻ), logistic loss, log-sum-exp. New today:

| Word | Plain meaning | Everyday picture |
| --- | --- | --- |
| Gradient descent (GD) | w ← w − η·∇L(w), repeated | Walking down a foggy hill: feel the slope under your feet, step the other way |
| Learning rate η (eta) | How big each step is | Stride length: too short and you're out all night; too long and you leap over the valley |
| Iteration / update | One step of w | One stride |
| Batch size B | How many rows you look at to estimate the gradient for one step | Asking 1, 32 or all 7,654 people for directions before each stride |
| Epoch | One full pass over the training rows | Once round the whole shop's stock list |
| Batch GD | B = n: the exact gradient every step | Ask everyone, then take one careful step |
| Stochastic GD (SGD) | B = 1: one random row per step | Ask one passer-by and move at once; noisy but quick |
| Mini-batch GD | 1 < B < n, typically 32–256 | Ask a small crowd: good enough direction, many steps per epoch |
| Shuffle | Reorder the rows randomly each epoch | Shuffle the cards before every round, so no batch is all-summer data |
| Convergence | Steps stop changing the loss (up to a tolerance) | You stop moving because the ground is flat |
| Divergence | The loss grows without bound | Each stride overshoots more than the last |
| Contraction factor ρ | For a quadratic loss, the error shrinks by ρ = max over eigenvalues λᵢ of \|1 − ηλᵢ\| each step | Each step closes this share of the remaining gap |
| Noise floor | With a fixed η, SGD keeps jittering around the minimum instead of settling | A ball on a vibrating table never quite stops |

## Datasets

**CCPP**, UCI id 294: AT ambient temperature (°C), V exhaust vacuum (cm Hg), AP ambient pressure (mbar), RH relative humidity (%), PE net output (MW, the target). Loaded with `ucimlrepo` and cached in your Drive. You can repeat every CCPP step on your own sensor data.

**Breast cancer**, bundled with scikit-learn (`sklearn.datasets.load_breast_cancer`): 569 tumours, 30 measurements of the cell nuclei. Watch the label coding: **1 = benign, 0 = malignant** (357 benign, 212 malignant).

Expected values below were computed with NumPy 2.5, SciPy 1.18 and scikit-learn 1.9. Deterministic numbers should match to the decimals shown. The mini-batch numbers depend on the shuffle; with the exact recipe in Step 5 (`np.random.default_rng(0)` created once, a new `rng.permutation(n)` each epoch, batches taken in order, the last one smaller) they match too. A different shuffle recipe should land within a few per cent.

## Steps

Rule for every step: **derive on paper → code in NumPy → check against the library.**

### Step 0 — Setup, load, split, standardise (10 min)

CCPP: `train_test_split(X, y, test_size=0.2, random_state=42)` → 7,654 train / 1,914 test. Standardise the four features with the **training** mean and SD (`Xtr.std(0)`, i.e. ddof = 0), then add a first column of 1s. Call this design matrix A (7,654 × 5). The closed-form answer, `np.linalg.lstsq(A, ytr)`, is your target:

w* = (454.431, −14.764, −2.950, +0.370, −2.312) · train MSE **20.8934** (RMSE 4.571) · test RMSE **4.5026 MW**

*Why:* GD needs a known answer to be graded against. This is Week 3's answer, so any gap is a bug in your loop, not in the maths.

Done when: w* and the two RMSE values print.

### Step 1 — Gradient descent on paper, one weight (15 min)

Three receipts again: x = (1, 2, 3), y = (2, 3, 5), model ŷ = w·x (no intercept, to keep it to one number).

- Loss L(w) = (1/3) Σ (w·xᵢ − yᵢ)². Derivative: L′(w) = (2/3) Σ xᵢ(w·xᵢ − yᵢ) = (2/3)(14w − 23), using Σx² = 14 and Σxy = 23.
- Best w: L′ = 0 → **w* = 23/14 = 1.6429**.
- Curvature: L″ = 2·14/3 = **9.333** (a constant: the loss is a parabola).
- GD with η = 0.1 from w = 0:
  - step 1: L′(0) = −15.333 → w = 0 + 0.1 × 15.333 = **1.5333**
  - step 2: L′(1.5333) = (2/3)(21.467 − 23) = −1.0222 → w = **1.6356**
  - step 3: **1.6424**, step 4: **1.6428**, step 5: **1.6429**
- The gap to w* shrinks by |1 − η·L″| = |1 − 0.933| = 0.067 each step.
- Now try η = 0.2: factor |1 − 1.867| = 0.867, so w zig-zags 3.067, 0.409, 2.712, 0.716, 2.446, … and converges slowly. η = 0.25: factor 1.333 > 1, so w goes 3.833, −1.278, 5.537, −3.549, 8.566: **diverges**.
- Rule: GD on a parabola converges only if **η < 2/L″ = 0.2143**.

*Why:* the foggy hill. The derivative is the slope under your feet; η is your stride. The curvature L″ tells you how fast the slope changes, so it tells you how long a stride you can take before you jump over the bottom.

Done when: your five hand-computed values for η = 0.1 match a 4-line NumPy loop, and you can say why η = 0.25 fails.

### Step 2 — Batch GD on CCPP (20 min)

Write `gd(A, y, eta, T)` that starts at w = 0 and repeats T times:

g = (2/n) · Aᵀ(Aw − y)  →  w ← w − η·g

(This is Tuesday's gradient of the *mean* squared error; Wednesday's matrix form.) Record the train MSE after every step.

Expected first steps with η = 0.1 (MSE at w = 0 is 206,799.10):

| Step | Gradient g | w after the step | Train MSE |
| --- | --- | --- | --- |
| 1 | (−908.862, 32.371, 29.690, −17.713, −13.309) | (90.886, −3.237, −2.969, 1.771, 1.331) | 132,272.58 |
| 2 | (−727.090, 17.643, 15.987, −8.137, −4.931) | (163.595, −5.001, −4.568, 2.585, 1.824) | 84,642.89 |
| 3 | (−581.672, 10.055, 8.828, −3.285, −0.872) | (221.762, −6.007, −5.451, 2.913, 1.911) | 54,177.18 |

Check: the first intercept gradient is −2 × mean(y_train) = −2 × 454.431 = −908.862, because at w = 0 every prediction is 0.

With η = 0.1, the train MSE is within 1e−6 (relative) of 20.8934 after **317 steps**; after 1,000 steps max |w − w*| = **7.4e−9**.

*Why:* the first steps are almost all intercept: the model must first climb from predicting 0 MW to predicting about 454 MW. Starting the intercept at ȳ instead of 0 is a cheap, common trick (try it).

Done when: after 1,000 steps your w matches `lstsq` to 1e−8.

### Step 3 — Predict, then run, the learning-rate sweep (25 min)

**Predict first, on paper.** For MSE the Hessian is constant: H = (2/n)·AᵀA. Its eigenvalues on standardised CCPP:

**0.2056, 1.1001, 1.8145, 2.0000, 4.8798** → κ = 4.8798 / 0.2056 = **23.7** (Thursday's "about 24").

(The 2.0000 is the intercept direction: the column of 1s is perpendicular to centred features and has (2/n)·n = 2.)

Along each eigen-direction the error is multiplied by (1 − ηλᵢ) every step, just like Step 1. So:

- GD diverges once η > 2/λ_max = 2/4.8798 = **0.4099**.
- The best constant step balances the slowest and the fastest directions: η = 2/(λ_max + λ_min) = **0.3933**, giving ρ = (κ − 1)/(κ + 1) = 0.918.

**Then run it** for η in 0.01, 0.03, 0.1, 0.2, 0.3, 0.39, 0.40, 0.41, 0.42 (up to 20,000 steps), and fill this table:

| η | ρ = max\|1 − ηλᵢ\| | Steps to MSE within 1e−6 of best | Train MSE after 50 steps |
| --- | --- | --- | --- |
| 0.01 | 0.9979 | 3,194 | 27,420 |
| 0.03 | 0.9938 | 1,063 | 451.5 |
| 0.1 | 0.9794 | 317 | 22.23 |
| 0.2 | 0.9589 | 157 | 21.05 |
| 0.3 | 0.9383 | 104 | 20.91 |
| **0.39** | **0.9198** | **84** (fastest) | 20.91 |
| 0.40 | 0.9519 | 166 | 22.66 |
| 0.41 | 1.0007 | never (slow blow-up) | 282.5 |
| 0.42 | 1.0495 | never | 30,600 |

Plot train MSE − 20.8934 against step on a log y-axis for η = 0.01, 0.1, 0.3, 0.39, 0.41 (the left panel of `expected-curves.png` in this folder). On a log axis, a converging run is a straight line falling at slope log ρ.

*Why:* the stride-length story with numbers. Below 0.39 you are too cautious; at 0.40 the steep direction (λ = 4.88) is already zig-zagging (|1 − 0.4 × 4.88| = 0.952); past 0.41 it overshoots further each step. You could predict the cliff from one eigenvalue, without running anything.

Done when: the table is filled, the plot is made, and you can say in one line why the fastest η sits just below the divergence point.

### Step 4 — Same loop, raw features: why scaling matters (10 min)

Rebuild A with the raw features (AT in °C, AP in mbar, …) plus the 1s column.

- Hessian eigenvalues now run from 4.6 × 10⁻⁵ to 2.07 × 10⁶: **κ = 4.5 × 10¹⁰** (Thursday's number).
- The largest safe step is 2/λ_max = **9.66 × 10⁻⁷**. With η = 0.1 the train MSE is 8.9 × 10¹⁵ after one step and grows about 10¹⁰-fold per step until it overflows to `inf`. With η = 1.05 × that limit, train MSE is 2.85 × 10⁹ after 50 steps.
- With η = 0.9 × the limit for **10,000 steps**: train MSE **39.56** (RMSE 6.29) instead of 20.89, and the weights are nowhere near the right ones: intercept 0.00035 (should be 454.569), AP +0.491 (should be +0.062). The model is faking the intercept through AP, whose values sit near 1,013 mbar.

*Why:* the long thin cricket strip from Thursday. The stride must be tiny to survive the steep direction (AP's huge values), so progress along the flat direction (the true intercept) takes billions of steps. Standardising turns the strip into a near-round bowl (κ 24).

Done when: one sentence in your README on what standardising bought you, in steps.

### Step 5 — Mini-batch and stochastic GD on CCPP (25 min)

Write `minibatch_gd(A, y, eta, B, epochs)`:

```
rng = np.random.default_rng(0)        # once, before the loop
for each epoch:
    p = rng.permutation(n)
    for s in range(0, n, B):
        i = p[s:s+B]                    # last batch may be smaller
        g = (2/len(i)) * A[i].T @ (A[i] @ w - y[i])
        w = w - eta * g
    record the FULL train MSE
```

Run 20 epochs for each setting:

| B | η | Updates in 20 epochs | Train MSE ep 1 | ep 5 | ep 20 | Test RMSE | max\|w − w*\| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7,654 (batch) | 0.3 | 20 | 33,130.79 | 48.58 | 21.731 | 4.575 | 2.195 |
| 256 | 0.1 | 600 | 24.47 | 20.950 | 20.920 | 4.511 | 0.127 |
| 32 | 0.01 | 4,800 | 38.34 | 21.015 | 20.904 | 4.506 | 0.079 |
| 1 (SGD) | 0.001 | 153,080 | 21.39 | 20.934 | 20.957 | 4.519 | 0.154 |
| 1 (SGD) | 0.01 | 153,080 | 20.99 | 21.937 | 21.326 | 4.575 | 0.517 |

Plot the first four rows against epoch (right panel of `expected-curves.png`).

Then run SGD (B = 1) for 40 epochs and look at epochs 21–40: with η = 0.01 the train MSE averages **21.73 ± 0.59** (it never settles); with η = 0.001 it averages **21.00 ± 0.10**. That is the noise floor: a smaller η lowers it, at the price of slower progress.

*Why:* asking for directions. Per **epoch** (same amount of data read), the small batches win easily: batch GD has taken 20 careful steps while SGD has taken 153,080 rough ones. Per **update**, batch GD wins: each step is exact. Mini-batch (32–256) is the usual compromise: much less noise than B = 1, many more steps than B = n, and it fills a GPU well (Week 12). Note that none of the mini-batch runs hit w* exactly: with a fixed η they hover near it, and test RMSE (4.506–4.519) is already as good as the closed form (4.503) for all practical purposes.

Done when: the table and plot are in your notebook and you can explain "per epoch vs per update" in one sentence each.

### Step 6 — Logistic regression by GD on breast cancer (25 min)

Split with `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)`: **455 train (285 benign) / 114 test (72 benign)**. Standardise with the training mean/SD, add the 1s column (A is 455 × 31).

Objective (matches scikit-learn's default `C = 1`, which minimises ½‖w‖² + C·Σ log-loss; divide by n·C):

J(w) = (1/n) Σ [ log(1 + e^{zᵢ}) − yᵢ zᵢ ] + (λ/2) Σⱼ≥₁ wⱼ²,  zᵢ = aᵢᵀw,  **λ = 1/n**, intercept not penalised

Gradient (Wednesday's result plus the penalty): ∇J = (1/n) Aᵀ(σ(Aw) − y) + λ·[0, w₁, …, w₃₀]

1. Write J with `np.logaddexp(0, z) - y*z` (Friday's log-sum-exp trick: never `np.log(1 + np.exp(z))`, which overflows for z > 709).
2. **Gradient check** at a random w (`default_rng(0).normal(size=31) * 0.1`) with central differences, ε = 1e−6: relative error ‖num − ana‖ / ‖num + ana‖ ≈ **1e−10**.
3. Sanity values at w = 0: J = ln 2 = **0.693147** (every probability is 0.5); the intercept gradient is 0.5 − 0.6264 = **−0.1264**.
4. Reference: `LogisticRegression(C=1.0, max_iter=10000, tol=1e-12).fit(A[:, 1:], ytr)`. Its objective value is **J = 0.065489**; test accuracy **98.25 %** (112 of 114); test log-loss **0.0779**.
5. Run batch GD from w = 0 for 5,000 steps at η = 0.01, 0.1, 0.5, 1, 2:

| η | J after 100 | after 1,000 | after 5,000 | max\|w − w_sklearn\| at 5,000 |
| --- | --- | --- | --- | --- |
| 0.01 | 0.2452 | 0.10214 | 0.073196 | 0.674 |
| 0.1 | 0.1018 | 0.06855 | 0.065576 | 0.133 |
| 0.5 | 0.0730 | 0.06558 | 0.065489 | 8.2e−4 |
| 1 | 0.0684 | 0.06549 | 0.065489 | 2.4e−6 |
| 2 | 0.0664 | 0.06549 | 0.065489 | 6.4e−7 |

6. Push η further for 1,000 steps: η = 4 still reaches 0.065489; η = 16 wobbles early (J = 0.380 after 10 steps) but ends at 0.06553; η = 32 fails (J = 0.327 after 1,000 steps).

**Why can η go so much higher than the worst-case rule?** The logistic Hessian is (1/n)·Aᵀ diag(pᵢ(1 − pᵢ)) A + λI. At w = 0 every pᵢ(1 − pᵢ) = ¼ (its maximum), so the largest curvature is ¼ · λ_max(AᵀA/n) = **3.33** and the "safe everywhere" step is 2/3.33 = **0.60**. Near the optimum most predictions are confident (p near 0 or 1, so p(1 − p) is tiny) and the largest curvature drops to **0.150**, allowing steps up to about 2/0.150 = **13.4** locally. Unlike MSE, the logistic bowl's shape changes as you walk.

*Why:* a clinic triaging biopsy reports. There is no formula for the best weights, so the only way in is the foggy-hill walk; the library's answer is your proof that you walked to the right place.

Done when: the gradient check passes, and your η = 1 run matches scikit-learn to about 1e−6.

### Step 7 — Mini-batch and SGD for logistic (15 min)

Same shuffle recipe as Step 5 (new `default_rng(0)`), **50 epochs**. Apply the full penalty λ·w in every mini-batch gradient.

| B | η | J after epoch 1 | 10 | 50 | Test accuracy (ep 50) | Test log-loss (ep 50) |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 0.1 | 0.2029 | 0.0915 | 0.0700 | 97.37 % (111/114) | 0.0887 |
| 1 | 0.01 | 0.1322 | 0.0740 | 0.0662 | 98.25 % (112/114) | 0.0810 |

*Why:* with only 455 rows, batch GD is cheap, so mini-batches buy little here. The point is to see that the same loop works unchanged for a different loss: only the gradient line changed.

Done when: both rows are filled and you have compared them with batch GD at the same number of epochs.

### Step 8 — Optional: what goes wrong with no penalty (10 min)

Set λ = 0 and run batch GD at η = 1 for 100, 1,000, 10,000 and 100,000 steps:

| Steps | Train log-loss | ‖w‖ | Train acc | Test acc | Test log-loss |
| --- | --- | --- | --- | --- | --- |
| 100 | 0.0563 | 3.22 | 98.90 % | 97.37 % | 0.0848 |
| 1,000 | 0.0419 | 5.84 | 99.12 % | 98.25 % | 0.0743 |
| 10,000 | 0.0288 | 14.36 | 98.90 % | 96.49 % | 0.1031 |
| 100,000 | 0.0157 | 44.58 | 99.34 % | 92.11 % | 0.3548 |

The training loss keeps falling and the weights keep growing: the classes are almost separable, so the loss can always be lowered a little more by making the model more confident. Test log-loss gets four times worse and test accuracy drops by 5 points: the model has become sure of itself on tumours it gets wrong. The penalty (or stopping early) is what gives the problem a sensible, finite answer. (In scikit-learn ≥ 1.8 "no penalty" is `C=np.inf`; `penalty=None` is deprecated there and is removed in 1.10. Older versions, possibly Colab's, still use `penalty=None`.)

### Step 9 — Write the one-page README (15 min)

Use the template below, put your two figures in it, and commit it next to your notebook.

## README template

```markdown
# Gradient descent from scratch: CCPP and breast cancer

**Problem.** (1) Predict net output PE (MW) of a power plant from AT, V, AP, RH (9,568 hourly rows,
80/20 split, seed 42). (2) Classify 569 tumours as benign/malignant from 30 features (80/20, stratified, seed 42).

**Method.** Batch, mini-batch and stochastic gradient descent written in NumPy. Checked against the
least-squares closed form (CCPP) and scikit-learn LogisticRegression, C = 1 (breast cancer).

**Result.** CCPP: GD matched lstsq to ___ after ___ steps (η = ___). Fastest η = ___; divergence
predicted at η = 2/λ_max = ___ and observed at ___. Raw features: κ = ___, MSE ___ after 10,000 steps.
Breast cancer: matched scikit-learn to ___; test accuracy ___ %, test log-loss ___.

**Batch vs mini-batch vs SGD.** (2 lines: per epoch, per update, noise floor.)

**What I learned.** (2–3 lines: what sets the largest learning rate, why scaling matters,
why logistic tolerates bigger steps near the optimum.)

**What failed / caveats.** (Anything that diverged or broke; the no-penalty run.)
```

## Success criteria

- [ ] Five hand-computed GD steps on the toy parabola match code (Step 1).
- [ ] Batch GD reaches the CCPP closed form to 1e−8 (Step 2).
- [ ] You predicted η_max = 0.41 from the eigenvalues **before** running the sweep, and the sweep confirmed it (Step 3).
- [ ] Raw-feature run shows why scaling matters, in numbers (Step 4).
- [ ] Mini-batch and SGD tables and the epoch plot are done (Step 5).
- [ ] Logistic gradient check ≈ 1e−10, and GD matches scikit-learn to about 1e−6 (Step 6).
- [ ] README written with both figures.

## Free references

- Deisenroth, Faisal & Ong, *Mathematics for Machine Learning*, §7.1 "Optimization Using Gradient Descent" (free at mml-book.github.io).
- Goodfellow, Bengio & Courville, *Deep Learning*, §4.3 and §8.1–8.3 (free at deeplearningbook.org).
- Sebastian Ruder, "An overview of gradient descent optimization algorithms" (2016, arXiv:1609.04747).
- scikit-learn user guide: "Stochastic Gradient Descent" and "Logistic regression".
