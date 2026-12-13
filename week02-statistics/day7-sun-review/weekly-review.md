# Week 2 · Sunday · Weekly review: statistics and information theory

Take 30 minutes. Work through the checklist, read the errata, then take the 10-question check. Answers are collapsed at the end.

## 1. Quote

> "When you can measure what you are speaking about, and express it in numbers, you know something about it; but when you cannot measure it, when you cannot express it in numbers, your knowledge is of a meagre and unsatisfactory kind."
> — **William Thomson (Lord Kelvin)**, lecture "Electrical Units of Measurement", 1883

This week was about turning "the plant seems different on humid days" into numbers you can defend, and then checking whether those numbers mean what they seem to.

## 2. Today at a glance

| | |
| --- | --- |
| **Topic** | Weekly review: statistics and information theory (Week 2, Days 1–6) |
| **Phase** | 1 · Maths |
| **Reading** | None new. Optional re-read of the week's book-notes in the repo: MDL Ch 4, printed pp 67–102 (PDF viewer pp 95–130); MDL Ch 3, printed pp 55–58 (PDF viewer pp 83–86); MDL Ch 6, printed pp 144 and 151–153 (PDF viewer pp 172 and 179–181). Summarised in section 3, so you don't need to open the book |
| **Time budget** | 30 min: 10 min checklist · 5 min errata · 15 min knowledge check (10 questions) |

## 3. Review checklist: the week's ideas

Tick a line only if you can explain it out loud in two sentences *and* do the small example without notes. Anything you can't tick: open that day's README in the repo.

### Monday: data types, summary statistics, quantiles, box plots

- [ ] **Four data types**: nominal (labels, like city), ordinal (ordered labels, like a star rating), interval (equal steps, no true zero, like °C), ratio (true zero, like MW or kg). The type decides which averages make sense.
- [ ] **Mean vs median**: the mean is pulled by extreme values; the median isn't. *Real life:* one mansion on a street drags the mean house price up, but the median barely moves.
- [ ] **Spread**: variance, SD (same units as the data), MAD (median absolute deviation, robust), IQR = Q3 − Q1 (the middle 50 %).
- [ ] **Standard error** SE = SD / √n: how much the *mean* would wobble between samples. SD describes the data; SE describes the estimate.
- [ ] **Quantiles** are positions in the *ranked* data, not fractions of the min-to-max distance.
- [ ] **Box plot**: box from Q1 to Q3, median line, whiskers to the most extreme points inside the fences Q1 − 1.5·IQR and Q3 + 1.5·IQR, dots beyond.
- [ ] **Three outlier rules**: IQR fences, |z| > 3, |robust z| > 3.5 (robust z = 0.6745·(x − median)/MAD). They disagree; a flag is a candidate to check, not a row to delete.

### Tuesday: missing data, covariance, Pearson vs Spearman

- [ ] **Three kinds of gaps**: MCAR (completely at random), MAR (depends on other columns you can see), MNAR (depends on the missing value itself, like a gauge that fails when it's very hot).
- [ ] **Mean filling** keeps the average right but shrinks the spread (SD × about √(1 − fraction missing)) and weakens correlations. On CCPP with 10 % gaps: corr(AT, PE) −0.948 → −0.901.
- [ ] **k-NN imputation** fills a gap from similar rows; scale the features first.
- [ ] **No label leakage**: fit imputers on training features only, never by class.
- [ ] **Covariance** = average of (x − x̄)(y − ȳ); its size depends on units, so it's hard to read.
- [ ] **Pearson r** = covariance ÷ (SD_x × SD_y), between −1 and +1, measures *straight-line* fit. r ≈ 0 does **not** mean independent (y = x² on symmetric x gives r = 0).
- [ ] **Spearman ρ** = Pearson on the ranks: measures "move in the same order", robust to outliers. 10 dropout rows in 9,568 dragged Pearson from −0.948 to −0.720; Spearman barely moved.

**When to use it (k-NN imputation):** medium-sized tables where the missing column is predictable from the others. For a handful of random gaps, median filling is nearly as good and simpler; with a tree model that accepts NaN, skip imputation altogether.

### Wednesday: hypothesis tests, t-test, p-values, confidence intervals

- [ ] **Logic**: assume no difference (H₀), ask how surprising the data would be under H₀. The **p-value** is P(data at least this extreme | H₀ true). It is *not* P(H₀ true).
- [ ] **Reject or fail to reject**, never "accept" H₀.
- [ ] **Type I** (false alarm, rate α), **type II** (missed effect), **power** = 1 − P(type II): bigger samples, bigger power.
- [ ] **Welch's t-test**: t = (x̄₁ − x̄₂) / √(s₁²/n₁ + s₂²/n₂); doesn't assume equal variances. Use it by default.
- [ ] **Confidence interval**: estimate ± t* × SE. Width depends on spread and sample size, not on effect size.
- [ ] **Cohen's d** = difference ÷ pooled SD: is the effect big, not just "significant"?
- [ ] **Mann-Whitney U**: rank-based alternative; tests a different null; always state `alternative='two-sided'`.
- [ ] **Peeking**: checking an A/B test every day and stopping at the first p < 0.05 raises the false-alarm rate from 5 % to about 25 %.

### Thursday: sampling, CLT, bootstrap, chi-square

- [ ] **CLT**: means of fixed-size samples pile into a bell centred at μ with width σ/√N, whatever the data's shape, *if* the variance is finite and N is large enough. Skewed data (Titanic fares, skew 4.8) needs N well above 30.
- [ ] **Quadrupling n halves the SE.**
- [ ] **Bootstrap**: resample your own data with replacement many times, recompute the statistic, take the 2.5th and 97.5th percentiles: an error bar without a formula.
- [ ] **Chi-square**: χ² = Σ (O − E)² / E. Goodness of fit (does data match expected shares?) and independence (are two categorical variables related?). Expected count = row total × column total / n.
- [ ] **SciPy trap**: `chi2_contingency` applies the Yates correction on 2×2 tables by default; pass `correction=False` to match the hand calculation.
- [ ] **Cramér's V** turns χ² into a 0–1 strength, because huge n makes everything "significant".

### Friday: entropy, cross-entropy, KL, mutual information

- [ ] **Surprise** of an outcome = −log p. **Entropy** H(P) = −Σ p log p = average surprise. Bits with log₂, nats with ln.
- [ ] **Cross-entropy** H(P, Q) = −Σ p log q: the loss every classifier and LLM minimises. For one example it's −log(probability given to the true class).
- [ ] **KL divergence** D_KL(P‖Q) = Σ p log(p/q) ≥ 0, = H(P, Q) − H(P): the extra surprise from using Q in place of P. Not symmetric, not a true distance.
- [ ] **Zero trap**: q = 0 where p > 0 makes KL infinite. Fix: same bin edges, add a small count to every bin, or use Jensen–Shannon. PSI = KL both ways added.
- [ ] **Mutual information** I(X; Y) = H(Y) − H(Y | X): how many bits knowing X saves you about Y. Catches non-linear links that Pearson misses.

### Saturday: lab, statistical EDA report on CCPP

- [ ] Audit: 9,568 rows, 0 missing, 41 duplicate rows (kept and noted).
- [ ] AP: 88 IQR flags vs 51 |z| flags vs 0 robust-z flags. The disagreement *is* the finding.
- [ ] Imputing 10 % of AT: mean fill RMSE ≈ 7.4 °C, KNN ≈ 2.5 °C.
- [ ] Humid hours look +11.1 MW better (Welch t = 33.7), but inside AT bands the difference is +0.42 (not significant), −3.76 and −1.10 MW: **Simpson's paradox**, with temperature as the confounder.
- [ ] AT band vs high output: χ² = 6,156.5, Cramér's V = 0.80.
- [ ] MI ranking: AT and V on top, but the two estimators swap them, so treat close calls as ties.
- [ ] Seasonal drift KL 4.21 nats vs random-split control ≈ 0.005: always run the control.

### Which one do I pick? (whole week)

| Question | Tool | Real-life cue |
| --- | --- | --- |
| Typical value with outliers around | Median, IQR | House prices on a street with one mansion |
| Which hours are odd? | Robust z or IQR fences, then look | A pressure gauge in a storm |
| A few random gaps | Median fill (+ a missing-flag column) | Register missed one day |
| Gaps predictable from other columns | k-NN or iterative imputer | Temperature guessed from vacuum and humidity |
| Do two numbers move in a straight line? | Pearson r | Temperature vs power output |
| Same order, maybe curved, or outliers? | Spearman ρ | Rank of runs vs rank of balls faced |
| Are two group averages different? | Welch t-test + CI + Cohen's d | New checkout button vs old |
| Skewed data, no trusted formula | Bootstrap CI | Average delivery time with a few very late orders |
| Are two categories linked? | Chi-square independence + Cramér's V | Shift vs defect |
| How uncertain is a variable? | Entropy | How predictable today's weather is |
| How wrong are a model's probabilities? | Cross-entropy | Grading a weather forecaster |
| Has the data moved? | Smoothed KL, PSI or Jensen–Shannon, with a control | This month's payment mix vs last month's |
| Which feature tells most about the target? | Mutual information | Which one question predicts the outcome best |

## 4. Book errata found this week

All from Kneusel, *Math for Deep Learning*. Page offset: printed page = PDF viewer page − 28. Every item was checked by running code during the week (NumPy 2.x, SciPy 1.1x, Matplotlib 3.x). The full explanations are in each day's `book-notes.md`.

| Printed p (PDF p) | What the book says | What is correct now |
| --- | --- | --- |
| 79 (107) | Quantiles are fractions of the distance from min to max | Fractions of the **ranked** data: half of 18…100 is 59, but the median is 68 |
| 79 (107) | Top-quartile count uses `p < q[4]` | Drops every value equal to the max (12 scores of 100 lost; counts sum to 988). Use `<=` for the last group |
| 79 (107) | `np.where` "doesn't like" compound conditions | `np.where((10 <= p) & (p < 90))` works; Python's `and` on arrays is what fails |
| 81–82 (109–110) | Whiskers are 1.5 × IQR long | Whiskers stop at the most extreme data point inside the fences |
| 82 (110) | Matplotlib calls whiskers "fliers" | Fliers are the outlier dots beyond the whiskers |
| 83–84 (111–112) | `randint` puts NaNs in "5 percent" of values | Samples with replacement (≈ 4.8 %); use `rng.choice(N, k, replace=False)` |
| 85 (113) | Variable named `i` in the text | Code calls them `good_idx` / `bad_idx`; `np.where` returns a tuple |
| 85 (113) | Mean/median filling is "the safest thing" | Simplest, not safest: shrinks SD, weakens correlations, biased under MNAR |
| 85 (113) | Fill with the mean of each class | Leaks the label; impossible on new data. Fit imputers on training features only |
| 86 (114) | r ≈ 0 indicates independence; exceptions "not common" | r ≈ 0 means no *linear* trend only (y = x² gives r = 0) |
| 86 (114) | Correlated features "only served to confuse" classical models | Overstated: hurts linear coefficients and Naive Bayes; trees cope |
| 86–87 (114–115) | Eq 4.5 implemented as E(XY) − E(X)E(Y) | Numerically fragile: data near 10⁸ gives `nan`. Centre first or use `np.corrcoef` |
| 89 (117) | p-value = probability of producing "the calculated correlation" | …of a correlation **at least as far from 0**, if the true correlation is 0 |
| 89 (117) | `pearsonr` returns a tuple | Returns a result object: `.statistic`, `.pvalue` |
| 89 (117) | china.jpg values 0.8979360, −0.276082 | Now 0.8979295, −0.2760642 (JPEG decoder; harmless) |
| 90–91 (118–119) | Hand-written `spearman()` ranking | Wrong with ties ([1,2,2,3] vs [1,3,2,4]: 0.900, correct 0.949). Use `rankdata` / `spearmanr` |
| 83, 87 (111, 115) | `np.random.seed`, `np.random.random` | Legacy; use `rng = np.random.default_rng(seed)` |
| 92 (120), Table 4-1 | Group 1: 7th value 87, last 100 | Swapped: the code gives 100 seventh, 87 last |
| 94 (122) | "Rejecting or accepting" H₀ | Reject or **fail to reject** |
| 95 (123) | If the non-parametric test is significant, accept that | Choose the test before seeing results |
| 96 (124) | α = 0.05 rejects "about 30 percent" of true nulls | α = 0.05 rejects 5 % of true nulls (simulated 4.9 %); ~30 % is P(H₀ true \| p ≈ 0.05) |
| 97 (125) | CI is narrow when the effect is large | Width depends on spread and n, not effect size |
| 97 vs 99 (125 vs 127) | Eq 4.9 uses x̄₂ − x̄₁; code uses `a.mean() - b.mean()` | Sign mismatch: pick one order and state it |
| 98 (126) | `normal(...).astype("int32")` gives means 85 and 82 | Truncation lowers values by 0.5 on average; use `np.round` |
| 98 (126) | NumPy/SciPy have no CI function | `ttest_ind(a, b, equal_var=False).confidence_interval()` (SciPy ≥ 1.10) |
| 99 (127) | `t.ppf` is passed α/2 | Code passes 1 − α/2 = 0.975 |
| 99 (127) | Different distributions make both nulls false | Same mean, different shape: t-test null true, Mann-Whitney can still reject |
| 100 (128) | U₁ = n₁n₂ + n₁(n₁ − 1)/2 − R₁ | **n₁(n₁ + 1)/2** |
| 100 (128) | Tie rank = mean of tie rank and next rank | Average of all ranks the ties occupy |
| 100 (128) | `mannwhitneyu` needs ≥ 21 samples | Exact p-values for small samples now; tiny samples just can't reach small p |
| 100 (128), Table 4-2 | U = 997, p = 0.04058 | Now U = 1503, two-sided **p = 0.0812, not significant** (0.04058 was one-sided) |
| 101 (129) | Mann-Whitney more powerful on normal data | Artefact of one-sided p; two-sided, the t-test is equal or better |
| 55 (83) | Doesn't matter if N varies between sets | It does: mixed N mixes bells of different widths (heavy tails) |
| 55 (83) | Means become Gaussian "regardless of the shape" | Needs finite variance (fails for Cauchy); heavy skew needs large N |
| 55 (83) | Rule of thumb N ≥ 30 | Not enough for skewed data (Titanic fares at N = 30: means still skew 0.8) |
| 56 (84) | `from fldrf import ...` | Not a standard package; use `rng.choice(5, size=N, p=[...])` |
| 58 (86) | 10⁸ normal values in one array | 800 MB of RAM; use ≤ 10⁷ or a running mean |
| 144 (172) | KL breaks symmetry | Also breaks the triangle inequality |
| 151 (179) | Formula in log₂, "output is in bits" | `rel_entr` uses ln: printed results are in **nats** (1.1826 nats ≈ 1.71 bits) |
| 152 (180) | `p` is a 12-element vector | `randint(0, 13)` gives 13 values (0–12) |
| 152 (180) | `np.bincount(q)` without a length | Use `minlength=13` or shapes can mismatch |
| 152 (180) | NumPy uses the Mersenne Twister | Legacy API only; `default_rng` uses PCG64 |
| 311 (339), index | "Kullback-Leiber" | Kullback-**Leibler** |

The pattern worth remembering: the book's maths is mostly right, but its statistical *interpretation* (what a p-value or r ≈ 0 means) and its code against current SciPy defaults (one-sided p-values, Yates, result objects) need checking every time.

## 5. Sunday routine (instead of hands-on)

1. **Redo one missed question** from any day's knowledge check this week (each day folder has one). Write the corrected working in your notes. *Why:* the mistake you fix yourself is the one you don't repeat.
2. **Finish the Saturday lab README**, especially Step 6 (the confounder) and Step 9 (drift with a control). [Open the lab in Colab](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week02-statistics/day6-sat-statistical-eda/lab.ipynb).
3. **Push your notebooks** to GitHub (your solutions go in the TODO cells or a `solutions/` folder).

Done = one corrected question in your notes, the lab README committed, and the 10-question check below taken.

## 6. Notes prompts

- In one sentence each, without notes: what a p-value is, and what it is not.
- The humid-hours result flipped sign once temperature was held fixed. Where in your own sensor data could a third variable be doing the same?
- Why is cross-entropy the same thing as "average surprise under the model", and why does a confident wrong answer cost so much?

## 7. Knowledge check: whole week (10 questions, 15 min)

1. **Predict the output (Mon).**
   ```python
   import numpy as np
   x = np.array([2, 3, 3, 4, 100])
   print(x.mean(), np.median(x))
   q1, q3 = np.percentile(x, [25, 75])
   iqr = q3 - q1
   print(iqr, x[(x < q1 - 1.5*iqr) | (x > q3 + 1.5*iqr)])
   ```
2. **Calculation (Tue).** x = [1, 2, 3, 4], y = [2, 4, 5, 9]. Compute the sample covariance (divide by n − 1) and Pearson r.
3. **Pick the method (Tue).** x = 1, 2, …, 10 and y = eˣ. A colleague reports Pearson r = 0.72 and says "only a moderate relationship". What would Spearman give, and what should be reported?
4. **Real-life calculation (Wed).** Checkout version A: mean basket ₹520, SD ₹100, 100 customers. Version B: mean ₹490, SD ₹120, 100 customers. (Work in units of ₹10: means 52 and 49, SDs 10 and 12.) Compute Welch's t. Is the difference significant at α = 0.05? Give the 95 % CI (df ≈ 192, t* ≈ 1.972).
5. **What would go wrong if… (Wed).** The marketing team checks the A/B dashboard every morning and stops the test the first day p < 0.05. What goes wrong, and what should they do instead?
6. **CLT (Thu).** Delivery times have SD 12 minutes. You average 36 deliveries. What is the standard error of the mean, and roughly how wide is a 95 % interval around the sample mean? How many deliveries would halve the SE?
7. **Chi-square by hand (Thu).** Shift × defect counts: day 30 defect / 20 OK, night 20 defect / 30 OK. Compute χ² by hand and its p-value (dof 1). Then: SciPy's `chi2_contingency(table)` prints 3.24 and p = 0.072. Why the difference, and which is "significant"?
8. **Entropy and cross-entropy (Fri).** (a) Entropy in bits of P = [0.5, 0.25, 0.25]? (b) A classifier gives the true class probability 0.8. Cross-entropy loss in nats? What if it had given 0.2?
9. **KL (Fri).** P = [0.5, 0.5] (a fair coin), Q = [0.9, 0.1]. Compute D_KL(P‖Q) and D_KL(Q‖P) in bits. What does the difference tell you?
10. **Interpret the lab (Sat).** You report to your manager: "Humid hours produce 11 MW more power, p ≈ 10⁻²³⁵." What is wrong with that conclusion, what did the stratified analysis show, and what would you report instead?

**Scoring:** 9–10 → start Week 3 as planned · 6–8 → re-read the weak day's README tonight · 0–5 → redo the weak day's book-notes and add 30 min before Monday's session.

## 8. Next week (Week 3: linear algebra): preview

Weeks 1–2 treated one or two columns at a time. Week 3 treats the whole table as one object, a **matrix**, so you can describe, compress and solve with all the columns at once. This is the language every model, from linear regression to a transformer, is written in.

| Day | Topic | Reading | In one beginner line |
| --- | --- | --- | --- |
| Mon | Scalars, vectors, matrices, tensors, broadcasting | MDL Ch 5, printed pp 103–126 (PDF viewer pp 131–154) | A number, a list, a table, a stack of tables: an MNIST image batch is a (N, 28, 28) tensor |
| Tue | Dot product, norms, distance metrics, cosine similarity | MDL Ch 6, printed pp 144–153 (PDF viewer pp 172–181) | How "close" two shopping baskets or two documents are; the maths behind search and recommendations |
| Wed | Determinant, inverse, rank, solving Ax = b | MDL Ch 6, printed pp 128–141 (PDF viewer pp 156–169); BITS C1 maths | Solving many equations at once, like working out the price of each item from several receipts |
| Thu | Eigenvalues/eigenvectors and PCA | MDL Ch 6, printed pp 141–157 (PDF viewer pp 169–185); BITS C2 PCA | Finding the few directions in which your sensors really vary, then dropping the rest |
| Fri | SVD, pseudoinverse, low-rank approximation | MDL Ch 6, printed pp 157–161 (PDF viewer pp 185–189); IITD M3 | Compressing a photo to a handful of patterns; the same idea makes LoRA fine-tuning cheap |
| Sat | Lab: linear-algebra regression + MLE/MAP (GAP) | — | Predict CCPP power with the pseudoinverse; see that least squares is the "most likely" fit under Gaussian noise |

Two words to meet before Monday: a **vector** is an ordered list of numbers (one CCPP row: [AT, V, AP, RH]); a **matrix** is a grid of numbers with rows and columns (the whole CCPP table, 9,568 × 5). Last week's covariance matrix was already one.

<details>
<summary><b>Answers (open after you've tried all 10)</b></summary>

1. Prints `22.4 3.0` then `1.0 [100]`. Q1 = 3, Q3 = 4, IQR = 1, fences 1.5 and 5.5. Only 100 is outside; 2 is above the lower fence 1.5. Note how one value drags the mean to 22.4 while the median stays 3.
2. x̄ = 2.5, ȳ = 5. Deviations: x −1.5, −0.5, 0.5, 1.5; y −3, −1, 0, 4. Products: 4.5, 0.5, 0, 6 → sum 11. Covariance = 11 / 3 = **3.667**. SD_x = √(5/3) = 1.291; SD_y = √(26/3) = 2.944. r = 3.667 / (1.291 × 2.944) = **0.965**.
3. Spearman ρ = **1.0**: y always rises with x, so the ranks match perfectly. Pearson is only 0.72 because the relationship is a curve, not a line. Report Spearman (perfect monotone relationship) and show the scatter plot; if you need a linear model, take log y first (log eˣ = x, so r becomes 1).
4. SE = √(10²/100 + 12²/100) = √2.44 = 1.562. t = (52 − 49) / 1.562 = **1.92**. Two-sided p ≈ **0.056 > 0.05**: fail to reject. 95 % CI = 3 ± 1.972 × 1.562 = **[−0.08, 6.08]** in ₹10 units, i.e. about −₹1 to +₹61. The interval includes 0, which matches the test. Not "no effect": the data can't yet tell; a bigger sample would.
5. Each daily look is another chance for noise to cross 0.05, so the false-alarm rate climbs from 5 % to roughly 25 % (Wednesday's simulation). Fix the sample size in advance from a power calculation and test once at the end (or use a method designed for repeated looks, such as sequential testing with adjusted thresholds).
6. SE = 12 / √36 = **2 minutes**. 95 % interval ≈ mean ± 1.96 × 2 = mean ± **3.92 min** (about 7.8 minutes wide). To halve the SE you need 4× the data: **144** deliveries.
7. Row and column totals are all 50, n = 100, so every expected count = 50 × 50 / 100 = 25. Each |O − E| = 5, each term 25/25 = 1, χ² = **4.0**, p = **0.0455**: significant at 0.05. SciPy applies the **Yates correction** to 2×2 tables by default: (|5| − 0.5)² / 25 = 0.81 per cell, χ² = 3.24, p = 0.072, not significant. Same data, opposite verdict at α = 0.05, so always say which you used (`correction=False` for the hand version). A result this close to the line is weak evidence either way.
8. (a) H = 0.5 × 1 + 0.25 × 2 + 0.25 × 2 = **1.5 bits**. (b) −ln 0.8 = **0.223 nats**; −ln 0.2 = **1.609 nats**, about 7× worse. Confident wrong answers are punished hard.
9. D_KL(P‖Q) = 0.5 log₂(0.5/0.9) + 0.5 log₂(0.5/0.1) = 0.5(−0.848) + 0.5(2.322) = **0.737 bits**. D_KL(Q‖P) = 0.9 log₂(1.8) + 0.1 log₂(0.2) = 0.763 − 0.232 = **0.531 bits**. KL is not symmetric: using a biased-coin model for a fair coin costs more extra surprise than the reverse, because Q gives the real "tails" outcome only 0.1. Check: H(P, Q) = H(P) + D_KL = 1 + 0.737 = 1.737 bits.
10. The +11 MW is real as a raw difference, but humid hours are also cooler (mean AT 16.3 vs 23.0 °C), and cool air drives output. Temperature confounds the comparison. Within equal-size temperature bands the difference is +0.42 MW (p = 0.15, not significant), −3.76 MW and −1.10 MW: at a fixed temperature, humid hours give the same or slightly *less* power. That sign flip is Simpson's paradox. A tiny p-value only says the raw difference isn't noise; it says nothing about the cause. Report the stratified numbers (or a regression of PE on AT and RH together) and state that humidity has at most a small negative effect once temperature is accounted for.

</details>
