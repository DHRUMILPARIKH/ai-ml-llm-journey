# Week 2 · Thursday · Sampling, CLT, bootstrap, chi-square

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week02-statistics/day4-thu-clt-bootstrap-chisquare/exercise.ipynb)

**Phase 1 · Maths.** Reading: BITS Pilani WILP Course C1 (statistics) is the syllabus item. As a book companion, see [book-notes.md](book-notes.md): Kneusel, *Math for Deep Learning*, Ch 3, "Central Limit Theorem" and "The Law of Large Numbers", printed pp 55–58 (PDF viewer pp 83–86).

Files: [book-notes.md](book-notes.md) · [knowledge-check.md](knowledge-check.md) · [exercise.ipynb](exercise.ipynb)

Yesterday's tests (t-test, confidence interval) quietly assumed that a sample mean behaves like a bell curve. Today you find out **why** that's usually true (the central limit theorem), **when** it isn't (skewed data, small samples), what to do instead (the bootstrap), and how to test data that isn't numbers at all but categories (the chi-square test).

## 0. Words you need today

| Term | Plain meaning |
| --- | --- |
| Population | Every item you care about: all bottles the plant will ever fill, all customers of a shop. |
| Sample | The items you actually measured: 36 bottles pulled off the line. |
| Statistic | A number computed from a sample (sample mean, sample median). |
| Parameter | The true number for the population (μ, σ). Usually unknown. |
| Random sample | Every item had an equal chance to be picked, independently. "i.i.d." = independent and identically distributed. |
| Sampling bias | The way you sampled makes some items more likely to be picked: surveying only customers who answered the phone. |
| Sampling distribution | The distribution of a statistic (say the mean) over many repeated samples of the same size. |
| Standard error (SE) | The standard deviation of the sampling distribution. For a mean: SE = σ/√n (use s for σ in practice). |
| Skewness | Lopsidedness. 0 = symmetric; positive = long tail to the right (incomes, delivery times, fares). |
| With replacement | After picking an item, put it back, so it can be picked again. |
| Contingency table | A count table of two categorical variables, such as sex × survived. Also called a cross-tab. |
| Expected count | The count you'd expect in a cell if the two variables were unrelated. |
| Chi-square (χ²) distribution | The distribution of a sum of squared standard normal values. Its shape is set by the degrees of freedom (df). |

## 1. Sampling and the standard error

**Real-life example.** A bottling plant fills 10,000 bottles a day. You can't measure all of them, so the quality team pulls 16 bottles at random and averages their fill volume. If single bottles vary with σ = 4 ml, how much does that 16-bottle average wobble from day to day?

**Equation:** SE = σ / √n

**Worked calculation.** σ = 4 ml, n = 16 → √16 = 4 → SE = 4/4 = **1 ml**. So on most days (about 95 %) the average lands within ±2 ml (≈ 1.96 × 1) of the true mean. To halve the SE to 0.5 ml you need √n = 8, so n = 64: **four times** the samples for twice the precision. That square root is why precision gets expensive.

**How you sample matters more than how much.**

- **Simple random sample:** every bottle equally likely. The default.
- **Stratified sample:** sample separately from each group (each filling machine, each shift), then combine. Guarantees every group is represented. Scikit-learn's `train_test_split(..., stratify=y)` does exactly this for class labels.
- **Sampling bias** can't be fixed by more data. Only measuring bottles from the morning shift tells you nothing about the night shift, however many you measure. Classic ML version: training a model on data from one plant or one season and deploying it everywhere.

**Why use it.** Every error bar, every A/B test, and every "test accuracy ± x" is built on the SE.

**Not for.** Data where rows aren't independent (a sensor's readings one second apart, the same customer counted 20 times). The real SE is then larger than σ/√n.

## 2. Central limit theorem (CLT)

**Real-life example.** A food-delivery app's single delivery times are skewed: most arrive in 20–30 minutes, a few take 90. Say the times follow an exponential distribution with mean 30 min and SD 30 min. A city manager looks at the **average of 36 deliveries** each hour. What's the chance that hour's average exceeds 40 minutes?

**The theorem.** If you take samples of size n from any distribution with mean μ and finite SD σ, the sample mean x̄ is approximately normal:

x̄ ≈ Normal(mean = μ, SD = σ/√n), and the approximation improves as n grows.

**Worked calculation (CLT approximation).**

1. SE = 30/√36 = 30/6 = 5 min.
2. z = (40 − 30)/5 = 2.0.
3. P(Z > 2.0) = 0.0228, so about **2.3 %** of hours.

**Check against the exact answer.** The sum of 36 exponential times follows a gamma distribution, so the exact probability is computable: `scipy.stats.gamma.sf(40, a=36, scale=30/36)` = **0.0309**, about 3.1 %. The CLT under-estimates this tail by about a quarter, because 36 skewed values still give a slightly skewed mean. Lesson: the CLT is an approximation that gets the **middle** right quickly and the **tails** right slowly. For comparison, the chance that a *single* delivery takes over 40 min is e^(−40/30) = 26 %. Averaging tames the spread a lot.

**CLT vs law of large numbers.** The LLN says one sample's mean gets closer to μ as n grows. The CLT says the means of many samples form a bell of width σ/√n. Both say "more data → better", but only the CLT gives you the shape you need for p-values and confidence intervals.

**Why use it.** It's the reason the t-test, z-test and normal-based confidence intervals work on non-normal data. In ML: error bars on accuracy, the noise in mini-batch gradients (an average of per-example gradients, so roughly normal), and comparing two models' mean scores.

**Not for.**

- Very skewed or heavy-tailed data with small n (incomes, claim sizes, fares): use the bootstrap or a test on the median.
- Statistics that aren't averages, such as the median, the maximum, or a percentile at the edge (the CLT is about means; medians have their own, different behaviour).
- Distributions with infinite variance (Cauchy): the mean never settles.

## 3. The bootstrap

**Real-life example.** You tested battery life on just 8 phones (hours): 18, 21, 22, 24, 25, 26, 28, 40. The median is 24.5 h. How sure are you of that median? There's no simple SE formula for a median, and 8 values are too few to trust the CLT.

**The idea (Efron, 1979).** Treat your sample as a stand-in for the population. Draw a new sample of the **same size, with replacement**, from your data, and compute the statistic. Repeat B = 10,000 times. The spread of those 10,000 values approximates the sampling distribution.

**Algorithm.**

1. For b = 1 … B: draw n indices at random with replacement; compute the statistic on that resample.
2. **SE** ≈ standard deviation of the B values.
3. **Percentile 95 % CI** = 2.5th and 97.5th percentiles of the B values.

**Worked calculation (one resample by hand).** Suppose the random picks give 21, 24, 24, 40, 18, 26, 26, 22. Sorted: 18, 21, 22, 24, 24, 26, 26, 40. With 8 values the median is the mean of the 4th and 5th: (24 + 24)/2 = **24**. Notice 24 and 26 appear twice, and 25 and 28 are left out. On average, a resample leaves out (1 − 1/n)ⁿ of the original values: 34.4 % for n = 8, approaching 1/e ≈ 36.8 % for large n.

**Result with 10,000 resamples (seed 0):** median 95 % CI = **[21, 28] h**, bootstrap SE ≈ 1.9 h. For the mean (25.5 h), the bootstrap CI is [21.75, 30.13] while the t-interval is [19.95, 31.05]. The bootstrap interval is **narrower** here, and that's a known weakness: with very small n, the percentile bootstrap under-states uncertainty because 8 values can't show how wild the population might be. For n ≥ 30 or so the two agree closely (you'll see this on 891 Titanic fares).

**Why use it.** Error bars for anything: a median, a 90th percentile delivery time, a correlation, a model's F1 score or AUC on a test set. In ML, *bagging* and random forests train each tree on a bootstrap resample of the rows. `scipy.stats.bootstrap` does it in one line (with a better "BCa" interval by default).

**Not for.**

- Tiny samples (under ~15): intervals come out too narrow.
- Dependent rows (time series, repeated measures on the same machine): resample whole blocks or whole machines instead ("block bootstrap", "cluster bootstrap").
- Extremes like the maximum: a resample can never exceed your sample's maximum, so the bootstrap fails for it.

## 4. The chi-square test

Chi-square tests work on **counts of categories**, not on measurements.

### 4a. Goodness of fit: does the data match an expected distribution?

**Real-life example.** A board-game shop suspects a die is loaded. 60 rolls give faces 1–6: 5, 8, 9, 8, 10, 20. A fair die would give 10 of each.

**Equation:** χ² = Σ (O − E)² / E, with df = (number of categories − 1)

**Worked calculation.** (O − E) = −5, −2, −1, −2, 0, 10. Squared: 25, 4, 1, 4, 0, 100. Sum = 134. Divide by E = 10: χ² = **13.4**. df = 6 − 1 = 5. The 5 % critical value for df = 5 is 11.07, and 13.4 > 11.07, so reject "fair die" at α = 0.05: p = **0.020**. (`scipy.stats.chisquare([5, 8, 9, 8, 10, 20])`.)

### 4b. Independence: are two categorical variables related?

**Real-life example.** 200 commuters: 100 take the metro, 100 the bus. Arrived on time?

| | On time | Late | Total |
| --- | --- | --- | --- |
| Metro | 90 | 10 | 100 |
| Bus | 70 | 30 | 100 |
| Total | 160 | 40 | 200 |

**Expected count** if mode and lateness were unrelated: E = (row total × column total) / grand total.

**Worked calculation.**

1. Expected: metro on time = 100 × 160 / 200 = 80; metro late = 100 × 40 / 200 = 20. Bus: the same, 80 and 20.
2. Contributions: (90 − 80)²/80 = 1.25; (10 − 20)²/20 = 5.00; (70 − 80)²/80 = 1.25; (30 − 20)²/20 = 5.00.
3. χ² = 1.25 + 5 + 1.25 + 5 = **12.5**.
4. df = (rows − 1)(columns − 1) = 1 × 1 = 1. Critical value 3.84. p = **0.0004**. Strong evidence that lateness depends on the mode.

**The SciPy trap.** `scipy.stats.chi2_contingency(table)` applies the **Yates continuity correction** by default for 2×2 tables, which subtracts 0.5 from each |O − E| before squaring. It returns 11.28 (p = 0.0008), not 12.5. Pass `correction=False` to match the hand calculation. Neither is "wrong", but you must know which one you're reporting.

**Effect size: Cramér's V** = √(χ² / (n × (min(rows, cols) − 1))). For the commuters: √(12.5 / 200) = 0.25. A tiny p-value with a huge n can come with a tiny V, so always report both.

**Why use it.** Is churn related to the customer's plan? Is a defect type related to the shift? Are a feature and the class label related (a quick feature screen before modelling: `sklearn.feature_selection.chi2`)? Is the category mix in this month's data different from last month's (data drift)?

**Not for.**

- Small expected counts. The rule: every expected count ≥ 5 (some allow 80 % of cells ≥ 5 and none below 1). Otherwise use **Fisher's exact test** (`scipy.stats.fisher_exact`) or merge categories.
- Percentages or rates. χ² must be computed on **raw counts**: it depends on the sample size.
- Continuous measurements (use a t-test or Mann-Whitney), or paired data such as the same people before and after (use McNemar's test).

## 5. Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| How much does my sample mean wobble? | SE = s/√n | Average fill of 16 bottles |
| Is the sample mean close enough to normal to use a t-test? | CLT (n large, data not extremely skewed) | Average of 36 deliveries per hour |
| Error bar for a median, percentile, F1 or any statistic without a formula | Bootstrap percentile or BCa CI | Median battery life of 8 phones |
| Do counts match an expected split? | Chi-square goodness of fit | Is this die fair? |
| Are two categorical variables related? | Chi-square test of independence | Metro vs bus × on time vs late |
| Same, but some expected counts < 5 | Fisher's exact test | A rare defect type on a small batch |

## 6. Common mistakes

1. Thinking the CLT makes the **data** normal. It makes the **mean** approximately normal. The data stays as skewed as ever.
2. Using n ≥ 30 as a law. For heavy skew, it's not enough; check by simulation or bootstrap.
3. Bootstrapping without replacement (that just shuffles your data and gives zero spread) or with a different size than n.
4. Running chi-square on percentages, or forgetting SciPy's Yates correction on 2×2 tables.
5. Reading a tiny chi-square p-value as "strong relationship". Check Cramér's V.

## 7. Free references

- OpenIntro Statistics (free PDF), Ch 5 (foundations for inference, CLT) and Ch 6 (chi-square): https://www.openintro.org/book/os/
- SciPy docs: [`bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) · [`chi2_contingency`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2_contingency.html) · [`chisquare`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chisquare.html)
- Seeing Theory (Brown University), interactive CLT and bootstrap: https://seeing-theory.brown.edu/
