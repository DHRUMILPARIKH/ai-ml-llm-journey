# Book notes · Week 2 · Tuesday · Missing data, covariance, Pearson vs Spearman correlation

**Kneusel, *Math for Deep Learning*, Ch 4 "Statistics", sections "Missing Data" and "Correlation" (Pearson and Spearman), printed pp 83–92 (PDF viewer pp 111–120).** The page that starts "Hypothesis Testing" (printed p 92) is tomorrow's reading. Covariance has no section of its own in the book; it hides inside the Pearson formula, so it's taught in [README.md](README.md) and pointed out below. The plan also lists the BITS Pilani course C2 (statistics) for today.

You don't need to open the book. Each section is explained below in plain words, with every number re-checked in code (NumPy 2.x, SciPy 1.1x, scikit-learn 1.x).

## 1. Missing data (pp 83–85)

### 1a. How gaps show up (p 83)

**The idea.** A missing value is a measurement you don't have. Datasets mark it in different ways: `NaN` for floats, an empty string for text, or a "sentinel" number such as −1 or −999 when real values can't be negative. NaN must be tested with `np.isnan`, because `nan == nan` is False. (We met this on Monday.) Detecting gaps is dataset-specific: always read the data dictionary for sentinel codes.

**Analogy.** An attendance register where absent days are left blank in one class and marked "−" in another. Before you can count attendance you must know both codes.

**Why it matters for ML.** Most models (linear models, neural networks, k-NN) crash or silently produce NaN on a single missing value. A −999 that nobody decoded is worse: the model treats it as a real, extreme number.

### 1b. The book's simulated dataset (pp 83–84)

**The idea.** The book builds 1,000 rows with four features drawn from four distributions (uniform, normal, beta, lognormal), then blanks out about 5 % of each column at random positions.

**Checked.** The code draws positions with `np.random.randint(0, N, size=50)`, which samples *with replacement*, so some positions repeat. Columns end up with 47, 47, 49 and 49 NaNs, not 50 (4.8 % overall). More important, and not mentioned: **173 of the 1,000 rows (17.3 %) have at least one gap.** "5 % missing per column" can mean "17 % of rows unusable" if you drop rows.

**Why it matters for ML.** Before deciding to drop rows, count *rows with any gap*, not just the gap rate per column.

### 1c. Drop or fill? (p 84)

**The idea.** If only a few rows in a big dataset have gaps, you can drop them. If many do, dropping wastes data, and worse, if the missingness is linked to the class (say, one machine type is more likely to have a broken sensor), dropping rows biases the dataset.

**Analogy.** A shop's customer survey: if mostly unhappy customers skip the "satisfaction" question, throwing away blank forms makes the shop look better than it is.

**Why it matters for ML.** This is the idea statisticians formalise as MCAR / MAR / MNAR (explained in the README). The book gives the intuition without the names.

### 1d. Look at the distribution, then fill (pp 84–85)

**The idea.** Draw a box plot of each feature, ignoring NaNs (`plt.boxplot` skips them). If a feature is roughly symmetric, fill gaps with the mean; if skewed, use the median.

**The book's Figure 4-5, re-explained.** Uniform feature: symmetric box (mean = median). Normal feature: nearly symmetric. Beta(5, 2) × 3: bunched towards the top of its range. Lognormal: long upper tail, with many points beyond the upper whisker. The book's remark here is a good one: those "outliers" are just the tail of a skewed distribution, so don't delete them blindly.

**The book's fill code, checked.** It finds non-NaN positions with `np.where(np.isnan(x[:,0]) == False)`, takes their median, and writes it into the NaN positions. It works, but `np.where` returns a tuple, so `x[good_idx, 0]` has shape (1, 951) instead of (951,). The clean way is a Boolean mask, `x[~np.isnan(x[:,0]), 0]`, or simply `np.nanmedian(x[:,0])`. The text also calls the variable `i` although the code names it `good_idx` / `bad_idx`.

**The book's numbers, reproduced.** For the beta feature: before filling, mean 2.169986, SD 0.474514; after median-filling, mean 2.173269, SD 0.462957. Both match with the n − 1 SD. Notice the SD *fell*: every filled value sits at the centre, so the spread shrinks. The book says the change is small because only 5 % was filled; true, but the direction of the change is the lesson.

### 1e. The book's conclusion (p 85)

The book says the "safest thing" is to replace gaps with the mean or median, and for labelled data to use the mean or median *of each class*. Both claims need correcting (see the errata table):

- Mean/median filling is the **simplest**, not the safest: it shrinks variance and weakens correlations. On CCPP with 10 % gaps, it pulled corr(AT, PE) from −0.948 to −0.901.
- **Per-class filling uses the label**, which you won't have for new data at prediction time. It also leaks the answer into the features, so validation scores look better than real performance. Fit imputers on the **training features only**.

## 2. Correlation: why we care (pp 85–86)

**The idea.** Two features are *correlated* if they tend to move together: both up (positive) or one up, one down (negative). A correlation coefficient sums that up in one number between −1 and +1.

**The book's example.** Neighbouring pixels in a photo are highly correlated: pick one pixel, and the next one is probably a similar colour. An image without that property looks like TV static.

**The book's claim about classical ML, put in context.** It says highly correlated features "only served to confuse" older models, while deep networks cope. Partly right: strongly correlated inputs make **linear-model coefficients unstable** (multicollinearity, Week 7) and make Naive Bayes double-count evidence. Tree ensembles handle them fine, and correlated features still carry useful information.

**Analogy.** Outside temperature and ice-cream sales rise together; outside temperature and hot-chai sales move in opposite directions.

## 3. Pearson correlation (pp 86–90)

### 3a. What r measures (p 86)

**The idea.** Pearson's r ∈ [−1, +1] measures how well the points fit a **straight line**. +1: perfectly on a rising line. −1: perfectly on a falling line. 0: no *linear* trend.

**Correction.** The book says r near 0 means the features are "possibly" independent and that the exceptions are "not common", so we can treat r ≈ 0 as independence. That's wrong in practice. y = x² for x from −1 to 1 is a perfect relationship, yet r = 0 exactly. U-shapes are common in real work (machine efficiency vs load, error vs model complexity). r ≈ 0 only means "no straight-line trend". Always plot.

### 3b. The formula (p 86, Eq 4.5)

corr(X, Y) = [E(XY) − E(X)E(Y)] / [√(E(X²) − E(X)²) · √(E(Y²) − E(Y)²)]

E(·) means "the average of". In words:

- the **top** is the **covariance** (population version, dividing by n): the average of the product minus the product of the averages. It's equivalent to the average of (x − x̄)(y − ȳ).
- the **bottom** is the product of the two standard deviations (also dividing by n).

So **r = covariance ÷ (SD of X × SD of Y)**. Dividing by the SDs removes the units, which is why r is always between −1 and +1. Whether you use n or n − 1 doesn't matter here, because it cancels top and bottom.

**Analogy.** Covariance is like saying "these two move together by 212 rupee-degrees": true but meaningless. Correlation turns it into a grade from −1 to +1.

### 3c. The book's code and three-feature example (pp 87–89)

**The idea.** `pearson(x, y)` implements Eq 4.5 directly. The book builds x (a noisy rising line), y = random × x (tracks x, noisily) and z = −0.1 × random × x (moves opposite to x).

**Checked.** With the book's seed, pearson gives 0.682852 (x, y), −0.850475 (x, z), −0.565361 (y, z). `np.corrcoef(np.vstack((x, y, z)))` returns the same values in a 3 × 3 matrix: 1s on the diagonal (each feature with itself) and symmetric, because corr(X, Y) = corr(Y, X). All reproduced exactly.

**A hidden trap in the formula.** E(X²) − E(X)² subtracts two huge, nearly equal numbers when the data sits far from zero. With values around 100,000,000 (timestamps, raw counts), the book's `pearson` returns `nan`, while `np.corrcoef` on the same data gives 0.713. Libraries subtract the mean first (centre, then multiply), which avoids this. Use the library, or centre your data first.

### 3d. SciPy's `pearsonr` and the p-value (p 89)

**The idea.** `scipy.stats.pearsonr(x, y)` returns r and a p-value. Today it returns a result object: use `.statistic` and `.pvalue` (indexing `[0]` still works).

**Correction.** The book calls the p-value "the probability of an uncorrelated system producing the calculated correlation value". Precisely: if the true correlation were 0, the p-value is the chance of seeing a correlation **at least this far from 0** in a sample this size. For (x, y), p ≈ 5 × 10⁻¹⁵. p-values are tomorrow's main topic.

### 3e. Pixels really are correlated (pp 89–90)

**The book's example.** In scikit-learn's sample photo `china.jpg` (green channel), row 230 vs row 231 gives r ≈ 0.898; row 230 vs row 400 gives r ≈ −0.276; a row vs random noise gives r ≈ 0.

**Checked.** I get 0.8979295 and −0.2760642 (book: 0.8979360 and −0.276082). The difference in the 5th digit comes from the JPEG decoder version in your Pillow install, not a maths error. The random-vector value depends on an unseeded draw, so yours will differ; it should be close to 0.

**Why it matters for ML.** This neighbourhood correlation is exactly what convolutional networks (Week 13) exploit.

## 4. Spearman correlation (pp 90–92)

### 4a. Ranks (p 90)

**The idea.** Replace each value by its position in the sorted list (its *rank*). The book's example: X = [86, 62, 28, 43, 3, 92, 38, 87, 74, 11] has ranks [7, 5, 2, 4, 0, 9, 3, 8, 6, 1], counting from 0. Checked: correct.

**Analogy.** A cricket points table: the position (1st, 2nd, 3rd …) matters, not by how many points a team leads.

### 4b. The formula (p 90, Eq 4.6)

ρ = 1 − 6 Σ dᵢ² / (n(n² − 1)), where dᵢ = rank(xᵢ) − rank(yᵢ).

The key sentence in the book: **Spearman = Pearson computed on the ranks.** Eq 4.6 is a shortcut for that, valid only when there are no ties. Because ranks only care about order, ρ measures any **monotonic** relationship (always rising or always falling), straight or curved.

### 4c. The book's code (pp 90–91)

**Checked.** `spearman(x, y)` gives 0.694017, −0.895086, −0.641404 for the three pairs, matching `scipy.stats.spearmanr` to the last digit, as the book says.

**Two cautions.** (1) The code ranks by searching with `np.where` inside a loop, which is slow (n² work) and gives **wrong ranks when values repeat**. Real data repeats: CCPP's exhaust vacuum V has only 634 distinct values in 9,568 rows. With ties, Eq 4.6 is off too: for x = [1, 2, 2, 3], y = [1, 3, 2, 4] the book's function gives 0.900; the correct value (SciPy, average ranks) is 0.949. Use `scipy.stats.rankdata` or `spearmanr`. (2) The book does state the no-ties limit; it just doesn't show how often real data breaks it.

### 4d. Ramp vs sigmoid (pp 91–92)

**The book's example.** A straight ramp from −20 to 20 and the S-shaped sigmoid of it: every increase in one is an increase in the other. Pearson = 0.905 (not 1, because the shape isn't a line); Spearman = 1.0 (perfectly monotonic). Checked: 0.905328 and 1.0.

**Analogy.** Hours of practice vs a batter's average: it rises fast, then levels off. Spearman says "more practice always helps" (ρ = 1); Pearson says "not a straight line" (r < 1).

**Why it matters for ML.** For feature screening before classical models, Spearman catches curved-but-monotonic relationships and ignores a few wild values; Pearson tells you whether a *linear* model will see the relationship.

## Errata and outdated code

Each item was checked by running code (NumPy 2.x, SciPy 1.1x, scikit-learn 1.x).

| Page | What the book says | What is correct now |
| --- | --- | --- |
| 83–84 | Code with `np.random.randint(0, N, size=int(0.05*N))` puts NaNs in "5 percent" of the values | `randint` samples with replacement: 47–49 NaNs per column (4.8 %). And 173 of 1,000 rows (17.3 %) have a gap. Use `rng.choice(N, size, replace=False)` for an exact count. |
| 85 | "Here, i first holds the indices…" | The code calls the variables `good_idx` and `bad_idx`. Also `np.where(...)` returns a tuple, so `x[good_idx, 0]` has shape (1, 951). Cleaner: `np.nanmedian(x[:, 0])` and a Boolean mask. |
| 85 | "the safest thing to do is replace the missing data with the mean or median" | Simplest, not safest. It shrinks SD and weakens correlations (CCPP, 10 % gaps: SD(AT) 7.45 → 7.08; corr(AT, PE) −0.948 → −0.901), and it's badly biased when gaps depend on the value itself (MNAR). Consider k-NN / iterative imputation, a missing-indicator column, or models that accept NaN (`HistGradientBoostingRegressor`). |
| 85 | For labelled data, fill with the mean or median of each class | At prediction time the class is unknown, so this can't be applied to new data, and it leaks the label into features (inflated validation scores). Fit imputers on training features only, inside a `Pipeline`. |
| 86 | Features with nonlinear dependence but zero Pearson r are "not common", so r ≈ 0 indicates independence | Wrong in general: y = x² on symmetric x gives r = 0. r ≈ 0 means no *linear* trend only. Plot the scatter. |
| 86 | Highly correlated features "only served to confuse" classical models | Overstated: they destabilise linear-model coefficients and Naive Bayes; tree ensembles cope well. |
| 86–87 | Eq 4.5 implemented as E(XY) − E(X)E(Y) over √(E(X²) − E(X)²) … | Mathematically right, numerically fragile: with data near 10⁸ the book's `pearson` returns `nan`; `np.corrcoef` gives 0.713. Centre the data first or use the library. |
| 89 | p-value = "probability of an uncorrelated system producing the calculated correlation value" | Probability, if the true correlation is 0, of a sample correlation **at least as far from 0** as the one observed. |
| 89 | `stats.pearsonr` returns r and a p-value | Now returns a `PearsonRResult` object: use `.statistic` and `.pvalue` (tuple-style `[0]` still works). `spearmanr` returns a `SignificanceResult`. |
| 89 | china.jpg rows: 0.8979360 and −0.276082 | Current libraries give 0.8979295 and −0.2760642 (JPEG decoder differences; harmless). |
| 90–91 | `spearman()` ranks with `np.where(x[i] == t)[0][0]` | Wrong with repeated values (common in real data; CCPP's V has 634 distinct values in 9,568 rows) and O(n²). Example: [1, 2, 2, 3] vs [1, 3, 2, 4] gives 0.900; correct is 0.949. Use `scipy.stats.rankdata` / `spearmanr`. |
| 83, 87 | `np.random.seed(...)`, `np.random.random(N)` | Legacy global RNG; modern code uses `rng = np.random.default_rng(seed)`. |

**What today's brief adds beyond the book:** covariance as its own idea (with units and the n − 1 version), the MCAR / MAR / MNAR types of missingness, k-NN imputation and why scaling matters for it, the "rows with any gap" count, how imputation weakens correlation, and a demonstration that 10 dropouts in 9,568 rows drag Pearson r from −0.948 to −0.720 while Spearman barely moves — all on real power-plant data (CCPP).
