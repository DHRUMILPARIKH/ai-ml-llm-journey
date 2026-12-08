# Week 2 · Tuesday · Missing data, covariance, Pearson vs Spearman correlation

**Phase 1 · Maths** · 90 min · Reading: Kneusel, *Math for Deep Learning*, Ch 4, printed pp 83–92 (PDF viewer pp 111–120), explained in [book-notes.md](book-notes.md); BITS Pilani course C2 (statistics) · Hands-on: [exercise.ipynb](exercise.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week02-statistics/day2-tue-missing-data-correlation/exercise.ipynb) · Check: [knowledge-check.md](knowledge-check.md)

> "It is a capital mistake to theorize before one has data." — Arthur Conan Doyle, *A Scandal in Bohemia* (1891), spoken by Sherlock Holmes

## Start here: words you need today

Monday covered mean, median, variance, SD, quartiles, IQR, outliers and "robust". New today:

| Term | Plain meaning |
| --- | --- |
| Missing value | A measurement that should be there but isn't (NaN, blank, or a code like −999). |
| Sentinel value | A fake number used to mean "missing", e.g. −1 or −999. Dangerous if not decoded. |
| Imputation | Filling a missing value with a sensible guess. |
| Listwise deletion | Dropping every row that has any gap (`df.dropna()`). |
| Data leakage | Information the model won't have at prediction time sneaking into training. Makes scores look better than reality. |
| Covariance | Average of (x − x̄)(y − ȳ): positive if two variables rise together, negative if one rises as the other falls. Has units. |
| Correlation | Covariance rescaled to a unit-free number between −1 and +1. |
| Linear | Follows a straight line. |
| Monotonic | Always rising (or always falling), even if curved. |
| Rank | A value's position in the sorted list (1st, 2nd, …). |
| Tie | Two or more equal values; they share the average of their ranks. |

## 1. Missing data

### 1a. Why gaps happen: three kinds

The kind of gap decides what's safe to do. Real-life example: a weather sensor on a factory roof.

| Kind | Meaning | Rooftop example | Is dropping / mean-filling OK? |
| --- | --- | --- | --- |
| **MCAR** (missing completely at random) | Gap has nothing to do with any value | Random network packet loss | Unbiased, just wastes data |
| **MAR** (missing at random, given other columns) | Gap depends on *other* recorded columns | Sensor goes offline during scheduled maintenance hours, which you logged | Biased if you ignore the other column; impute *using* it |
| **MNAR** (missing not at random) | Gap depends on the missing value itself | Sensor overheats and stops reporting on very hot days | Biased whatever simple fill you use; needs domain fixes |

You can never fully prove MCAR from the data. Ask *why* the value is missing; that's a conversation with whoever runs the process.

### 1b. What to do about it

| Strategy | How | Use when | Not for |
| --- | --- | --- | --- |
| Drop rows | `df.dropna()` | Few rows affected (< ~5 %), gaps random | Many gaps spread across columns (5 % per column can mean 17 %+ of rows) |
| Drop a column | `df.drop(columns=…)` | A column is mostly empty and not crucial | An important feature |
| Mean fill | `SimpleImputer(strategy='mean')` | Symmetric feature, few random gaps, quick baseline | Skewed data; when you need correct spread or correlations |
| Median fill | `SimpleImputer(strategy='median')` | Skewed feature or outliers | Same weaknesses as mean fill |
| Most-frequent fill | `strategy='most_frequent'` | Categorical columns | Numeric features |
| k-NN fill | `KNNImputer(n_neighbors=5)` | Other features predict the missing one | Huge datasets (slow), unscaled features |
| Model-based | `IterativeImputer` (experimental in scikit-learn) | Several correlated features with gaps | Small data; it's harder to audit |
| Missing indicator | `SimpleImputer(add_indicator=True)` | The *fact* of missingness may carry signal (MNAR) | Never hurts much; consider it by default |
| Let the model handle it | `HistGradientBoostingRegressor` accepts NaN | Tree models | Linear models, neural nets |

**Golden rule: fit the imputer on the training set only**, then apply it to validation and test data. Put it in a `Pipeline` so cross-validation does this for you. Never use the label (target) to fill features.

### 1c. Worked example: mean filling shrinks the spread

Six hourly flow readings: 10, 12, NaN, 14, NaN, 16.

1. Observed values: 10, 12, 14, 16. Mean = 52 / 4 = 13. SD (n − 1) = √(((−3)² + (−1)² + 1² + 3²) / 3) = √(20/3) = 2.58.
2. Fill both gaps with 13: 10, 12, 13, 14, 13, 16. The mean stays 13.
3. New SD = √((9 + 1 + 0 + 1 + 0 + 9) / 5) = √(20/5) = 2.00.

Same sum of squared deviations, but more points to divide by: the spread looks 22 % smaller than it really is. Filled points also sit at the centre regardless of the other columns, which **weakens correlations**. On CCPP with 10 % gaps, corr(AT, PE) fell from −0.948 to −0.901.

### 1d. k-NN imputation in one example

An hour's ambient temperature (AT) is missing, but its exhaust vacuum (V), pressure (AP) and humidity (RH) are known. Find the 5 hours most similar in V, AP and RH; suppose their AT values were 27, 28, 26, 29, 25 °C. Fill with their mean, 135 / 5 = 27 °C. The filled value now reflects the conditions of that hour, unlike a global mean of 19.7 °C.

Distances add up differences across columns, so a column measured in big numbers (AP in mbar, around 1,010) can dominate one measured in small numbers. **Standardise first** (z-scores), impute, then convert back.

**When to use it (k-NN, taught fully in Week 7):** k-NN imputation suits medium-sized tabular data where the missing feature is predictable from the others. For a few random gaps, median filling is simpler and almost as good; for millions of rows, or with a tree model that accepts NaN, skip k-NN.

## 2. Covariance

**Real-life example.** A tea stall records the day's temperature and cups of hot chai sold:

| Temp (°C) | 15 | 20 | 25 | 30 | 35 |
| --- | --- | --- | --- | --- | --- |
| Chai cups | 120 | 100 | 90 | 70 | 50 |

**Equation.** cov(X, Y) = Σ (xᵢ − x̄)(yᵢ − ȳ) / (n − 1)

**Step by step.**

1. Means: x̄ = 125 / 5 = 25 °C; ȳ = 430 / 5 = 86 cups.
2. Deviations: temp −10, −5, 0, 5, 10; chai 34, 14, 4, −16, −36.
3. Products: −340, −70, 0, −80, −360. Sum = −850.
4. cov = −850 / 4 = **−212.5 °C·cups**.

Negative: hot days, fewer cups. But "−212.5 °C·cups" has no intuitive size. Measure temperature in °F and the covariance becomes −382.5 °F·cups, for exactly the same relationship.

**Covariance matrix.** For p features, the p × p table whose (i, j) entry is cov(feature i, feature j). The diagonal holds each feature's variance (cov of a feature with itself). It's symmetric. With centred data matrix X_c (each column minus its mean), C = X_cᵀ X_c / (n − 1). `np.cov(X, rowvar=False)` and `df.cov()` compute this.

**Why use it.** Covariance matrices are the engine of PCA (Week 9), the multivariate normal distribution, Gaussian mixture models, Kalman filters, Mahalanobis-distance anomaly detection and portfolio risk.

**Not for.** Judging *how strong* a relationship is, or comparing pairs with different units. Use correlation for that.

## 3. Pearson correlation r

**Equation.** r = cov(X, Y) / (s_X · s_Y), always between −1 and +1. Unit-free.

**Worked (chai).** s_temp = √(250/4) = 7.906; s_chai = √(2920/4) = 27.019. r = −212.5 / (7.906 × 27.019) = **−0.995**: almost a perfect falling line. In °F, covariance and SD both scale by 9/5, so r stays −0.995.

**Reading r.** Rough guide: |r| < 0.3 weak, 0.3–0.7 moderate, > 0.7 strong. **r²** is the share of one variable's variance a straight line on the other explains: r(AT, PE) = −0.948 → r² = 0.90.

**Why use it.** Quick screen for linear relationships, checking multicollinearity before linear regression, verifying a model's predictions track the truth.

**Not for.** Curved relationships (y = x² on symmetric x gives r = 0), data with a few wild values, or ranks/ordinal data. And never as proof of cause.

## 4. Spearman correlation ρ

**Idea.** Replace each column by its ranks, then compute Pearson on the ranks. Measures any monotonic link.

**Equation (no ties).** ρ = 1 − 6 Σ dᵢ² / (n(n² − 1)), dᵢ = rank(xᵢ) − rank(yᵢ).

**Worked example.** Hours studied 1–6 vs marks 35, 60, 72, 80, 84, 86. Marks always rise but level off. Ranks are identical (1…6 for both), so every d = 0 and ρ = 1 − 0 = **1.0**. Pearson r = 0.924 (the points bend away from a line).

**Robustness on real data.** On CCPP, set 10 PE readings (0.1 % of rows) to 0 MW, as a sensor dropout would: Pearson r(AT, PE) goes from −0.948 to **−0.720**; Spearman goes from −0.944 to **−0.943**. Ten bad points ruined r; ρ barely noticed.

**Why use it.** Ordinal data (ratings, rankings), monotonic-but-curved relationships, data with outliers, feature screening before tree models.

**Not for.** Checking whether a *linear* model will fit (use r), or non-monotonic shapes like a U (both r and ρ ≈ 0; consider mutual information, Friday).

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| Do these two vary together, and in which units? | Covariance | Inputs to PCA or portfolio risk |
| How close to a straight line? | Pearson r | Temperature vs power output |
| Does one always go up when the other does, even if curved or with spikes? | Spearman ρ | Practice hours vs batting average |
| Data are ranks or star ratings? | Spearman ρ | Customer rating vs repeat visits |
| Relationship is U-shaped? | Neither; plot it, use mutual information | Machine efficiency vs load |
| A few gaps, random, skewed feature? | Median fill | Sensor packet loss |
| Gaps in a feature predictable from others? | k-NN (scaled) or iterative imputer | Missing AT, known V/AP/RH |
| Gaps depend on the missing value itself? | Indicator column + domain fix | Sensor dies on hot days |

## Common mistakes

- Testing for NaN with `==` instead of `np.isnan` / `df.isna()`.
- Forgetting sentinel codes (−999) and averaging them as data.
- Counting gaps per column but not rows with any gap.
- Fitting the imputer (or scaler) on the full dataset before the train/test split.
- Filling features using the target/label.
- Reading r ≈ 0 as "independent", or high r as "causes".
- Using the book's `spearman()` on data with ties; use `scipy.stats.spearmanr`.
- Comparing covariances between pairs with different units.
- Running k-NN imputation on unscaled features.

## Free references

- scikit-learn user guide, "Imputation of missing values": https://scikit-learn.org/stable/modules/impute.html
- Stef van Buuren, *Flexible Imputation of Missing Data* (free online): https://stefvanbuuren.name/fimd/
- OpenIntro Statistics (free PDF), correlation chapter: https://www.openintro.org/book/os/
- SciPy docs: `scipy.stats.pearsonr` and `scipy.stats.spearmanr`: https://docs.scipy.org/doc/scipy/reference/stats.html
- Anscombe's quartet (four datasets, same r, very different pictures): `seaborn.load_dataset('anscombe')`
