# Week 2 · Monday · Data types, summary statistics, quantiles, box plots

**Phase 1 · Maths** · 90 min · Reading: Kneusel, *Math for Deep Learning*, Ch 4, printed pp 67–83 (PDF viewer pp 95–111), explained in [book-notes.md](book-notes.md) · Hands-on: [exercise.ipynb](exercise.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week02-statistics/day1-mon-summary-stats/exercise.ipynb) · Check: [knowledge-check.md](knowledge-check.md)

> "The greatest value of a picture is when it forces us to notice what we never expected to see." — John W. Tukey, inventor of the box plot

## Start here: words you need today

| Term | Plain meaning |
| --- | --- |
| Population | Everything you care about (every hour the plant will ever run). You almost never see all of it. |
| Sample / dataset | The part you actually have (9,568 recorded hours). |
| Statistic | One number computed from the sample to describe it (mean, median, SD …). |
| Feature / column | One measured quantity per row (ambient temperature, pressure …). |
| Skew | A lopsided distribution: a long tail on one side. Right skew = long tail of big values (incomes). |
| Outlier | A value far from the rest. Could be an error (sensor glitch) or a real, rare event. |
| Robust | Barely affected by a few extreme values. The median is robust; the mean is not. |
| Degrees of freedom | How many numbers are still free to vary after you've fixed something (like the mean). |

## 1. Four types of data

| Type | Adds | Real-life example | Honest summary |
| --- | --- | --- | --- |
| Nominal | labels | payment mode: cash / card / UPI | counts, mode |
| Ordinal | order | restaurant rating ★ to ★★★★★ | median, percentiles |
| Interval | equal differences | temperature in °C | mean, SD (no ratios) |
| Ratio | true zero | rupees, kg, MW, kelvin | everything |

**Common mistakes.** Averaging ordinal survey codes and calling one "twice" the other. Feeding category IDs (city = 1, 2, 3) to a model as numbers; use one-hot encoding instead. Saying "30 °C is twice as hot as 15 °C" (in kelvin it's 303.15 / 288.15 = 1.05×).

## 2. Centre: mean, median and friends

| Statistic | Formula | Use when | Real-life cue |
| --- | --- | --- | --- |
| Arithmetic mean | x̄ = Σxᵢ / n | data roughly symmetric, no wild values | average daily milk sale |
| Weighted mean | Σwᵢxᵢ, Σwᵢ = 1 | some values count more | GPA by credits; average price per kg over several purchases |
| Geometric mean | (Πxᵢ)^(1/n) | values multiply (growth) | average yearly return of a fund |
| Harmonic mean | n / Σ(1/xᵢ) | averaging rates over equal amounts | average speed there and back; F1 score |
| Median | middle of sorted data | skew or outliers | salaries, house prices, delivery times |

**Worked example (median vs mean).** Monthly salaries in a 10-person office, in ₹ thousand: 25, 28, 30, 30, 32, 35, 38, 40, 45, 300 (the owner). Mean = 603 / 10 = 60.3. Median = (32 + 35) / 2 = 33.5. Nine of ten people earn less than "the average"; the median tells the truth.

**Derivation sketch: why the median minimises absolute error.** Pick a guess c. Moving c up by a tiny amount increases |xᵢ − c| for every point below c and decreases it for every point above. The total stops falling exactly when as many points lie below as above, which is the median. The same argument with squared error gives the mean (set d/dc Σ(xᵢ − c)² = −2Σ(xᵢ − c) = 0, so c = x̄). That's why L2 loss chases the mean and L1 loss chases the median.

## 3. Spread: variance, SD, MAD, SE, IQR

| Measure | Formula | Robust? | Use for |
| --- | --- | --- | --- |
| Range | max − min | no | quick sanity check only |
| Variance (sample) | s² = Σ(xᵢ − x̄)² / (n − 1) | no | maths, theory |
| Standard deviation | s = √s² | no | spread in data units; z-scores |
| MAD | median(|xᵢ − median|) | yes | robust spread; ×1.4826 ≈ SD for normal data |
| IQR | Q3 − Q1 | yes | box plots, Tukey fences |
| Standard error | s / √n | — | how precisely you know the mean |

**Worked example.** Five commutes (minutes): 30, 32, 35, 28, 45.

1. Mean = 170 / 5 = 34.
2. Deviations: −4, −2, 1, −6, 11 (they sum to 0, always).
3. Squares: 16, 4, 1, 36, 121, sum 178.
4. Biased variance 178 / 5 = 35.6; unbiased 178 / 4 = 44.5; s = √44.5 = 6.67 min.
5. Median = 32; absolute deviations from 32: 2, 0, 3, 4, 13 → MAD = 3.
6. SE of the mean = 6.67 / √5 = 2.98 min.
7. Quartiles (NumPy's default linear method): Q1 = 30, Q3 = 35, IQR = 5. Fences: 30 − 7.5 = 22.5 and 35 + 7.5 = 42.5. The 45-minute day is flagged.

**Why n − 1?** The residuals xᵢ − x̄ must sum to zero, so only n − 1 of them are free. Also, x̄ is the point that makes Σ(xᵢ − c)² as small as possible, so deviations from x̄ are systematically a bit smaller than deviations from the true mean μ; dividing by n − 1 instead of n exactly undoes that on average (E[s²] = σ²).

## 4. Quantiles, box plots and three outlier rules

- **Quantile at level q**: the value below which a fraction q of the *sorted* data lies. Not a fraction of the min–max distance.
- **Box plot**: box Q1→Q3, line at the median, whiskers to the furthest data points inside the Tukey fences Q1 − 1.5·IQR and Q3 + 1.5·IQR, dots beyond.

| Rule | Flag if | Strength | Weakness |
| --- | --- | --- | --- |
| z-score | \|x − x̄\| / s > 3 | simple; fine for clean, bell-shaped data | the outliers inflate s and hide themselves ("masking") |
| Tukey fences | outside Q1 − 1.5·IQR … Q3 + 1.5·IQR | robust, no normality needed, matches the box plot | flags many points in long-tailed but valid data |
| Robust z (MAD) | 0.6745·\|x − median\| / MAD > 3.5 | very robust | can flag a lot if MAD is tiny (many repeated values) |

The 0.6745 factor is 1 / 1.4826, which makes the robust z comparable to an ordinary z for normal data. The 3.5 cut-off is the one suggested by Iglewicz and Hoaglin.

**What to do with a flagged point.** Ask: is it *possible*? A negative pressure or 120 % humidity is impossible, so fix or drop it. A record-hot day is possible, so keep it; it may be exactly the case your model most needs to learn.

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| What's a typical value, data clean and symmetric? | mean | average runs per over |
| What's a typical value, data skewed or dirty? | median | typical salary, typical delivery time |
| Average growth over several periods? | geometric mean | yearly return on savings |
| Average of rates over equal work? | harmonic mean | average speed on a round trip |
| How spread out is the data, clean? | SD | variation in bottle fill volume |
| How spread out, with glitches? | IQR or MAD | sensor log with dropouts |
| How sure am I about the average? | SE = s/√n | average fare after n rides |
| Which points are suspicious? | Tukey fences (box plot), robust z | spikes in a meter reading |

## Common mistakes

- Using `np.std(x)` (n) and `df.std()` (n − 1) in the same analysis and wondering why the numbers differ. Pass `ddof=` explicitly.
- Reporting mean ± SD for skewed data (an SD bar that goes below zero for a quantity that can't be negative is the tell).
- Deleting every point a rule flags. Rules find candidates; domain knowledge decides.
- Quoting the SE when you mean the spread of the data, or the SD when you mean the precision of the mean.
- Testing missing values with `x == np.nan` (always False). Use `np.isnan` or `pd.isna`.

## Free references

- NIST/SEMATECH e-Handbook of Statistical Methods, chapter 1 (Exploratory Data Analysis): <https://www.itl.nist.gov/div898/handbook/eda/eda.htm>
- NumPy `quantile` documentation (the nine interpolation methods): <https://numpy.org/doc/stable/reference/generated/numpy.quantile.html>
- Matplotlib `boxplot` documentation (whisker definition): <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.boxplot.html>
- OpenIntro Statistics (free textbook), chapter 2 "Summarizing data": <https://www.openintro.org/book/os/>
