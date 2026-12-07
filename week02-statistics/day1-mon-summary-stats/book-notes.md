# Book notes · Week 2 · Monday · Data types, summary statistics, quantiles, box plots

**Kneusel, *Math for Deep Learning*, Ch 4 "Statistics", from the chapter opening to the start of "Missing Data", printed pp 67–83 (PDF viewer pp 95–111).** The plan lists PDF pp 96–111; the one-page chapter opening (printed p 67) is included because it frames everything after it. "Missing Data" (printed p 83 onward) is taught tomorrow.

You don't need to open the book. Each section is explained below in plain words, with every number re-checked in code.

## 0. Chapter opening (p 67)

**The idea.** A *statistic* is any single number computed from a sample (a dataset) that describes it: the average is the simplest one. The chapter's promise: understand your data before you model it, because bad datasets give bad models.

**Analogy.** A doctor reads your blood report (a handful of numbers) before prescribing anything. Summary statistics are the blood report of a dataset.

**Why it matters for ML.** Every preprocessing choice you will make later (scaling, imputing, dropping rows, choosing a loss) is decided by these numbers.

## 1. Types of data (pp 68–69)

**The idea.** Four levels, each adding one property to the one before:

| Type | What it adds | Example | Meaningful operations |
| --- | --- | --- | --- |
| Nominal (categorical) | labels only | eye colour, city, machine ID | equal / not equal, counts, mode |
| Ordinal | an order | survey answers "disagree < neutral < agree", education level | sort, median, percentiles |
| Interval | equal-sized differences | temperature in °C or °F, calendar year | add and subtract, mean, SD |
| Ratio | a true zero | height, age, kelvin, rupees, megawatts | everything, including "twice as much" |

**The book's example, checked.** 40 °F is 4.44 °C and 80 °F is 26.67 °C. In °F the second cup looks "2×" the first; in °C it looks "6×". Same water, two different ratios, so the ratio means nothing on an interval scale. In kelvin (a true zero) the cups are 277.59 K and 299.82 K, a ratio of 1.080, which is a real physical statement. All three numbers check out.

**The book's practical warning (p 69).** If question A averages 2 on a 1–5 survey and question B averages 4, B was rated *higher*, not *twice as high*. Strictly, ordinal data shouldn't be averaged at all; the median is the safe summary.

**Analogy.** Cricket: jersey numbers are nominal (Dhoni's 7 isn't "more" than Kohli's 18 in any sense), batting position is ordinal (No. 3 bats before No. 4, but not "one unit better"), and runs are ratio (50 runs is genuinely twice 25).

**Why it matters for ML.** The type decides how a feature must be encoded and which statistics are honest. Treating a category ID as a number is one of the most common beginner bugs.

## 2. Using nominal data in deep learning (pp 69–70)

**The idea.** If you code red = 1, green = 2, blue = 3, a network will read "blue = 3 × red" and "green is between red and blue", which is nonsense. **One-hot encoding** turns one nominal column with k values into k columns of 0/1: red → [1, 0, 0], green → [0, 1, 0], blue → [0, 0, 1]. Each new column only says "is it this colour or not", which is a fair numeric question.

**Analogy.** A shop's billing form with tick boxes "Cash ☐ Card ☐ UPI ☐" instead of writing "payment mode = 2".

**Why it matters for ML.** You'll use one-hot (`pd.get_dummies`, `sklearn.preprocessing.OneHotEncoder`) on every tabular dataset with categories. The book notes that Keras one-hot encodes class *labels* for the loss; in PyTorch, `nn.CrossEntropyLoss` normally takes integer class indices instead, so you usually don't one-hot the labels yourself.

## 3. Summary statistics: range and mode (p 70)

**The idea.** First thing to do with any new dataset: compute summary statistics. The book's analogy is buying a used car without checking the tyres. The **range** is max − min; the **mode** is the most frequent value, which you usually read off a histogram.

**Why it matters for ML.** `df.describe()` is the first cell of almost every real notebook.

## 4. Means and median (pp 70–74)

### 4a. Arithmetic and weighted mean (pp 70–71)

**The idea.** Arithmetic mean x̄ = (1/n) Σ xᵢ (book Eq 4.1): every value gets weight 1/n. A **weighted mean** x̄ = Σ wᵢ xᵢ with Σ wᵢ = 1 lets some values count more. The book's example is grade point average: each course grade weighted by its credits, wᵢ = cᵢ / Σ cᵢ.

**Worked check.** Grades 9 (4 credits), 7 (2 credits), 8 (3 credits): (9·4 + 7·2 + 8·3) / 9 = 74 / 9 = 8.22, not the plain mean 8.0.

**Why it matters for ML.** Class-weighted losses, sample weights in scikit-learn (`sample_weight=`), and averaging metrics over classes of different sizes are all weighted means.

### 4b. Geometric mean (p 71)

**The idea.** The n-th root of the product of n positive numbers. It's the right average for things that **multiply**, like growth rates.

**Real-life check.** An investment returns +10 %, +20 %, −10 % over three years. The growth factors are 1.10, 1.20, 0.90; their product is 1.188. The geometric mean is 1.188^(1/3) = 1.0591, so the true average return is 5.91 % a year. The arithmetic mean of the returns (6.67 %) overstates it.

**Why it matters for ML.** The book mentions the Matthews correlation coefficient (MCC), which equals the geometric mean of two other metrics, informedness and markedness (up to sign).

### 4c. Harmonic mean and the F1 score (pp 71–72)

**The idea.** The reciprocal of the mean of reciprocals: n / (1/x₀ + … + 1/xₙ₋₁). It's the right average for **rates over the same amount of work**, and it's dragged towards the smaller value.

**Real-life check.** You drive to office at 60 km/h and back the same distance at 40 km/h. Average speed = 2 / (1/60 + 1/40) = 48 km/h, not 50.

**The book's ML link.** F1 = harmonic mean of precision and recall = 2·P·R / (P + R). With P = 0.8 and R = 0.5, F1 = 0.615 (the plain mean would say 0.65). Recall = TP / (TP + FN), precision = TP / (TP + FP).

**The book's opinion, put in context.** The author argues F1 is misleading because it ignores true negatives (TN), and recommends MCC or Cohen's κ. That's a fair point when both classes matter. But F1 is still the standard metric in tasks where true negatives are huge and uninteresting (search, information extraction, rare-fault detection). The honest habit: report the confusion matrix, and quote MCC alongside F1.

### 4d. Median (pp 72–74)

**The idea.** Sort the data; the median is the middle value (or the mean of the two middle values when n is even). The mean depends on the **values**, the median only on their **order**, so one extreme value can drag the mean but barely moves the median.

**The book's example, checked.** X = {55, 63, 65, 37, 74, 71, 73, 87, 69, 44}. Sorted, the middle pair is 65 and 69, so the median = 67. The mean = 638 / 10 = 63.8; the single low value 37 pulls it down. Both correct.

**Income example (p 73).** The book quotes US median family income ≈ $62,000 vs mean ≈ $72,000. Those figures are several years old, so don't reuse them; the lesson still holds: a few very high earners pull the mean above the median, which is why incomes and house prices are reported as medians.

**Figure 4-2 (p 73).** A long right tail pulls the mean (solid line) to the right of the median (dashed). For a perfectly symmetric distribution, such as the normal, mean = median.

**Analogy.** Ten people in a tea stall; a billionaire walks in. The mean wealth in the room explodes; the median hardly changes.

**Why it matters for ML.** Median imputation (tomorrow), robust scalers (`RobustScaler`), and the L1 loss (whose best constant prediction is the median) all lean on this property.

## 5. Measures of variation (pp 74–78)

### 5a. The archer example (p 74)

Two archers can have the same *average* arrow position (the centre) while one is tightly grouped and the other is scattered all over. The mean alone can't tell them apart; you need a measure of spread.

### 5b. Deviation vs variance (pp 74–76)

**The ideas, in the book's order.**

- **Range** = max − min: crude, looks only at the two extremes.
- **Mean deviation** MD = (1/n) Σ |xᵢ − x̄| (Eq 4.2): the natural "average distance from the mean", but the absolute value is awkward in algebra and calculus, so it's rarely used.
- **Biased sample variance** sₙ² = (1/n) Σ (xᵢ − x̄)² (Eq 4.3): mean squared distance from the mean.
- **Unbiased sample variance** s² = (1/(n−1)) Σ (xᵢ − x̄)² (Eq 4.4). Dividing by n − 1 is **Bessel's correction**. Reason: the residuals xᵢ − x̄ always sum to zero, so once you know n − 1 of them the last one is fixed; only n − 1 are free ("degrees of freedom"). Because x̄ is fitted to the same data, deviations from x̄ are slightly smaller than deviations from the true population mean μ, and dividing by n − 1 corrects that.
- **Standard deviation** = square root of the variance, written s (sample) or σ (population). It's in the data's own units, which is why we usually report it.

**Worked check on the book's X.** Biased variance = 199.56, unbiased = 221.73, s = 14.89.

**The book's code (p 76).** With n = 10 random numbers, the two variances differ in the 3rd decimal; with n = 10,000, in the 5th. The book's printed outputs are from unseeded random draws, so your numbers will differ, but the pattern is right: for big datasets n vs n − 1 hardly matters.

**Analogy.** Two pizza shops both average 30-minute delivery. One is always 28–32 min; the other ranges 10–55. The SD is what tells you which one to order from before a cricket match.

**Why it matters for ML.** Standardising features (z = (x − x̄)/s), weight initialisation scales, batch normalisation and "mean ± SD over 5 seeds" in papers all use this.

### 5c. Sidebar: median absolute deviation, MAD (pp 76–77)

**The idea.** MAD = median(|xᵢ − median(x)|). Because it's built from medians, a few extreme values barely move it. The book's one-line implementation `np.median(np.abs(x - np.median(x)))` is correct. For the book's X: median 67, absolute deviations {12, 4, 2, 30, 7, 4, 6, 20, 2, 23}, MAD = 6.5.

**What the book doesn't say.** To put MAD on the same scale as the SD for normal data, multiply by 1.4826. `scipy.stats.median_abs_deviation(x, scale='normal')` does this for you.

**Why it matters for ML.** It's the basis of the "robust z-score" outlier rule you'll use in today's hands-on.

### 5d. Standard error vs standard deviation (pp 77–78)

**The idea.** Take many samples from a population and compute each sample's mean. The **standard error (SE)** is the SD of those means, estimated by SE = s / √n.

- Use the **SD** to describe how spread out the data is.
- Use the **SE** to say how precisely you know the mean.

**The book's ML example.** Train the same network 5 times with different random initialisations and report "mean accuracy ± SE". As you train more models, the SE shrinks as 1/√n.

**Analogy.** The SD is how much individual auto-rickshaw fares vary across the city; the SE is how sure you are of the *average* fare after checking n rides. Check 4× as many rides and the SE halves.

## 6. Quantiles and box plots (pp 78–82)

### 6a. Quantiles and quartiles (pp 78–80)

**The idea.** A q-quantile cuts the sorted data into q groups of equal *count*. The median is the 2-quantile (50th percentile). Quartiles cut into four: Q1 (25 %), Q2 = median (50 %), Q3 (75 %). The 95th percentile is the value 95 % of the data lies below.

**The book's example.** 1,000 synthetic exam scores (`exams.npy` from the book's code repository). `np.quantile(p, [0, .25, .5, .75, 1])` gives 18, 56.75, 68, 78, 100, so the median is 68. `np.percentile(p, [0, 25, 50, 75, 100])` returns the same values using percentages.

**Two corrections (see the errata table).** The book describes the quantile as a fraction of the *distance* from min to max. It isn't: it's a fraction of the *ranked data*. Halfway between 18 and 100 is 59, but the median is 68. And the book's counting code uses `p < q[4]` for the top group, which drops every score equal to the maximum (100): its own counts 250 + 237 + 253 + 248 = 988, so 12 perfect scores went missing.

**The counting trick (p 79).** `((q[1] <= p) & (p < q[2])).sum()` builds two Boolean arrays, combines them with element-wise `&`, and sums (True = 1). That's a pattern you'll use daily. Python's `and` doesn't work on arrays (it raises "truth value of an array … is ambiguous"), which is the real reason you need `&`; `np.where` itself works fine with such a combined condition.

**Analogy.** Lining up 1,000 students by height and putting a flag after the 250th, 500th and 750th. The flags are at *positions*, wherever the heights happen to fall.

### 6b. Box plots (pp 80–82)

**The idea.** A box plot summarises a distribution in five numbers plus outliers:

- the **box** runs from Q1 to Q3; its height is the **IQR** (interquartile range = Q3 − Q1), the spread of the middle 50 %;
- the line inside is the **median**;
- the **whiskers** reach out to the most extreme data points that are still within 1.5 × IQR of the box (the "Tukey fences" Q1 − 1.5·IQR and Q3 + 1.5·IQR);
- points beyond the fences are drawn individually as **possible outliers** (Matplotlib calls *these* "fliers").

The mean isn't shown.

**The book's Figure 4-4, checked.** Exam 1: IQR = 78 − 56.75 = 21.25. Upper fence = 78 + 31.875 = 109.875, but no score exceeds 100, so the whisker stops at 100. Lower fence = 56.75 − 31.875 = 24.875; the whisker stops at the lowest score above that (≈ 26 in the figure), and the few scores near 18–22 are drawn as circles. The box isn't centred between the whiskers, so the scores are skewed, not normal.

**The book's judgement call (p 82).** Those low exam scores are real (a few weak or lazy students), not errors. Only scores below 0 or above 100 would be impossible values. Outliers flagged by a rule are **candidates** for checking, not automatic deletions. Some outliers are exactly the signal you want (a fault, a fraud).

**Analogy.** A box plot of your daily commute: the box is your normal 30–35 minutes; the lone dot at 45 is the day it rained.

**Why it matters for ML.** A grid of box plots, one per feature, is the fastest way to spot scale differences, skew and bad sensor values before training.

## 7. Missing data, first page (p 83)

The section opens: missing values may be coded as NaN, −1, −999 or empty strings, and NaN must be tested with `np.isnan`, because `nan == nan` is False (checked: `a[3] == np.nan` → False, `a[3] is np.nan` → False, `np.isnan(a[3])` → True). The rest of the section, including how to fill gaps, is tomorrow's reading.

## Errata and outdated code

Each item was checked by running code (NumPy 2.x, pandas 2.x, Matplotlib 3.x).

| Page | What the book says | What is correct now |
| --- | --- | --- |
| 79 | `np.quantile`'s values are "fractions of the distance from the minimum value of the array to its maximum"; the 0.5 quantile is "half the distance between the minimum … and its maximum" | Quantiles are fractions of the **ranked** data, not of the min–max distance. With the book's own min 18 and max 100, half the distance is 59, but the median is 68. |
| 79 | Counting code uses `(q[3] <= p) & (p < q[4])` for the top quartile; text says "237 are in [56.75, 68]" | `p < q[4]` excludes every value equal to the max: the book's counts sum to 988, not 1,000 (12 scores of 100 lost). Use `p <= q[4]` for the last group. The interval is half-open: [56.75, 68). |
| 79 | "We can't use NumPy's `np.where` function, as it doesn't like the compound conditional statement" | `np.where((10 <= p) & (p < 90))` works. What fails is Python's `and`/`or` on arrays (ValueError: truth value is ambiguous). |
| 82 | "the whiskers, though Matplotlib calls them fliers" | In Matplotlib, whiskers are `'whiskers'`; **fliers** are the outlier points beyond them (`plt.boxplot` returns a dict with keys whiskers, caps, boxes, medians, fliers, means). |
| 81–82 (Fig 4-4 labels, text) | Whiskers "are 1.5 times the IQR above Q3 or below Q1" | Whiskers end at the most extreme **data point** within Q1 − 1.5·IQR … Q3 + 1.5·IQR. For exam 1 the upper fence is 109.875, yet the whisker stops at 100. |
| 74 | "if the dataset's distribution is far from normal … the median is likely the better statistic" | The real trigger is **skew, heavy tails or outliers**, not non-normality as such. A uniform distribution is far from normal, yet its mean equals its median. |
| 75 | Bessel's correction gives "a less biased estimate" | s² with n − 1 is exactly **unbiased** for σ². Its square root s is still slightly biased (low) for σ. |
| 76 | "Some toolkits, including our beloved NumPy, make it easy to use the wrong formula" | Concretely: `np.var`/`np.std` default to `ddof=0` (divide by n); pandas `.var()`/`.std()` default to `ddof=1` (n − 1). Same data, different answers; always pass `ddof` explicitly. |
| 73 | US median family income ≈ $62,000, mean ≈ $72,000 | These figures are several years old (check current US Census tables before quoting). The point, mean > median for incomes, still holds. |
| 76, 78 | `np.random.random(n)` | Still works, but the legacy global RNG is discouraged. Modern NumPy: `rng = np.random.default_rng(seed); rng.random(n)`. |
| 70 | Keras one-hot encodes class labels for the loss | True for Keras's `categorical_crossentropy`. PyTorch's `nn.CrossEntropyLoss` takes integer class indices, so labels are usually not one-hot encoded. |

**What today's brief adds beyond the book:** the 1.4826 MAD scale factor and the robust z-score rule, the pandas-vs-NumPy `ddof` trap, a balanced view of F1 vs MCC, how box-plot whiskers are really drawn, and all of it measured on real power-plant data (CCPP) instead of synthetic exam scores.
