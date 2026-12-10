# Book notes · Week 2 · Thursday · Sampling, CLT, bootstrap, chi-square

**Today's plan lists only BITS Pilani WILP Course C1 (statistics).** That's a course in the programme brochure, not a book, so there are no pages to explain from it.

To give you a book section anyway, these notes go back to the pages of Kneusel's *Math for Deep Learning* that underpin today's topic: **Ch 3 "More Probability", sections "Central Limit Theorem" and "The Law of Large Numbers", printed pp 55–58 (PDF viewer pp 83–86).** You saw them briefly in Week 1 Thursday. Today they get a closer look, because the central limit theorem (CLT) is the reason the t-test from yesterday works and the bootstrap from today is needed. The book doesn't cover the bootstrap or the chi-square test. Those are taught in this folder's README.

You don't need to open the book. Every number below was re-run in code (NumPy 2.5, SciPy 1.18).

## 1. Central limit theorem: the statement (p 55)

**The idea.** Draw N values from any distribution and take their mean, m. Repeat many times to get many means m₀, m₁, m₂, … The CLT says the histogram of those means looks more and more like a bell curve (a normal, or Gaussian, distribution), *whatever shape the original data had*. The book gives the usual rule of thumb that N should be at least 30.

**What the book leaves out.** The CLT also says *where* the bell sits and *how wide* it is:

- centre = the population mean μ
- width (standard deviation of the means, the **standard error**) = σ / √N, where σ is the population standard deviation

That second part is the useful one. It's why bigger samples give tighter estimates, and why the standard error formula you met on Monday works.

**Analogy.** One customer's bill at a restaurant can be anything from ₹80 to ₹8,000, so single bills are lopsided. The *average bill of 50 customers* barely moves from day to day, and if you plot that daily average for a year, it's bell-shaped.

**Why it matters for ML.** The test accuracy of a model is an average over test examples (each example is right = 1 or wrong = 0). The CLT is why "accuracy ± 1.96 × standard error" is a fair error bar once the test set is large enough.

## 2. The Beta(5, 2) demonstration (pp 55–56, Figure 3-5)

**The book's example.** The code draws 10,000 sets of 10,000 values from a Beta(5, 2) distribution (lopsided, with its hump near 0.8 and a long tail to the left), takes the mean of each set, and plots the 10,000 means. The histogram is a clean bell centred at about 0.714. The book reports a mean of the means of 0.7142929 for one run and compares it with the exact population mean a/(a + b) = 5/7 = 0.714286.

**Numbers checked.** 5/7 = 0.7142857, so the book's 0.714285 is truncated rather than rounded (trivial). In my run with 2,000 sets of 10,000, the mean of the means was 0.71432 and their standard deviation was 0.00162. The CLT predicts σ/√N = 0.1597/√10,000 = 0.0016, a near-perfect match. So the bell in Figure 3-5 is very narrow: practically everything lies between 0.709 and 0.720.

**Analogy.** A bottling plant whose single bottles vary a lot, but whose *daily average fill* (over 10,000 bottles) is almost exactly the target every day.

**Why it matters for ML.** With N = 10,000 the bell is so narrow that the sample mean is essentially the population mean. That's why big test sets give stable metrics and small ones don't.

## 3. A lopsided discrete distribution (pp 56–57, Figure 3-6)

**The book's example.** A loaded "die" with faces 0, 1, 2, 3, 4 and probabilities 0.1, 0.6, 0.1, 0.1, 0.1. Most draws are 1, with a tail to the right. The means of many sets of draws again form a bell, centred at the weighted average.

**Numbers checked.** Expected value = 0 × 0.1 + 1 × 0.6 + 2 × 0.1 + 3 × 0.1 + 4 × 0.1 = 0 + 0.6 + 0.2 + 0.3 + 0.4 = **1.5**. The book writes the sum without the 0 term, which is fine because it adds nothing. Values 2–4 together have probability 0.3, as the book says.

**Code note.** The book samples with its own "Fast Loaded Dice Roller" package (`fldr`), which isn't a standard install. Use NumPy instead: `rng.choice(5, size=N, p=[0.1, 0.6, 0.1, 0.1, 0.1])`.

**Analogy.** Number of cups of tea a person drinks in a meeting: usually 1, sometimes 0, now and then 2–4. One person's count is lumpy; the average over a 40-person office is close to 1.5 and bell-shaped across days.

**Why it matters for ML.** Many quantities in ML are counts or 0/1 outcomes (clicks, errors, defects). The CLT lets you treat their averages with normal-based tools even though each single value is nothing like a normal.

## 4. The law of large numbers (p 58, Figure 3-7)

**The idea.** As **one** sample grows, its mean gets closer to the population mean. The book contrasts this clearly with the CLT: the law of large numbers (LLN) is about *one* sample growing; the CLT is about the *shape of many sample means*. The demonstration draws samples of size 10, then larger, up to 100 million, from a normal distribution with mean 1, and the sample mean closes in on 1.

**Numbers checked.** `np.linspace(1, 8, 30)` gives exponents from 1 to 8, so sizes 10¹ = 10 up to 10⁸ = 100 million, as the book says.

**Analogy.** A new batsman's average after 2 innings could be 5 or 95. After 150 innings it's very close to his real level. That's the LLN. The CLT adds: across many batsmen of the same true level, their 30-innings averages would form a bell around that level.

**Why it matters for ML.** The LLN is why training on more data and averaging the loss over more examples gives a more reliable estimate. It's also why a mini-batch gradient is a noisy but unbiased estimate of the full gradient.

## Errata and outdated code

| Page | What the book says | What is correct now |
| --- | --- | --- |
| 55 | "It doesn't matter if N is the same each time" | It does matter. Each set's mean has spread σ/√N, so mixing set sizes mixes bells of different widths. With half the sets at N = 30 and half at N = 3,000, the histogram of means was sharply peaked with heavy tails (excess kurtosis 2.7 instead of 0; normality test p ≈ 10⁻⁷⁸). Keep N fixed. |
| 55 | Means approach a Gaussian "regardless of the shape" of the distribution | True only if the distribution has a finite variance. For a Cauchy distribution, the mean of 1,000 values is just as spread out as a single value (IQR −0.94 to 0.98 vs −1 to 1 in my run). Real data with very heavy tails (incomes, file sizes, insurance claims) can need very large N. |
| 55 | Rule of thumb: N ≥ 30 | A rule of thumb only. For strongly skewed data, 30 isn't enough: Titanic fares (skew 4.8) still give means with skew 0.8 at N = 30 (see the notebook). |
| 55 | Code: `np.random.beta(5,2,size=M)` inside a loop, with M used for both the number of sets and the set size | Works, but it's 100 million draws through the legacy API, and using M for both counts hides which is which. Modern version: `rng = np.random.default_rng(0); m = rng.beta(5, 2, size=(n_sets, N)).mean(axis=1)` |
| 56 | `from fldrf import ...`, `from fldr import ...` | Not a standard package. Use `rng.choice(5, size=N, p=[0.1, 0.6, 0.1, 0.1, 0.1])`. The inner comprehension also reuses the loop name `i`, which is harmless in Python 3 but confusing. |
| 58 | Last sample is 10⁸ normal values in one array | That's 800 MB of RAM for one array: slow, and it can crash a small machine. Use up to 10⁷, or draw one long stream and plot the running mean `np.cumsum(x) / np.arange(1, len(x) + 1)`. |

**What today's brief adds beyond the book:** the σ/√N width of the bell, how the CLT can mislead for skewed data (exact vs normal answer for delivery times), the bootstrap, the chi-square tests (goodness of fit and independence, with the Yates correction trap in SciPy), and a CLT simulation on real, skewed Titanic fares.
