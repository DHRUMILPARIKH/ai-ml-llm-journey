# Book notes · Week 2 · Wednesday · Hypothesis tests, t-test, p-values, confidence intervals

**Kneusel, *Math for Deep Learning*, Ch 4 "Statistics", section "Hypothesis Testing" to the chapter summary, printed pp 92–102 (PDF viewer pp 120–130).** Page 92 opens with the last lines of yesterday's Spearman section; today starts at the heading "Hypothesis Testing". The plan also lists the BITS Pilani course C1 (statistics) for today.

You don't need to open the book. Each section is explained below in plain words, with every number re-checked in code (NumPy 2.x, SciPy 1.18, scikit-learn 1.9).

## 1. The set-up: two groups of students (p 92, Table 4-1, Figure 4-7)

**The idea.** Fifty students did lectures plus computer exercises (Group 1); fifty did lectures only (Group 2). Did the exercises change final exam scores? Looking at a box plot, Group 1's median is a little higher and its box is narrower. But two random groups of 50 will *never* have identical scores, so "looks different" isn't enough. Hypothesis testing is the tool that asks: "Is this gap bigger than random shuffling of students would usually produce?"

**The book's data, checked.** The scores are simulated (p 98): Group 1 from a normal distribution with mean 85, SD 6; Group 2 with mean 82, SD 7; values cut to whole numbers and capped at 100. With the book's seed, Group 1 has sample mean 85.26 (SD 5.16) and Group 2 has 82.00 (SD 8.09); medians 85 and 82.5. Group 2's table matches the code exactly. Group 1's printed table swaps two entries (the 7th value is 100 in the code, 87 in the table; the last value is 87 in the code, 100 in the table). Harmless for every statistic, but don't be surprised if your array doesn't match the table position by position.

**Analogy.** Two cricket academies' batting averages after one season. Academy A is 3 runs higher. Is A's coaching better, or did A just get a lucky draw of players?

**Why it matters for ML.** Exactly the question you face when model B scores 0.4 % higher accuracy than model A on a test set, or when a new recommendation algorithm shows slightly more clicks in an A/B test.

## 2. Hypotheses (pp 93–94)

**The idea.** You set up two competing statements:

- **Null hypothesis H₀**: "nothing special is going on" — here, the two groups' *population* means are equal, μ₁ = μ₂.
- **Alternative hypothesis Hₐ**: they differ, μ₁ ≠ μ₂.

You then ask how surprising your data would be *if H₀ were true*. Very surprising → reject H₀. Not surprising → **fail to reject** H₀.

The book also restricts itself to **two-sided** tests (you care about a difference in either direction) and lists four assumptions: two independent groups; standard deviations not assumed equal; H₀ about the means; data i.i.d. (each value an independent, fair random draw).

**A precise point the book blurs.** On p 94 it says a test gives "evidence in favor of rejecting or accepting the null hypothesis". In standard practice you never *accept* H₀; you only fail to reject it. A large p-value can just mean your sample was too small to see a real difference (we'll see exactly this with the commute example in the README). The book also describes H₀ both as "same parent distribution" and as "same means": those are different claims (see section 7).

**Analogy.** A court case. H₀ = "innocent". The prosecution must show the evidence would be very unlikely if the person were innocent. A "not guilty" verdict means "not enough evidence", not "proven innocent".

**Why it matters for ML.** When you compare two models, "no significant difference" on 200 test examples does not mean the models are equally good. It may mean 200 examples were too few.

## 3. The t-test (pp 95–96)

### 3a. Parametric tests and the normality assumption (p 95)

**The idea.** The t-test is **parametric**: it assumes something about the shape of the data, namely that it's roughly normal. The book suggests running both the t-test and the Mann-Whitney U test, and trusting the Mann-Whitney result if it says "significant".

**Context the book leaves out.** The t-test really needs the *sample mean* to be roughly normal, not each data point. Thanks to the Central Limit Theorem (tomorrow's topic), the mean of 30–50+ values is close to normal even when the data is skewed, unless there are extreme outliers. And running two tests and believing whichever one says "significant" raises your false-alarm rate. Pick the test **before** looking at the result.

### 3b. Welch's t statistic (p 95)

The book uses **Welch's t-test**, which doesn't assume the two groups have the same variance:

t = (x̄₁ − x̄₂) / √(s₁²/n₁ + s₂²/n₂)

In words: **difference in means ÷ the standard error of that difference**. The bottom is how much the difference would wobble from sample to sample. So t says "how many wobbles apart are the means?" A t of 2.4 means the gap is 2.4 times the typical random wobble.

**Analogy.** A shop's daily sales jump by ₹3,000. Is that news? If daily sales usually swing by ₹10,000, no (t = 0.3). If they usually swing by ₹500, yes (t = 6).

### 3c. Degrees of freedom and the p-value (pp 95–96)

**The idea.** t is compared with a **t-distribution** (a bell curve with heavier tails than the normal; the smaller the sample, the heavier the tails). Which t-distribution depends on the **degrees of freedom** (df). The p-value is the area in both tails beyond ±t. Since a probability distribution's total area is 1, that area is a probability.

The book's definition is right: the **p-value is the probability, assuming H₀ is true, of seeing a difference at least as large as the one observed**. It is *not* the probability that H₀ is true. If p < α (a threshold you chose in advance, usually 0.05), the result is called **statistically significant**.

### 3d. The book's warning about α = 0.05 (p 96)

**The idea.** The book argues 0.05 is too generous and recommends looking for p ≤ 0.001. That spirit is reasonable: a single p ≈ 0.05 is weak evidence, and replication matters.

**Correction.** The book says that, according to Berger & Sellke (1987), with α = 0.05 "about 30 percent of true null hypotheses will be rejected". That's not what the paper shows, and it can't be: α is *defined* as the fraction of true nulls you reject, so with α = 0.05 you reject 5 % of them. (I checked by simulation: 20,000 tests on two groups with equal means rejected 4.9 %.) What Berger & Sellke showed is different: **when you observe p ≈ 0.05**, the probability that H₀ is still true is at least about 30 % under fairly neutral assumptions (prior odds 50/50). A related bound (Sellke, Bayarri & Berger, 2001) gives at least 29 % for p = 0.05, 11 % for p = 0.01 and 1.8 % for p = 0.001. So the conclusion "p = 0.05 is weak evidence" stands; the "30 % of true nulls rejected" wording is wrong.

**Analogy.** A smoke alarm with a 5 % false-alarm rate rings falsely on 5 % of normal days (that's α). But on a day when it *does* ring, the chance there's actually no fire can be much higher than 5 %, especially if fires are rare. These are different questions.

**Why it matters for ML.** "Our new model beats the baseline, p = 0.04" from one run on one split is a hint, not a result. Repeat with other seeds or splits.

## 4. Confidence intervals (pp 96–97)

### 4a. What a CI is (p 96)

**The idea.** A 95 % **confidence interval** for the difference in means gives a range of plausible values for the true difference. If the interval contains 0, "no difference" is plausible, so you can't reject H₀ at α = 0.05.

### 4b. Welch degrees of freedom and the CI formula (pp 96–97, Eqs 4.7 and 4.8)

df = (s₁²/n₁ + s₂²/n₂)² / [ (s₁²/n₁)²/(n₁ − 1) + (s₂²/n₂)²/(n₂ − 1) ]  (Welch–Satterthwaite)

CI = (x̄₁ − x̄₂) ± t₁₋α/₂, df × √(s₁²/n₁ + s₂²/n₂)

In words: **estimate ± (critical t) × (standard error)**. The critical t for 95 % is the value that leaves 2.5 % in each tail. With df = 83 it's 1.989, close to the normal's 1.96.

### 4c. How to read a 95 % CI (p 97)

The book gets this subtle point right: "95 %" describes the *method*. If you repeated the whole experiment many times, about 95 % of the intervals you'd compute would contain the true difference. It isn't a statement that this particular interval has a 95 % chance of containing it.

**Correction.** The book then says "The CI will be narrow when the effect is large". That's wrong. The width is 2 × t-critical × standard error, which depends only on the **spread of the data and the sample sizes**, not on the size of the effect. A big difference with a small, noisy sample gives a *wide* interval (the commute example in the README: difference 3 min, CI −0.2 to 6.2). What *is* true: for the same width, a bigger effect sits further from zero.

The book's last point on p 97 is right: at the same α, the p-value and the CI never disagree. p < 0.05 exactly when the 95 % CI excludes 0.

**Why it matters for ML.** Report "accuracy improved by 1.2 points (95 % CI 0.4 to 2.0)", not just "p = 0.003". The interval shows the size *and* the uncertainty.

## 5. Effect size: Cohen's d (pp 97–98, Eq 4.9)

**The idea.** A p-value tells you whether a difference is *detectable*, not whether it's *big*. With enough data, any tiny difference becomes "significant". **Cohen's d** measures size in units of standard deviation:

d = (x̄₁ − x̄₂) / √( (s₁² + s₂²) / 2 )

Rough guide: 0.2 small, 0.5 medium, 0.8 large.

**Two small fixes.** (1) Eq 4.9 on p 97 writes the top as x̄₂ − x̄₁, but the book's code on p 99 computes `a.mean() - b.mean()` (x̄₁ − x̄₂). Only the sign differs; use the order that makes "positive" mean what you want, and say which. (2) The book says the difference is scaled "by the mean variance"; it's divided by the **square root** of the mean variance (an average standard deviation), which is why d has no units.

**Analogy.** Two petrol pumps differ by 0.1 litre per fill-up. Measured over a million fill-ups the difference is certainly real (tiny p), but nobody's driving across town for it (tiny d).

**Why it matters for ML.** Cohen's labels are for social-science experiments. In business, a "tiny" d can matter at scale (see the hands-on: a 0.8-percentage-point retention gain is d ≈ 0.02 but means thousands of extra players). Always translate the effect back into real units.

## 6. The book's worked example (pp 98–99)

**The code.** `ttest_ind(a, b, equal_var=False)` runs Welch's test; without `equal_var=False` you get Student's t-test, which assumes equal variances. The book writes its own `CI` function because "NumPy and SciPy don't include one".

**Checked.** Everything reproduces exactly:

| Quantity | Book | Re-run |
| --- | --- | --- |
| t | 2.40234 | 2.402340 |
| p | 0.01852 | 0.018517 |
| Welch df | (not printed) | 83.18 |
| critical t (97.5 %) | (not printed) | 1.98890 |
| 95 % CI | [0.56105, 5.95895] | [0.561047, 5.958953] |
| Cohen's d | 0.48047 | 0.480468 |

Step by step: difference in means 85.26 − 82.00 = 3.26; standard error √(5.158²/50 + 8.091²/50) = 1.3570; t = 3.26 / 1.3570 = 2.402; CI = 3.26 ± 1.9889 × 1.3570 = 3.26 ± 2.699 = [0.561, 5.959].

**What's outdated.** SciPy now *does* give the interval: `ttest_ind(...).confidence_interval()` (SciPy ≥ 1.10) returns the same [0.5610, 5.9590], and the result object carries `.df`. The book's comment that `stats.t.ppf` is passed "the α/2 value" is a slip: the code passes 1 − α/2 = 0.975.

**A hidden bias in the simulation.** `.astype("int32")` chops off the decimals (77.9 → 77), so every simulated score is, on average, 0.5 lower than the normal draw. Both groups lose 0.5, so the *difference* isn't affected. Use `np.round(...)` if you want the stated means.

**The book's interpretation.** p = 0.019 is called "a weak result", and the CI is called wide ("not particularly robust"). Fair: with 50 per group, the true difference could be anywhere from about half a mark to six marks.

## 7. The Mann-Whitney U test (pp 99–100)

### 7a. Non-parametric tests (p 99)

**The idea.** A **non-parametric** test makes no assumption about the shape of the distribution. Mann-Whitney U (also called the Wilcoxon rank-sum test) works on **ranks**, like Spearman yesterday, so outliers and skew don't bother it.

**Its null hypothesis.** If you pick one random value from each group, each group is equally likely to have the larger one: P(X > Y) = 0.5.

**Correction.** The book says that if the two groups come from different parent distributions, *both* nulls (the t-test's and Mann-Whitney's) are false. Not necessarily. Two distributions can differ in shape but share a mean: then the t-test's H₀ (equal means) is true. In a check with 2,000 values from a normal(0, 1) and 2,000 from a shifted exponential with mean 0, Welch gave p = 0.066 while Mann-Whitney gave p = 0.0018, because the medians differ even though the means don't. The two tests answer different questions.

### 7b. Computing U (p 100)

Pool both groups, rank everything from 1 (smallest), giving tied values the **average** of the ranks they occupy. Sum the ranks in each group: R₁, R₂. Then

U₁ = n₁n₂ + n₁(n₁ **+** 1)/2 − R₁, U₂ = n₁n₂ + n₂(n₂ + 1)/2 − R₂, and U₁ + U₂ = n₁n₂.

**Typo in the book.** The book prints n₁(n₁ **−** 1)/2. With that version, the 85-vs-82 example gives U = 947, not the 997 the book reports. With "+1" you get 997. (Rank sums: R₁ = 2,778, R₂ = 2,272; U = 2,500 + 1,275 − 2,778 = 997.)

**The book's tie rule** ("the mean between the tie value rank and the next rank value") is only right for a pair. In general, tied values get the average of *all* the ranks they occupy: three values tied for ranks 4, 5, 6 all get 5.

**Analogy.** Line up all 100 students by score. If the exercises don't matter, Group 1 students should be sprinkled evenly through the line. U counts, over all 2,500 Group-1/Group-2 pairs, how many times the Group-2 student scored higher.

### 7c. The "at least 21 samples" rule (p 100)

**Outdated.** Old SciPy used a normal approximation and warned below about 20 per group. Current SciPy (`method='auto'`) computes the **exact** p-value for small samples without ties. The real small-sample issue is different: with 3 vs 3 values, even complete separation gives p = 0.1, the smallest two-sided p possible. Small samples simply can't produce small p-values.

### 7d. The book's results, re-run (p 100, Table 4-2) — an important change

The book reports (U = 997, p = 0.04058) and says the p-value is "barely below" 0.05.

**With current SciPy the same call prints (U = 1503.0, p = 0.0812).** Two things changed:

1. **Which U is returned.** SciPy now returns R₁ − n₁(n₁ + 1)/2 = 1,503, the number of pairs where Group 1 wins, rather than the smaller of the two U values (997, the pairs where Group 2 wins; the book's formula labels this U₁). 1,503 + 997 = 2,500 = n₁n₂, so they carry the same information.
2. **The p-value is now two-sided by default.** The book's 0.04058 is exactly the **one-sided** p-value (`alternative='greater'`); older SciPy defaulted to a one-sided result. Two-sided, the right choice for the book's own stated plan (p 94), is 0.0812: **not significant at 0.05.**

Table 4-2 re-run with two-sided p:

| Means | Book (old SciPy) | Now (`mannwhitneyu(a, b)`) | Welch t-test (unchanged) |
| --- | --- | --- | --- |
| 85 vs 83 | U = 1104.5, p = 0.15839 | U = 1395.5, p = 0.3168 | t = 1.66543, p = 0.09959 |
| 85 vs 82 | U = 997.0, p = 0.04058 | U = 1503.0, p = 0.0812 | t = 2.40234, p = 0.01852 |
| 85 vs 81 | U = 883.5, p = 0.00575 | U = 1616.5, p = 0.0115 | t = 3.13925, p = 0.00234 |

So the book's own advice ("if the non-parametric test says significant, believe it") would now lead to the opposite call on the 85-vs-82 row. Lesson: always pass `alternative='two-sided'` explicitly, so your code means the same thing in every SciPy version.

## 8. p-values versus sample size (p 101, Figure 4-8)

**The idea.** Means 85 vs 84 (a difference of 1 mark): with 50 students per group the average p-value is large; with 1,000 per group it's small. Big samples detect small differences. But at 1,000 per group the effect is still small: the book says d ≈ 0.13. (My re-run gives d ≈ 0.15 on average; theory with SDs 6 and 7 gives 1/√42.5 = 0.153. Either way, "small".)

**Correction.** The book says it's "interesting" that Mann-Whitney's p-values came out *lower* than the t-test's on normal data, against conventional wisdom. That's almost certainly the same one-sided p-value issue: one-sided p-values are about half the two-sided ones. Re-running 200 experiments per size with two-sided p-values: n = 50: Welch 0.44, Mann-Whitney 0.45; n = 200: 0.22 vs 0.22; n = 1,000: 0.015 vs 0.018. On normal data the t-test is slightly *more* powerful, as conventional wisdom says.

**Analogy.** Weigh two bags of rice that differ by 5 grams. A kitchen scale can't tell them apart; a lab balance can. The lab balance doesn't make 5 grams matter more.

**Why it matters for ML.** With 1 million users in an A/B test, nearly everything is "significant". Decide in advance the smallest effect worth acting on.

## 9. Chapter summary (p 102)

A one-page recap of Chapter 4: data types, summary statistics, box plots, missing data, correlation, and the two hypothesis tests. Nothing new; Chapter 5 (linear algebra) starts next week.

## Errata and outdated code

Each item was checked by running code (NumPy 2.5, SciPy 1.18).

| Page | What the book says | What is correct now |
| --- | --- | --- |
| 92 (Table 4-1) | Group 1 list: 7th value 87, last value 100 | The book's own code gives 100 as the 7th value and 87 as the last (two entries swapped). No statistic changes. |
| 94 | Testing gives evidence for "rejecting or accepting" H₀ | You reject or **fail to reject** H₀; a large p-value is not evidence that H₀ is true. |
| 95 | Use both tests; if the non-parametric one says significant, accept that | Choose the test before seeing results. Picking whichever test is significant inflates false alarms. Mann-Whitney also tests a different null. |
| 96 | With α = 0.05, "about 30 percent of true null hypotheses will be rejected" (Berger & Sellke 1987) | α = 0.05 rejects 5 % of true nulls by definition (simulated: 4.9 %). The ~30 % is the minimum probability that H₀ is true **given** you observed p ≈ 0.05 (50/50 prior). |
| 97 | "The CI will be narrow when the effect is large" | CI width depends on data spread and sample size, not on effect size. |
| 97 vs 99 | Eq 4.9 numerator x̄₂ − x̄₁; code uses `a.mean() - b.mean()` | Sign mismatch; pick one order and state it. Denominator is √(mean variance), not "the mean variance". |
| 98 | `np.random.normal(85,6,50).astype("int32")` gives means 85 and 82 | Truncation lowers every value by 0.5 on average. Use `np.round`. Legacy `np.random.seed`; modern code uses `np.random.default_rng(seed)`. |
| 98 | "NumPy and SciPy don't include" a CI function | SciPy ≥ 1.10: `ttest_ind(a, b, equal_var=False).confidence_interval()` gives the same [0.5610, 5.9590]; `.df` = 83.18. |
| 99 | `stats.t.ppf` is passed "the α/2 value" | The code passes 1 − α/2 = 0.975. |
| 99 | Mann-Whitney: different distributions make both nulls false | Same means with different shapes: t-test null true, Mann-Whitney can still reject (normal vs shifted exponential: Welch p = 0.066, MWU p = 0.0018). |
| 100 | U₁ = n₁n₂ + n₁(n₁ − 1)/2 − R₁ | **n₁(n₁ + 1)/2**. The printed version gives 947 instead of the reported 997. |
| 100 | Ties get "the mean between the tie value rank and the next rank value" | Ties get the average of all the ranks they occupy (`scipy.stats.rankdata`). |
| 100 | Need ≥ 21 samples for SciPy's `mannwhitneyu` | Current SciPy computes exact p-values for small samples; the real limit is that tiny samples can't reach small p (3 vs 3: minimum p = 0.1). |
| 100 (Table 4-2) | `mannwhitneyu(a, b)` → U = 997, p = 0.04058 | Now U = 1503 (U of the first sample) and **two-sided p = 0.0812, not significant**. 0.04058 is the old one-sided p. Pass `alternative='two-sided'` explicitly. |
| 101 | Mann-Whitney p-values lower than the t-test's on normal data | Artefact of one-sided p-values. Two-sided, the t-test is equal or slightly more powerful on normal data. Book's d ≈ 0.13 at n = 1,000; re-run ≈ 0.15. |

**What today's brief adds beyond the book:** type I and type II errors and power; why "fail to reject" is not "accept"; one-sample CIs built by hand; the bootstrap confidence interval as a no-formula alternative; how a single outlier wrecks a t-test on real engagement data; testing proportions (retention rates) with the same tools; the danger of "peeking" at an A/B test daily (25 % false-alarm rate instead of 5 %); and the full A/B analysis of 90,189 real mobile-game players.
