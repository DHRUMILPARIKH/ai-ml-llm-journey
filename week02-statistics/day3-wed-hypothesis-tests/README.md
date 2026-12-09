# Week 2 · Wednesday · Hypothesis tests, t-test, p-values, confidence intervals

**Phase 1 · Maths** · 90 min · Reading: Kneusel, *Math for Deep Learning*, Ch 4, printed pp 92–102 (PDF viewer pp 120–130), explained in [book-notes.md](book-notes.md); BITS Pilani course C1 (statistics) · Hands-on: [exercise.ipynb](exercise.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week02-statistics/day3-wed-hypothesis-tests/exercise.ipynb) · Check: [knowledge-check.md](knowledge-check.md)

> "To consult the statistician after an experiment is finished is often merely to ask him to conduct a post mortem examination. He can perhaps say what the experiment died of." — Ronald A. Fisher, Presidential Address to the First Indian Statistical Congress, Calcutta (1938)

## Why this day matters

Every time someone says "model B is better than model A" or "the new app screen increased sign-ups", the honest follow-up is: *could that difference just be luck?* Hypothesis tests, p-values and confidence intervals are the standard tools for answering that. You'll use them to compare models across random seeds, to read A/B tests, and to judge whether data drift is real.

## Start here: words you need today

Monday and Tuesday covered mean, median, variance, SD (with n − 1), quartiles, box plots, ranks and ties. Week 1 covered the normal distribution and the standard error of a proportion. New today:

| Term | Plain meaning |
| --- | --- |
| Population vs sample | The population is everything you care about (all future players); the sample is what you measured (90,189 players). |
| Hypothesis | A precise claim you can test, like "the two groups have the same average". |
| Null hypothesis H₀ | The "nothing special happened" claim. |
| Alternative Hₐ | The claim that something did happen (here: the averages differ). |
| Test statistic | One number that sums up how far the data is from H₀ (e.g. t). |
| Standard error (SE) | How much a sample average would wobble if you repeated the sampling. SE of a mean = s/√n. |
| t-distribution | A bell curve with fatter tails than the normal, used when the SD is estimated from the data. Fatter for small samples. |
| Degrees of freedom (df) | A number that picks which t-distribution to use; roughly "sample size minus what you estimated". |
| p-value | If H₀ were true, the chance of a result at least as extreme as yours. |
| Significance level α | Your false-alarm budget, chosen in advance (usually 0.05). |
| Statistically significant | p < α. Means "unlikely to be luck alone", not "important". |
| Type I error | False alarm: rejecting a true H₀. Happens with probability α. |
| Type II error | Miss: failing to reject a false H₀. |
| Power | Chance of catching a real effect = 1 − P(type II). Grows with sample size and effect size. |
| Confidence interval (CI) | A range of plausible values for the true quantity, built by a method that captures the truth 95 % of the time. |
| Effect size | How big a difference is, in units people understand (minutes, %, or SDs as in Cohen's d). |
| Parametric / non-parametric | Assumes a distribution shape (e.g. normal) / doesn't. |
| One-sided / two-sided | Tests one direction ("B is better") / either direction ("B is different"). |
| Bootstrap | Estimating uncertainty by resampling your own data with replacement many times. |

## 1. The logic of a hypothesis test (and what a p-value is)

**Real-life example: a suspicious coin.** A friend's coin lands heads 9 times in 10 flips. Is it biased?

1. H₀: the coin is fair (P(heads) = 0.5). Hₐ: it isn't.
2. Test statistic: number of heads = 9.
3. Ask: if the coin *were* fair, how often would 10 flips give a result at least this extreme? "At least as extreme", two-sided, means 9 or 10 heads, or 0 or 1 heads.
   - P(10 heads) = 1/1024; P(9 heads) = 10/1024 (10 positions for the one tail). So P(≥ 9) = 11/1024 = 0.0107.
   - The other side (≤ 1 head) is the same by symmetry: 0.0107.
   - p = 22/1024 = **0.0215**.
4. With α = 0.05: p < α, so reject H₀. Nine heads would happen only about 2 times in 100 with a fair coin.

**Equation (general recipe):** p = P(statistic at least as extreme as observed | H₀ true).

**Three things a p-value is NOT:**
- not the probability that H₀ is true (that needs Bayes' theorem and a prior: Week 1 Friday);
- not the probability your result is "due to chance";
- not a measure of how big or important the effect is.

**Why use it:** a common, agreed way to separate "probably real" from "could easily be noise" before acting: shipping a new model, changing a factory setting, publishing a claim.

**Not for:** deciding whether something matters (use effect size and a CI), or proving H₀ ("p = 0.4, so the models are equal" is wrong).

## 2. Two kinds of mistakes: type I, type II, power

**Real-life example: a smoke alarm.**

| | Really no fire (H₀ true) | Really a fire (H₀ false) |
| --- | --- | --- |
| Alarm rings (reject H₀) | **Type I error** (false alarm), probability α | Correct (power) |
| Alarm silent (fail to reject) | Correct | **Type II error** (missed fire), probability β |

Make the alarm more sensitive and you get more false alarms but fewer missed fires. α = 0.05 means you accept a 5 % false-alarm rate on days when nothing is wrong. Power = 1 − β: the chance of ringing when there *is* a fire. Power rises with bigger samples, bigger effects and less noise.

**Worked example (simulation).** In 20,000 fake experiments where both groups truly had the same mean, Welch's t-test at α = 0.05 raised a false alarm in 4.86 % of them: right on 5 %.

**Why use it:** planning. Before an A/B test, decide α and the smallest effect you care about, then pick a sample size giving ~80 % power.

**Not for:** after-the-fact excuses ("it wasn't significant, we just lacked power") unless you planned for it.

## 3. Welch's t-test: are two averages really different?

**Real-life example: two commute routes.** You try Route A for 5 days and Route B for 5 days (minutes):

- A: 32, 35, 30, 34, 29
- B: 28, 30, 27, 31, 29

**The equation:**

t = (x̄₁ − x̄₂) / SE, where SE = √(s₁²/n₁ + s₂²/n₂)

df = (s₁²/n₁ + s₂²/n₂)² / [ (s₁²/n₁)²/(n₁ − 1) + (s₂²/n₂)²/(n₂ − 1) ]

**Step by step:**

1. Means: x̄_A = 160/5 = 32.0; x̄_B = 145/5 = 29.0. Difference = 3.0 min.
2. Sample variances (n − 1): A: deviations 0, 3, −2, 2, −3 → squares 0 + 9 + 4 + 4 + 9 = 26 → 26/4 = 6.5. B: deviations −1, 1, −2, 2, 0 → 1 + 1 + 4 + 4 + 0 = 10 → 10/4 = 2.5.
3. Pieces: s_A²/n = 6.5/5 = 1.3; s_B²/n = 2.5/5 = 0.5. SE = √(1.3 + 0.5) = √1.8 = 1.342.
4. t = 3.0 / 1.342 = **2.236**.
5. df = 1.8² / (1.3²/4 + 0.5²/4) = 3.24 / (0.4225 + 0.0625) = 3.24 / 0.485 = **6.68**.
6. Two-sided p from the t-distribution with 6.68 df: **p = 0.062** (`scipy.stats.ttest_ind(A, B, equal_var=False)`).

Verdict at α = 0.05: not significant. Yet a 3-minute difference is large for a commute. With only 5 days each, you can't rule out luck. **Not significant ≠ no difference.** Ride each route for a few more weeks.

**Why Welch and not Student?** Student's t-test assumes both groups have the same variance. Welch doesn't and loses almost nothing when they are equal, so use Welch by default (`equal_var=False`). Route A is clearly more variable (6.5 vs 2.5).

**Paired vs independent.** If the *same* things are measured twice (the same 50 machines before and after a software update; the same test images scored by two models), use the **paired** t-test (`scipy.stats.ttest_rel`) on the differences. It's far more powerful because each item is its own control.

**Why use it:** comparing two group averages: model accuracy over 10 seeds vs another model's 10 seeds; average delivery time before/after a change; mean sensor reading on two production lines.

**Not for:** heavily skewed data with extreme outliers and small samples (one player with 49,854 game rounds wrecks it: see the hands-on); more than two groups (use ANOVA, later); yes/no outcomes with small counts (use an exact test).

## 4. Confidence intervals: a range, not just a yes/no

**Real-life example: Route A's true average commute.**

**The equation (one mean):** x̄ ± t* × s/√n, where t* is the critical t value (leaves 2.5 % in each tail).

1. x̄ = 32.0; s = √6.5 = 2.550; SE = 2.550/√5 = 1.140.
2. df = n − 1 = 4 → t* = 2.776 (`stats.t.ppf(0.975, 4)`). (With huge samples t* → 1.96, the normal value: df 10 → 2.228; df 30 → 2.042; df 1000 → 1.962.)
3. Margin = 2.776 × 1.140 = 3.166.
4. 95 % CI = **[28.83, 35.17] minutes**.

**The equation (difference of two means, Welch):** (x̄₁ − x̄₂) ± t*(df) × SE. For the routes: 3.0 ± 2.388 × 1.342 = 3.0 ± 3.204 = **[−0.20, 6.20] minutes**. It contains 0, matching p = 0.062 > 0.05. The p-value and the CI always agree like this.

**How to read it.** "If I repeated this 5-day experiment many times, 95 % of the intervals I'd build would contain the true difference." Practically: the true difference is plausibly anywhere from B being 0.2 min slower to A being 6.2 min slower.

**Why use it:** it shows the size *and* the uncertainty in real units, so a manager can act on it. Report CIs alongside (or instead of) p-values.

**Not for:** describing where individual values fall. A CI for the *mean* commute is not the range of *daily* commutes (that's much wider).

## 5. Effect size: Cohen's d

**Real-life example.** Same commute data.

d = (x̄₁ − x̄₂) / √((s₁² + s₂²)/2) = 3.0 / √((6.5 + 2.5)/2) = 3.0 / √4.5 = 3.0 / 2.121 = **1.41**: a "large" effect by Cohen's guide (0.2 small, 0.5 medium, 0.8 large).

Put the two results together: **large effect, not significant** (tiny sample). The hands-on shows the opposite: **tiny effect, highly significant** (huge sample). That's why you need both numbers.

**Why use it:** comparing effects across studies with different units; planning sample sizes.

**Not for:** judging business value on its own. d ≈ 0.02 can be worth millions at scale. Always translate back into real units (minutes, rupees, % of users).

## 6. Mann-Whitney U: the rank-based alternative

**Real-life example: two chai stalls' daily cups sold** (3 days each): Stall A = 12, 15, 20; Stall B = 9, 10, 14.

1. Pool and rank: 9→1, 10→2, 12→3, 14→4, 15→5, 20→6.
2. Rank sum for A: R_A = 3 + 5 + 6 = 14.
3. U_A = n_A n_B + n_A(n_A + 1)/2 − R_A = 9 + 6 − 14 = 1. That counts pairs where **B beats A**. The other way, U_B = 9 − 1 = 8 pairs where A beats B. SciPy's `mannwhitneyu(A, B)` reports 8.0: it returns n_A n_B − (that formula), the number of pairs where the *first* sample wins.
4. Direct check: A wins 8 of the 9 head-to-head pairs (only 12 vs 14 goes to B).
5. Two-sided exact p = **0.2**. With 3 vs 3, the smallest possible two-sided p is 0.1, so you can never reach 0.05. Small samples can't prove much, whatever test you use.

**Why use it:** skewed data, outliers, ordinal scores (ratings 1–5), small samples where normality is doubtful: delivery times, customer spend, session lengths.

**Not for:** questions about the **mean** specifically (revenue per user is a mean question: total revenue = mean × users). Mann-Whitney answers "does one group tend to have larger values?"

## 7. The bootstrap confidence interval (no formula needed)

**Real-life example.** You have one sample of 5 commute times and no formula you trust. Pretend your sample *is* the population: draw 5 values from it **with replacement** (some repeat, some are left out), compute the mean, and repeat 10,000 times. One resample of Route A might be 35, 30, 30, 29, 34 → mean 31.6. The spread of those 10,000 means shows how much the mean wobbles. The **percentile bootstrap 95 % CI** is the 2.5th to 97.5th percentile of them.

For a difference between two groups, resample each group separately, take the difference of means each time, then the percentiles.

**Why use it:** any statistic (median, 90th percentile, ratio, AUC of a model), no normality assumption, easy to code. In ML it's the standard way to put an error bar on a test-set metric.

**Not for:** tiny samples (5 values can only produce a handful of different resamples, so the interval is too narrow) or data where rows aren't independent (time series need block bootstrap). Tomorrow covers the bootstrap properly.

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| Are two group averages different? Independent groups, roughly symmetric or n ≥ 30 each | Welch t-test (`ttest_ind(equal_var=False)`) | Two routes, two production lines |
| Same items measured twice? | Paired t-test (`ttest_rel`) | Same machines before/after an update |
| Skewed, outliers, ratings, or care about "typically larger" | Mann-Whitney U (`mannwhitneyu`, two-sided) | Delivery times with some stuck orders |
| How big is the difference, with uncertainty, in real units? | CI for the difference | "A is 0.2 to 6.2 min slower" |
| CI for a median, percentile or model metric | Bootstrap percentile CI (`scipy.stats.bootstrap`) | Median game rounds; F1 score error bar |
| Is the difference big enough to care? | Effect size (Cohen's d, or raw difference) | 0.1 litre per fill-up: real but trivial |
| Comparing two proportions (retention, click rate) | Two-proportion z-test / Welch on 0–1 values (large n) | Retention 19.0 % vs 18.2 % |

## Common mistakes

1. Reading p = 0.03 as "3 % chance H₀ is true".
2. Saying "no difference" when p > 0.05 with a small sample.
3. Using Student's t (`equal_var=True`, SciPy's default) when variances clearly differ.
4. Relying on SciPy defaults that changed: `mannwhitneyu` was one-sided-ish in old versions. Always pass `alternative='two-sided'`.
5. **Peeking**: checking an A/B test every day and stopping when p < 0.05. In a simulation with 20 daily looks and no real effect, 25 % of experiments hit "significance" at some point (instead of 5 %).
6. Testing many metrics and reporting only the one with p < 0.05 (multiple comparisons).
7. Ignoring effect size: with 1 million users everything is "significant".
8. Running a t-test on data with one giant outlier without looking at it first.
9. Treating rows as independent when they're not (same user counted many times; hourly sensor readings).

## Free references

- OpenIntro Statistics, 4th ed., Ch 5 (foundations for inference) and Ch 7 (inference for numerical data): <https://www.openintro.org/book/os/>
- SciPy docs: [`ttest_ind`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html) · [`mannwhitneyu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html) · [`bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
- Wasserstein & Lazar (2016), "The ASA Statement on p-Values: Context, Process, and Purpose", *The American Statistician* 70(2): <https://doi.org/10.1080/00031305.2016.1154108>
