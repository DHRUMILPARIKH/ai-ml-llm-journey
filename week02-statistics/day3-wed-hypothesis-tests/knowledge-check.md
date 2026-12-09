# Knowledge check · Week 2 · Wednesday · Hypothesis tests, t-test, p-values, confidence intervals

Take it **after** the concept, book notes and hands-on. Part A is the quick check. Part B is the post-learning analysis quiz.

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book notes + 30 min extra on Sunday.

## Part A — Quick check

1. **Concept.** You compare a new model with the old one and get p = 0.03. A colleague says: "So there's only a 3 % chance the null hypothesis is true, and a 97 % chance the new model is better." What's wrong with each half of that sentence, and what does p = 0.03 actually mean?
2. **Calculation.** A food-delivery company tests two dispatch rules on 100 orders each. Rule A: mean 52 min, SD 10. Rule B: mean 49 min, SD 12. Compute the standard error of the difference, Welch's t, and the 95 % CI for the difference (A − B). Use t* = 1.972 (df ≈ 192). Is the difference significant at α = 0.05?
3. **Predict the output.**

   ```python
   import numpy as np
   from scipy import stats
   a = np.array([3, 4, 5]); b = a + 10
   r = stats.ttest_ind(a, b, equal_var=False)
   print(round(r.statistic, 2), r.pvalue < 0.05)
   m = stats.mannwhitneyu(a, b)
   print(m.statistic, m.pvalue)
   ```

## Part B — Post-learning analysis quiz

4. **Pick the method.** The same delivery company compares two routing algorithms on 40 orders each. Delivery times are right-skewed, and a few orders took 3 hours because of a rainstorm. The manager asks: "Does one algorithm typically deliver faster?" Which do you use, and why not the others?
   (a) Student's t-test  (b) Welch's t-test  (c) Mann-Whitney U, two-sided  (d) a z-test on the means
5. **Real-life calculation.** A farmer tries two fertilisers on 30 plots each. Brand X: mean yield 42 kg, SD 6. Brand Y: mean 39 kg, SD 8. Compute Cohen's d, and the 95 % CI for X − Y (t* = 2.005, df ≈ 54). What would you tell the farmer?
6. **From the book.** The book says that, according to Berger & Sellke, with α = 0.05 "about 30 percent of true null hypotheses will be rejected". What fraction of true nulls does α = 0.05 actually reject, and what does the ~30 % figure really describe?
7. **From your hands-on.** On Cookie Cats, `sum_gamerounds` for gate_30 had SD 256.7 and the Welch 95 % CI for (gate_30 − gate_40) was [−1.40, 3.72] rounds. Removing a single player (49,854 rounds) dropped the SD to 102.1 and the CI to [−1.30, 1.38]. Your bootstrap CI with the outlier was about [−1.0, 4.0]. Explain what happened in each case and what you'd report.
8. **What would go wrong if…** the product team checked the A/B test dashboard every day for 20 days and stopped the test the first day p < 0.05?

<details>
<summary><b>Answers (open only after you've tried all 8)</b></summary>

**1.** Both halves are wrong. The p-value is calculated *assuming* H₀ is true, so it can't be the probability that H₀ is true (that would need a prior and Bayes' theorem). And 1 − p isn't the probability the new model is better. p = 0.03 means: *if* the two models were truly equally good, a difference at least as large as the one you saw would turn up only about 3 % of the time by luck. That's moderate evidence against H₀, not a 97 % guarantee, and it says nothing about how much better.

**2.** SE = √(10²/100 + 12²/100) = √(1.00 + 1.44) = √2.44 = **1.562 min**. t = (52 − 49)/1.562 = **1.92**. CI = 3 ± 1.972 × 1.562 = 3 ± 3.081 = **[−0.08, 6.08] min**. The CI includes 0 (and p = 0.056), so **not significant** at 0.05. Rule B *might* be about 3 minutes faster, but 100 orders each isn't enough to be sure.

**3.** Prints `-12.25 True` then `0.0 0.1`. t = (4 − 14)/√(1/3 + 1/3) = −10/0.8165 = −12.25 (each group has variance 1), p ≈ 0.00026. For Mann-Whitney, SciPy returns the U of the first sample = number of pairs where `a` wins = 0. But the two-sided exact p-value is only 0.1: with 3 vs 3 values, 0.1 is the smallest p possible (2 of the 20 equally likely rank splits are this extreme). The t-test can reach a tiny p because it uses the actual distances and trusts the normality assumption; the rank test can't from 6 values.

**4.** **(c) Mann-Whitney U, two-sided.** The question is "typically faster", the data is skewed with extreme outliers, and n = 40 is modest. The 3-hour orders would inflate the SD and the mean, so (a) and (b) would mostly measure the storm. (a) also assumes equal variances. (d) assumes a known SD and normal means. Pair the test with a bootstrap CI of the difference in **medians** to give the manager minutes.

**5.** d = 3 / √((36 + 64)/2) = 3 / √50 = 3 / 7.07 = **0.42** (small-to-medium). SE = √(36/30 + 64/30) = √3.333 = 1.826; CI = 3 ± 2.005 × 1.826 = 3 ± 3.66 = **[−0.66, 6.66] kg** (p = 0.11). Tell the farmer: X *might* give about 3 kg more per plot, but the data is also consistent with no gain or a small loss. If X costs more, run another season or more plots before switching.

**6.** α = 0.05 rejects **5 %** of true null hypotheses, by definition (a simulation of 20,000 equal-mean experiments rejected 4.9 %). The ~30 % is a different quantity: when you *observe* p ≈ 0.05, the probability that H₀ is nonetheless true is at least about 30 % (with 50/50 prior odds). For p = 0.001 that bound falls to about 2 %. The book's moral (p = 0.05 is weak evidence) is right; its wording is wrong.

**7.** The t-test uses the mean and SD, and one player with 49,854 rounds (about 3,000× the median player's 17) inflates gate_30's SD from 102 to 257. A bigger SD means a bigger standard error and a wider CI, pushed upward because the outlier sits in gate_30. Without that player, the difference in means is 0.04 rounds, CI [−1.30, 1.38]: no evidence of a difference. The bootstrap with the outlier is lopsided: some resamples contain that player 0 times, some once, some twice, so the resampled mean differences jump around and the interval is shifted and asymmetric. Report: one extreme account (worth investigating as a bot or a logging error) was excluded; the median is 17 vs 16 rounds; neither mean nor median shows a meaningful difference in engagement. The decision should rest on retention.

**8.** Each daily look is another chance for random noise to cross 0.05. Stopping at the first crossing turns a 5 % false-alarm rate into much more: in a simulation with 20 looks and no real effect, **25 %** of experiments "found" a winner. Fixes: fix the sample size in advance and test once, or use a method designed for repeated looks (sequential tests with adjusted thresholds, e.g. alpha-spending).

</details>
