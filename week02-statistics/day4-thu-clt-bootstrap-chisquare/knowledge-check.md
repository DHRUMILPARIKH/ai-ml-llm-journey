# Knowledge check · Week 2 · Thursday · Sampling, CLT, bootstrap, chi-square

Take this **after** the reading and the notebook. 15 minutes, no notes.

**Scoring:** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo the book section and add 30 min on Sunday.

## Part A: quick check

**A1 (concept).** In one sentence each: what does the law of large numbers say, and what does the central limit theorem add?

**A2 (calculation).** Commute times on a route have SD σ = 12 min. You average 36 trips. What is the standard error of that average, and within roughly what ± range of the true mean will the average fall about 95 % of the time?

**A3 (predict the output).**

```python
import numpy as np
rng = np.random.default_rng(0)
x = np.array([3, 7, 7, 10])
b = rng.choice(x, size=(1000, 4))      # 1000 bootstrap resamples
print(b.shape, b.mean(axis=1).min() >= 3, b.mean(axis=1).max() <= 10)
```

## Part B: post-learning analysis

**B1 (pick the method).** A phone retailer has three branches and records each sale's payment method (cash, UPI, card). The manager asks: "Does the payment mix differ between branches?" Which test do you use, what goes in it, and how many degrees of freedom does it have?

**B2 (real-life calculation).** A factory compares defects by shift. Day shift: 180 OK, 20 defective. Night shift: 160 OK, 40 defective. Compute the chi-square statistic of independence by hand (no continuity correction). Is it significant at α = 0.05 (critical value 3.84)?

**B3 (from the book).** Kneusel (p 55) says the size N of each set of samples needn't be the same each time. Suppose half your sets have N = 30 and half have N = 3,000. What does the histogram of the set means look like, and why?

**B4 (interpret your hands-on).** In step 2 of the notebook, the means of 30 Titanic fares had a standard deviation of about 9.0 and a skewness of about 0.8. What does each of these two numbers tell you?

**B5 (what would go wrong if…).** A colleague converts the Titanic sex × survived table into row percentages (female 25.8 % died / 74.2 % survived; male 81.1 % / 18.9 %) and passes those percentages to `chi2_contingency`. What goes wrong?

<details>
<summary>Answers (open only after you've written yours)</summary>

**A1.** LLN: as one sample grows, its mean gets closer to the population mean. CLT: the means of many samples of size n form an approximately normal distribution centred at μ with SD σ/√n, whatever the shape of the data (if its variance is finite). The CLT gives the *shape and width*, which is what tests and confidence intervals need.

**A2.** SE = 12/√36 = 12/6 = **2 min**. About 95 % of the time the average is within ±1.96 × 2 ≈ **±3.9 min** of the true mean.

**A3.** Prints `(1000, 4) True True`. 1,000 rows of 4 picks each. Every resample only contains values from x, so no resample mean can be below the smallest value (3) or above the largest (10). (This is also why the bootstrap can't tell you about values beyond your data.)

**B1.** **Chi-square test of independence** on the 3 × 3 contingency table of raw counts (branch × payment method). df = (3 − 1)(3 − 1) = **4** (5 % critical value 9.49). Check every expected count is ≥ 5, and report Cramér's V as the effect size.

**B2.** Totals: 400 items; 340 OK, 60 defective; 200 per shift. Expected per shift: 200 × 340/400 = 170 OK and 200 × 60/400 = 30 defective. χ² = (180−170)²/170 + (20−30)²/30 + (160−170)²/170 + (40−30)²/30 = 0.588 + 3.333 + 0.588 + 3.333 = **7.84**. 7.84 > 3.84, so **significant** (p = 0.005): the defect rate depends on the shift (10 % by day vs 20 % at night).

**B3.** It's a **mix of two bells** with the same centre but very different widths: the N = 3,000 means are 10× tighter (√(3000/30) = 10) than the N = 30 means. Together they make a sharp peak with heavy tails, not a normal curve (excess kurtosis ≈ 2.7 in simulation instead of 0). The CLT applies to the means for one fixed N.

**B4.** SD ≈ 9.0 matches σ/√30 = 49.67/5.48 ≈ 9.07: the **standard error formula works** even though fares are very skewed. Skewness ≈ 0.8 means the sampling distribution **isn't a symmetric bell yet** at n = 30 (the data's skew is 4.8). Normal-based intervals for n = 30 would be somewhat off in the tails; use a larger n or the bootstrap.

**B5.** Chi-square depends on the **counts**, so percentages make SciPy think each row has exactly 100 people (n = 200 instead of 891). The statistic comes out about **61.5 instead of 263.1**, a completely different number (and p-value). With a smaller real sample the same mistake can do the opposite and inflate significance. Always pass raw counts.

</details>
