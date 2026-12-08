# Knowledge check · Week 2 · Tuesday · Missing data, covariance, Pearson vs Spearman correlation

Take it **after** the concept, book notes and hands-on. Part A is the quick check. Part B is the post-learning analysis quiz.

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book notes + 30 min extra on Sunday.

## Part A — Quick check

1. **Concept.** On CCPP, cov(AT, PE) = −120.6 and cov(AT, RH) = −59.0. A colleague says: "So temperature is twice as strongly linked to power output as to humidity." What is wrong with that reasoning, and what should they compare instead?
2. **Calculation.** From the CCPP covariance matrix: Var(AT) = 55.539 °C², Var(PE) = 291.282 MW², Cov(AT, PE) = −120.594 °C·MW. Compute Pearson r between AT and PE, and r². What does r² tell you here?
3. **Predict the output.**

   ```python
   import numpy as np, pandas as pd
   a = np.array([1., np.nan, 3.])
   print(a.mean(), np.nanmean(a), pd.Series(a).mean())
   print(a[1] == np.nan, np.isnan(a).sum())
   ```

## Part B — Post-learning analysis quiz

4. **Pick the method.** On a factory fan, vibration amplitude rises steeply with motor speed and then levels off. The log also has a few spikes from a loose cable. You want one number that says "does vibration go up as speed goes up?". Which do you use, and why not the others?
   (a) covariance  (b) Pearson r  (c) Spearman ρ
5. **Real-life calculation.** A shop manager ranks 5 salespeople by years of experience (1 = most) and, separately, by this month's sales (1 = highest). By experience the order is A, B, C, D, E; by sales the ranks are A = 1, B = 3, C = 2, D = 5, E = 4. Compute Spearman ρ with Eq 4.6 and say what it means.
6. **From the book.** The book recommends that for a labelled dataset you fill gaps with the mean or median of each **class**. Give two reasons this goes wrong when you build a model.
7. **From your hands-on.** After 10 % random gaps in each feature, mean imputation gave SD(AT) = 7.08 (true 7.45) and corr(AT, PE) = −0.901 (true −0.948). Scaled k-NN imputation gave −0.930. Simply dropping incomplete rows gave −0.948 but kept only 6,308 of 9,568 rows. Explain each of these three results.
8. **What would go wrong if…** the ambient-temperature sensor stops reporting on every hour hotter than 30 °C (733 of 9,568 hours), and you fill those gaps with the mean of the readings you do have?

<details>
<summary><b>Answers (open only after you've tried all 8)</b></summary>

**1.** Covariance carries the units of both variables (°C·MW vs °C·%), and its size depends on how spread out each variable is. You can't compare covariances across pairs with different units. Compare correlations: r(AT, PE) = −0.948 and r(AT, RH) = −0.543. Both are negative; AT–PE is much closer to a perfect straight line, but "twice as strong" isn't a meaningful statement even for r.

**2.** SD(AT) = √55.539 = 7.452 °C; SD(PE) = √291.282 = 17.067 MW. r = −120.594 / (7.452 × 17.067) = −120.594 / 127.19 = **−0.948**. r² = 0.899: a straight line in AT alone explains about 90 % of the variation in power output. (Hotter air is less dense, so the gas turbine makes less power.)

**3.** `nan 2.0 2.0` then `False 1`. NumPy's `mean` propagates NaN; `np.nanmean` and pandas skip it ((1 + 3) / 2 = 2). `nan == nan` is always False, so test with `np.isnan`.

**4.** **(c) Spearman ρ.** The relationship is monotonic but curved, and ranks barely notice a few spikes. Pearson assumes a straight line and a few spikes can swing it a lot (in today's hands-on, 10 dropouts moved r from −0.948 to −0.720). Covariance has units and no fixed scale, so it can't say "how strong".

**5.** Rank differences d: A 0, B −1, C 1, D −1, E 1. Σd² = 4. ρ = 1 − 6·4 / (5·(25 − 1)) = 1 − 24/120 = **0.8**. Strong positive monotonic link: more experienced staff generally sell more, with two pairs swapped.

**6.** (i) At prediction time you don't know the class of a new sample, so you can't choose which class median to fill with. (ii) The filled value depends on the label, so the label leaks into the features; validation scores look better than real-world performance. Fit the imputer on training features only (e.g. inside a scikit-learn `Pipeline`).

**7.** Mean imputation puts 956 identical values at the centre: the spread shrinks (SD 7.45 → 7.08) and those points carry no information about PE, which weakens the correlation (−0.948 → −0.901). k-NN fills each gap from the 5 most similar rows (by V, AP, RH), so filled values still vary with the conditions and the correlation is mostly preserved (−0.930). Dropping rows keeps only real values, so the correlation is unbiased here (gaps were random, MCAR), but you lose 34 % of the rows; with non-random gaps it would also be biased.

**8.** This is MNAR: the gap depends on the missing value itself. The readings you do have average 18.66 °C instead of the true 19.65 °C, and every hot hour is filled with ~18.7 °C. On those 733 rows the filled value is on average **12.9 °C too low**, so a model learns that "18.7 °C" sometimes comes with the low power of a hot day, and it under-predicts temperature exactly when it matters most. Better: add a "temperature missing" indicator column, impute from correlated sensors (scaled k-NN cut the error on those rows to about 3.8 °C, still biased), and fix the sensor.

</details>
