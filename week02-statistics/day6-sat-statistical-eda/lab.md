# Week 2 · Saturday lab · Statistical EDA report

**Phase 1 — Maths** · 3 hours · Dataset: UCI Combined Cycle Power Plant (CCPP), 9,568 hourly rows · Starter notebook: [lab.ipynb](lab.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week02-statistics/day6-sat-statistical-eda/lab.ipynb)

## Goal

Write the kind of report a plant engineer would trust before anyone trains a model:

> "Describe this plant's data honestly: what is normal, what is odd, what moves with what, which differences are real, and whether the data you'd train on looks like the data you'd predict on."

You will use every tool from this week, in the order a real analyst uses them: audit → describe → stress-test missing data → correlate → test → check for a confounder → test a categorical link → rank features by information → check for drift → write one page.

## Why this lab matters

Most model failures are data failures found too late: an outlier rule that flagged normal hours, a gap filled with the mean that hid real swings, a "significant" difference that was really a third variable, a model trained on winter and used in summer. An EDA report is the cheap insurance. Today's lab also contains one deliberate trap (Step 6): a result that is highly significant and still points the wrong way.

## Dataset and why CCPP

The plan allows CCPP or the UCI household-power dataset. Use **CCPP** for the main lab: you already know it from this week, it has 9,568 rows (fast on Colab), five clean continuous columns and no gaps, so every gap in today's work is one you made on purpose. Its weakness: **no timestamps**, so "drift" must be simulated by splitting on ambient temperature (a cool-season vs warm-season stand-in). The optional Step 11 points you to the household-power data if you want real calendar months.

| Column | Meaning | Unit | Type (Monday's terms) |
| --- | --- | --- | --- |
| AT | Ambient temperature | °C | continuous, interval |
| V | Exhaust vacuum | cm Hg | continuous, ratio |
| AP | Ambient pressure | mbar | continuous, ratio |
| RH | Relative humidity | % | continuous, ratio (bounded 0–100) |
| PE | Net electrical output (the target) | MW | continuous, ratio |

## Words used today (all taught Mon–Fri)

| Word | Meaning here |
| --- | --- |
| IQR fences | Q1 − 1.5·IQR and Q3 + 1.5·IQR; points outside are flagged |
| Robust z | 0.6745 · (x − median) / MAD; flag if \|robust z\| > 3.5 |
| MCAR | missing completely at random: gaps unrelated to any value |
| Welch's t-test | compares two means without assuming equal variances |
| Cohen's d | difference in means in units of the pooled SD |
| Confounder | a third variable that drives both the "cause" and the "effect" |
| Cramér's V | chi-square turned into a 0–1 strength of association |
| Mutual information | how many bits a feature tells you about the target |
| KL divergence | extra surprise from using one distribution in place of another; the drift number |

## Steps

Rule for every step: **derive on paper → code in NumPy → check with SciPy / scikit-learn.**

Expected values below were computed on the standard 9,568-row CCPP table. Counts, means, correlations and test statistics do not depend on row order, so they should match to the decimals shown. Anything random (imputation masks, bootstrap, random splits) depends on row order and seed: a match within the stated range is a pass.

### Step 1 — Load and audit (10 min)

Shape (9568, 5); all five columns float; 0 missing values; **41** exact duplicate rows (keep them, note them).

*Why:* the shopkeeper counts the till before doing the accounts. Every later number assumes the table is what you think it is.

Done when: one line per check in your notebook, and the duplicate count is in your README.

### Step 2 — Describe: robust summary, box plots, outlier flags (20 min)

For each column compute mean, median, SD, MAD, IQR and skewness. Draw one box plot per column (separate axes: the units differ). Count flags under three rules: IQR fences, |z| > 3, |robust z| > 3.5.

Expected (mean · median · SD · MAD · IQR):

| Col | Mean | Median | SD | MAD | IQR | Skew | IQR flags | \|z\|>3 | robust z>3.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AT | 19.651 | 20.345 | 7.452 | 6.125 | 12.210 | −0.136 | 0 | 0 | 0 |
| V | 54.306 | 52.080 | 12.708 | 11.270 | 24.800 | 0.198 | 0 | 0 | 0 |
| AP | 1013.259 | 1012.940 | 5.939 | 4.070 | 8.160 | 0.265 | 88 | 51 | 0 |
| RH | 73.309 | 74.975 | 14.600 | 10.555 | 21.502 | −0.432 | 12 | 7 | 0 |
| PE | 454.365 | 451.550 | 17.067 | 13.870 | 28.680 | 0.306 | 0 | 0 | 0 |

*Why:* like a cricket coach looking at a batter's scores, the median and IQR describe the typical innings; the mean and SD get pulled by the odd century. The three rules disagree on AP (88 vs 51 vs 0 flags): that disagreement is the finding. 88 IQR flags out of 9,568 (0.9 %) on a pressure gauge are almost certainly real weather, not faults.

Done when: you can say in one sentence which rule you'd use for an alarm on AP and why.

### Step 3 — Missing data on purpose (20 min)

Copy the table. With `rng = np.random.default_rng(42)`, blank out about 10 % of AT values (`rng.random(n) < 0.10`; 930 cells with this row order). Fill them three ways and score each by RMSE against the true values you hid:

| Method | RMSE (°C) | SD of AT after filling |
| --- | --- | --- |
| Mean fill | ≈ 7.4 | ≈ 7.09 (was 7.452) |
| Median fill | ≈ 7.5 | ≈ 7.09 |
| KNN (k = 5, on standardised AT, V, AP, RH) | ≈ 2.5 | ≈ 7.43 |

On paper first: mean filling puts 10 % of the values exactly at the centre, so the variance shrinks by about 0.9 and the SD by √0.9 ≈ 0.949: 7.452 × 0.949 ≈ 7.07.

*Why:* when the shop's register misses a day, writing "average day" keeps the total right but erases the busy and quiet days. KNN works here because AT is strongly tied to V (r = 0.84), so neighbours in V, AP and RH know roughly what AT was.

Done when: RMSE table filled; one sentence on why mean-fill RMSE ≈ SD of AT.

### Step 4 — Correlation: Pearson vs Spearman, covariance by hand (15 min)

Compute both correlation matrices and draw them as heatmaps with the numbers written in. Then compute cov(AT, PE) by hand, Σ(xᵢ − x̄)(yᵢ − ȳ) / (n − 1), and check with `np.cov`.

Expected: Pearson r(AT, PE) = **−0.948**, Spearman ρ = **−0.944**; r(V, PE) = −0.870 (ρ = −0.884); r(AT, V) = 0.844; r(RH, PE) = 0.390; cov(AT, PE) = **−120.594** °C·MW.

*Why:* on your commute, "more traffic → longer trip" is the question; correlation is the one-number answer. Pearson and Spearman agree to two decimals here, which tells you the relationships are close to straight lines, not just monotone curves.

Done when: one sentence on why the covariance's size (−120.6) is hard to read but the correlation's is not.

### Step 5 — A hypothesis test: are humid hours different? (20 min)

Split rows at the median RH (74.975 %): humid (RH > median, n = 4,784) vs dry (n = 4,784). Compare PE.

Expected: mean PE humid **459.919** MW, dry **448.811** MW, difference **+11.107** MW; Welch t = **33.66**, df ≈ 9,494, p ≈ 1e−235; 95 % CI **[10.46, 11.75]** MW; Cohen's d = **0.69**; Mann–Whitney p ≈ 1e−222; bootstrap 95 % CI (2,000 resamples) ≈ [10.4, 11.8].

*Why:* this is the A/B-test question from Wednesday on plant data. Three methods (t, rank test, bootstrap) agree, so the difference is not a fluke.

Done when: you can state the result in one plain sentence with the CI. Then go to Step 6 before believing it.

### Step 6 — The trap: check for a confounder (15 min)

Humid hours are also cooler: mean AT is 16.30 °C in humid hours vs 23.00 °C in dry hours (r(AT, RH) = −0.54), and cool hours give much more power. Split AT into three equal-count bands with `pd.qcut(df.AT, 3)` (edges 1.81, 15.34, 24.16, 37.11 °C). **Inside each band**, split at that band's own RH median and redo the comparison.

Expected (humid − dry, MW): cool **+0.42** (p = 0.15, not significant), mild **−3.76** (p ≈ 1e−37), hot **−1.10** (p ≈ 2e−7).

*Why:* in a shop, umbrella sales and hot-tea sales rise together, but umbrellas don't make people want tea; rain drives both. Here temperature drives both humidity and output. Overall, "humid → +11 MW"; at a fixed temperature, humid hours give the same or slightly *less* power. This sign flip is **Simpson's paradox**, and it's why a p-value alone never tells you the cause.

Done when: your README reports the stratified numbers, not only the +11 MW.

### Step 7 — Chi-square: AT band vs high output (15 min)

Make `PE_high = PE >= median PE` (451.55 MW). Cross-tabulate the three AT bands against PE_high.

Expected table (low, high): cool 8 / 3,184; mild 1,638 / 1,551; hot 3,138 / 49. χ² = **6,156.5**, dof = **2**, p ≈ 0; expected count in every cell ≈ 1,596; Cramér's V = **0.80**. For contrast, RH bands vs PE_high: χ² = 962.8, V = 0.32.

*Why:* the cricket question "does winning the toss change the result?" is a 2-way count table; this is the same test on plant bands. With n = 9,568 almost anything is "significant", so Cramér's V is the number that tells strong (0.80) from modest (0.32).

Done when: the expected-count table is computed by hand (row total × column total / n) and matches SciPy.

### Step 8 — Rank the features by mutual information (15 min)

Target: PE_high (entropy = 1.000 bit, a 50/50 split). Bin each feature into 10 quantile bins and compute MI with `mutual_info_score` (convert nats → bits by dividing by ln 2). Then run `mutual_info_classif(X, y, random_state=0)` (a kNN estimator on the raw values).

Expected, binned (bits): AT **0.748**, V **0.642**, AP **0.212**, RH **0.086**. kNN estimator (bits): AT ≈ 0.76, V ≈ 0.83, AP ≈ 0.23, RH ≈ 0.10.

*Why:* like asking which one question about the weather tells you most about whether the plant hits its output target. Note the two estimators **swap AT and V**: MI estimates depend on the estimator and its settings, so compare features only within one estimator, and treat close calls as ties.

Done when: a ranked table with both columns and one sentence on the swap.

### Step 9 — Drift check: cool season vs warm season (20 min)

Split at the median AT (cool n = 4,784, warm n = 4,784). Use one set of 30 bin edges for PE from the whole table, count each half, add 0.5 to every bin, normalise. (Without smoothing, warm has 10 empty bins and cool has 3, so KL would be infinite.)

Expected: D_KL(cool‖warm) = **4.21 nats** (6.08 bits), D_KL(warm‖cool) = **3.88 nats**, PSI = **8.10**, Jensen–Shannon distance (base 2) = **0.87**; KS statistic 0.87. **Control**, a random half/half split with `default_rng(0)`: KL ≈ 0.005 nats, PSI ≈ 0.01, JS distance ≈ 0.04. Feature drift for RH (cool‖warm, same recipe) ≈ 0.45 nats.

Then plot the per-bin terms `rel_entr(p, q)`: the three biggest are the bins centred near 474, 472 and 469 MW (about a third of the total); the 12 negative terms all sit between about 421 and 449 MW.

*Why:* the shop's payment mix from Friday, now with power output: a model trained on winter hours and used in summer meets a very different world. Be frank about this one: because PE depends so strongly on AT, splitting by AT *guarantees* a huge drift. The control is what makes the number meaningful; real drift monitoring compares a reference period with a new period, which needs timestamps (Step 11).

Done when: a two-panel plot (histograms; per-bin KL terms) and a 2-row table: seasonal vs random.

### Step 10 — Write the one-page README (25 min)

Use the template below in `solutions/README.md` (or your own folder). One page: if it doesn't fit, cut words, not findings.

### Step 11 (optional, 30 min) — Real months or your own sensor data

Load the UCI "Individual household electric power consumption" dataset (search that name on the UCI repository; about 2 million minute rows, so load once into `DATA_DIR`). It has dates and real gaps (about 1.25 % of rows missing). Repeat Steps 3 and 9 with January vs July of one year: real missing data, real drift. Or use your own sensor data with dates; never commit it here.

## README template

```markdown
# Statistical EDA report: CCPP (9,568 hourly rows)

## Problem
What is normal for this plant, what moves with what, and would a model trained
on one season hold up in another?

## Data
UCI CCPP, 9,568 rows × 5 continuous columns, 0 missing, 41 duplicates kept.

## Method
Robust summary + 3 outlier rules → MCAR gap experiment (mean / median / KNN) →
Pearson vs Spearman → Welch t, Mann–Whitney, bootstrap → stratified check (AT tertiles) →
chi-square + Cramér's V → mutual information (binned vs kNN) → smoothed KL drift with a random control.

## Results
| Question | Answer (number) |
| --- | --- |
| Outliers: which column, which rule | |
| Best imputation for AT (RMSE) | |
| Strongest driver of PE (r, ρ, MI) | |
| Humid vs dry hours: overall / within AT bands | |
| AT band vs high output (χ², V) | |
| Drift: seasonal KL vs random KL | |

## What failed or surprised me
(the humid-hours sign flip; the AT/V swap between MI estimators; why the drift split is circular)

## What I'd do next
```

## Success criteria

- [ ] Audit numbers match: shape, 0 missing, 41 duplicates.
- [ ] Summary table matches to 3 decimals; one sentence on which outlier rule fits AP.
- [ ] Imputation RMSE table filled; KNN beats mean fill by about 3×; SD shrinkage explained.
- [ ] Both correlation heatmaps; covariance by hand matches `np.cov`.
- [ ] Welch t, CI, Cohen's d, Mann–Whitney and bootstrap CI all reported for humid vs dry.
- [ ] Stratified comparison done; Simpson's paradox explained in one sentence.
- [ ] Chi-square expected counts computed by hand; Cramér's V reported.
- [ ] MI ranking with both estimators; the swap noted.
- [ ] Smoothed KL drift for the seasonal and random splits, with the per-bin plot.
- [ ] One-page README written: problem, method, metric, result, what failed.
- [ ] Knowledge check taken: [knowledge-check.md](knowledge-check.md).

## Free references

- UCI CCPP dataset page: https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant
- Stanford Encyclopedia of Philosophy, "Simpson's Paradox": https://plato.stanford.edu/entries/paradox-simpson/
- scikit-learn user guide, "Imputation of missing values": https://scikit-learn.org/stable/modules/impute.html
- SciPy `chi2_contingency` reference: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2_contingency.html
