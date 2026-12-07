# Knowledge check · Week 2 · Monday · Data types, summary statistics, quantiles, box plots

Take it **after** the concept, book notes and hands-on. Part A is the quick check. Part B is the post-learning analysis quiz.

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book notes + 30 min extra on Sunday.

## Part A — Quick check

1. Classify each as nominal, ordinal, interval or ratio: (a) a machine's serial number, (b) ambient temperature in °C, (c) net power output in MW, (d) a defect severity grade "minor / major / critical". For which of them is "twice as much" meaningful?
2. Six hourly readings from a flow meter: 12, 15, 11, 14, 13, 40. Compute the mean, the median, Q1 and Q3 (NumPy's default method), the IQR and the Tukey fences. Is any reading flagged?
3. Predict the output:

   ```python
   import numpy as np, pandas as pd
   x = np.array([2., 4., 4., 4., 5., 5., 7., 9.])
   print(x.std(), pd.Series(x).std().round(3))
   print(np.median(np.abs(x - np.median(x))))
   ```

## Part B — Post-learning analysis quiz

4. **Pick the method.** A bearing-temperature sensor normally reads 60–75 °C, but a loose connector makes it report 0 °C or 999 °C a few times a day. You need (i) a "typical temperature" for each shift and (ii) an alarm band. Which do you use, and why not the others?
   (a) mean and mean ± 3·SD  (b) median and Tukey fences (or a MAD band)  (c) min and max
5. **Real-life calculation.** You drive 30 km to a client site at 60 km/h and return the same 30 km at 90 km/h. What is your average speed for the round trip? Which mean is this, and why is 75 km/h wrong?
6. **From the book.** The book prints exam quartiles 18, 56.75, 68, 78, 100 and says the 0.5 quantile is "half the distance between the minimum … and its maximum". (a) What value would that rule give, and why is it wrong? (b) The book's four group counts are 250, 237, 253, 248. Why don't they add to 1,000?
7. **From your hands-on.** On CCPP, Tukey fences flagged 88 ambient-pressure (AP) readings (15 low, 73 high), the z > 3 rule flagged 51 and the robust z > 3.5 rule flagged 0. Are the 88 sensor faults? What should you do with them, and why do the three rules disagree?
8. **What would go wrong if…** you built an alarm band "mean ± 3·SD" for net power (PE) from a log in which 10 of the 9,568 readings were dropouts recorded as 0 MW?

<details>
<summary><b>Answers (open only after you've tried all 8)</b></summary>

1. (a) nominal: the number is just a name. (b) interval: differences are meaningful but 0 °C is not "no heat". (c) ratio: 0 MW means no output. (d) ordinal: ordered, but "critical" isn't "three times minor". "Twice as much" is only meaningful for (c). (Convert (b) to kelvin and it becomes ratio.)

2. Mean = 105 / 6 = **17.5**. Sorted: 11, 12, 13, 14, 15, 40 → median = (13 + 14) / 2 = **13.5**. NumPy's linear method puts Q1 at position 0.25 × 5 = 1.25 → 12 + 0.25 × 1 = **12.25**; Q3 at 3.75 → 14 + 0.75 × 1 = **14.75**. IQR = **2.5**. Fences: 12.25 − 3.75 = **8.5** and 14.75 + 3.75 = **18.5**. **40 is flagged.** Note how the one bad value pulls the mean (17.5) above five of the six readings, while the median (13.5) stays put.

3. Output:
   ```
   2.0 2.138
   0.5
   ```
   NumPy divides by n: mean 5, squared deviations sum to 32, 32/8 = 4, √4 = 2.0. pandas divides by n − 1: √(32/7) = 2.138. Median = 4.5; absolute deviations are 2.5, 0.5, 0.5, 0.5, 0.5, 0.5, 2.5, 4.5 → sorted, the middle pair is 0.5 and 0.5 → MAD = 0.5.

4. **(b).** The median ignores a few 0s and 999s; the IQR or MAD band is built from the middle of the data, so the glitches can't widen it. (a) fails because one 999 drags the mean up and inflates the SD so much the band becomes useless (and the glitches hide themselves). (c) is the worst: min and max *are* the glitches.

5. Time = 30/60 + 30/90 = 0.5 + 0.333 = 0.833 h for 60 km → **72 km/h**. It's the **harmonic mean** of 60 and 90: 2 / (1/60 + 1/90) = 72. 75 is wrong because you spend more *time* at the slower speed, so the slow leg should count more.

6. (a) Halfway between 18 and 100 is **59**, but the median is **68**. Quantiles are positions in the *sorted* data (rank), not fractions of the min–max distance; for skewed data the two differ. (b) The code's last group uses `p < q[4]`, i.e. "less than 100", so every perfect score of 100 is excluded. 250 + 237 + 253 + 248 = 988, so 12 scores of 100 were dropped. Use `<=` for the last group.

7. **Not faults.** The flagged readings are about 993–996.9 mbar and 1029.5–1033.3 mbar, which are ordinary low- and high-pressure weather days. **Keep them.** The rules disagree because they measure "far" differently: AP's IQR is narrow (8.16 mbar), so 1.5 × IQR is tight relative to its tails; the z-rule uses the SD (5.94); the robust z uses MAD (4.07), and 3.5 / 0.6745 × 4.07 ≈ 21 mbar from the median reaches beyond every reading. A flag is a prompt to check physical plausibility, not an instruction to delete.

8. The mean hardly moves (454.37 → 453.89 MW) but the SD jumps from 17.07 to 22.51 MW, about a third more. The band widens from roughly ±51 MW to ±68 MW, so genuine drops in output that would have tripped the alarm now go unnoticed. The dropouts themselves are caught (they sit ~20 SDs away), but they've damaged the band for everything else. Median 451.55 → 451.49 and IQR 28.68 → 28.70 barely change, which is why robust statistics are the right base for sensor alarms.

</details>
