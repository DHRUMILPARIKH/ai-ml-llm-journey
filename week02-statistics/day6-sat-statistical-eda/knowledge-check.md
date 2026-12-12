# Knowledge check · Week 2 · Saturday · The week in five questions

Take this **after** the lab. 10 minutes, no notes.

**Scoring:** 5 → move on · 3–4 → re-read the weak day's README on Sunday · 0–2 → redo that day's notebook and add 30 min on Sunday.

**Q1 (Mon, calculation).** CCPP power output has Q1 = 439.75 MW and Q3 = 468.43 MW; the minimum is 420.26 and the maximum 495.76 MW. Compute the 1.5 × IQR fences. How many PE values get flagged?

**Q2 (Tue, calculation).** AT has SD 7.452 °C. You blank out 10 % of it at random and fill every gap with the mean. Roughly what SD do you get afterwards, and why does it shrink?

**Q3 (Wed/Thu, pick the right reading).** Humid hours produce 11.1 MW more than dry hours (Welch p ≈ 1e−235). Inside each temperature band the difference is +0.4, −3.8 and −1.1 MW. A colleague wants to tell management "humidity boosts output". What do you tell them, and which number do you report?

**Q4 (Thu, predict the output).**

```python
import numpy as np
from scipy.stats import chi2_contingency
t = np.array([[8, 3184], [1638, 1551], [3138, 49]])
res = chi2_contingency(t)
print(res.dof, round(res.expected_freq[0, 0]))
```

**Q5 (Fri, what would go wrong if…).** Your seasonal drift check gave D_KL = 4.21 nats; a random split gave 0.005. What would go wrong if (a) you skipped the +0.5 smoothing, and (b) you reported 4.21 without the random control?

<details>
<summary>Answers</summary>

**Q1.** IQR = 468.43 − 439.75 = 28.68. Lower fence = 439.75 − 1.5 × 28.68 = 439.75 − 43.02 = **396.73 MW**. Upper fence = 468.43 + 43.02 = **511.45 MW**. The data run from 420.26 to 495.76, all inside the fences, so **0 values** are flagged.

**Q2.** About **7.07 °C** (the lab gives ≈ 7.09). The 10 % filled values sit exactly at the mean and add nothing to the squared deviations, so the variance falls to about 0.9 of its value and the SD to √0.9 ≈ 0.949 of it: 7.452 × 0.949 ≈ 7.07. Mean filling keeps the average right and hides the spread.

**Q3.** Don't. Temperature is a confounder: humid hours are cooler (16.3 vs 23.0 °C on average) and cooler hours give more power. At a fixed temperature band humid hours give the same (cool band, p = 0.15) or slightly less power (−3.8 and −1.1 MW). That sign flip is Simpson's paradox. Report the **stratified** differences, and say the overall +11.1 MW is explained by temperature. A tiny p-value says the difference is real, not what causes it.

**Q4.** Prints **`2 1596`**. dof = (3 − 1) × (2 − 1) = 2. Expected count for row 0, column 0 = row total × column total / n = 3,192 × 4,784 / 9,568 = 1,596.

**Q5.** (a) The warm half has 10 empty PE bins (the cool half 3). Any bin with q = 0 where p > 0 makes p · log(p/0) infinite, so KL comes out as `inf` and tells you nothing. Smoothing (or Jensen–Shannon) keeps it finite. (b) A number without a baseline can't be judged: the control shows that sampling noise alone gives about 0.005 nats, so 4.21 is about 800 times the noise. And be frank that this split is circular: you split on AT, and PE depends on AT (r = −0.95), so a large drift was guaranteed. Real drift monitoring compares time periods.

</details>
