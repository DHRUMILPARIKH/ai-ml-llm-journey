# Knowledge check · Week 2 · Friday · Entropy, cross-entropy, KL, mutual information

Take this **after** the reading and the notebook. 15 minutes, no notes.

**Scoring:** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo the book section and add 30 min on Sunday.

## Part A: quick check

**A1 (concept).** Give two reasons KL divergence is not a true distance, and say which direction, D_KL(P‖Q) or D_KL(Q‖P), cross-entropy training minimises when P is the data and Q is the model.

**A2 (calculation).** A ticket counter's queue has three outcomes: short (probability 0.5), medium (0.25), long (0.25). What is its entropy in bits?

**A3 (predict the output).**

```python
import numpy as np
from scipy.stats import entropy
p = np.array([0.5, 0.5]); q = np.array([0.9, 0.1])
print(round(entropy(p, base=2), 3), round(entropy(p, q), 3))
```

## Part B: post-learning analysis

**B1 (pick the method).** A telecom team has 30 categorical customer features (plan type, region, handset brand, …) and wants a first ranking of which ones say anything about churn (yes/no). Some relationships are not "more of X → more churn" but patchy (only two regions churn a lot). Pearson correlation, KL divergence or mutual information? Why?

**B2 (real-life calculation).** Over 4 days it rained on days 1 and 2 and stayed dry on days 3 and 4. App A gave rain probabilities 0.8, 0.6, 0.3, 0.1. App B said 0.5 every day. Compute each app's average log loss (natural log) and say which forecaster is better.

**B3 (from the book).** Kneusel's code reports D_KL(Q‖P) = 1.1826 for Q = B(12, 0.9) and P = uniform on 0–12. (a) In what units is that number? (b) What would `rel_entr(p, q).sum()` give with the same sampled histograms, and why?

**B4 (your hands-on).** You found MI(who; survived) ≈ 0.238 bits and MI(row number; survived) = 0.961 bits. Which feature is more useful for a model that must predict new passengers, and what does 0.961 tell you?

**B5 (what would go wrong if…).** You check drift in power output between a cool month and a warm month. You build each month's histogram with `np.histogram(x, bins=30)` separately and sum `rel_entr` without smoothing. Name two things that go wrong.

<details>
<summary>Answers</summary>

**A1.** (1) Not symmetric: D_KL(P‖Q) ≠ D_KL(Q‖P) in general (shop example: 0.0932 vs 0.0900 nats). (2) Fails the triangle inequality. Training minimises **D_KL(P‖Q)**, data first: H(P, Q) = H(P) + D_KL(P‖Q), and H(P) is fixed.

**A2.** H = −(0.5 log₂ 0.5 + 0.25 log₂ 0.25 + 0.25 log₂ 0.25) = 0.5 × 1 + 0.25 × 2 + 0.25 × 2 = **1.5 bits**.

**A3.** `1.0 0.511`. A fair coin has 1 bit of entropy. With two arguments, `entropy` returns D_KL(p‖q) in nats: 0.5 ln(0.5/0.9) + 0.5 ln(0.5/0.1) = −0.294 + 0.805 = 0.511.

**B1.** **Mutual information.** It works for categorical features with any pattern of dependence. Pearson needs numbers and only sees straight-line trends; KL compares two distributions of the same variable (drift), not a feature against a target. Watch out for high-cardinality features (handset model with 500 levels), whose MI is inflated.

**B2.** App A: −(ln 0.8 + ln 0.6 + ln 0.7 + ln 0.9)/4 = (0.223 + 0.511 + 0.357 + 0.105)/4 = **0.299 nats**. Note days 3–4 use 1 − q (0.7 and 0.9) because it stayed dry. App B: −ln 0.5 = **0.693 nats** every day. App A is better (lower). App B's score is what "knowing nothing" costs on a 50/50 question.

**B3.** (a) **Nats**: `rel_entr` uses the natural log, even though the formula is printed with log₂. In bits it's ≈ 1.71. (b) **inf**. In a million draws from B(12, 0.9), outcomes 0, 1, 2 never appear, so q = 0 there while p ≈ 1/13 > 0, and p log(p/0) = ∞. KL is asymmetric and blows up when the second distribution has zeros where the first doesn't.

**B4.** **who.** Row number's MI equals H(survived) = 0.961 bits, the maximum, because each row is unique and so "predicts" its own label perfectly. It's memorisation and carries no information about a new passenger. who (man/woman/child) removes about 25 % of the uncertainty (0.238/0.961) and generalises.

**B5.** (1) **Different bin edges** for each month: bin 7 means a different power range in each, so the comparison is meaningless. Fix the edges from the reference month and reuse them. (2) **Empty bins**: if the warm month has zero counts where the cool month has some, the sum is **inf**. Add a small count to every bin (smoothing) or use Jensen–Shannon.

</details>
