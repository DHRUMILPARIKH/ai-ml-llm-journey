# Week 1 · Sunday · Weekly review: tooling and probability

Take 30 minutes. Work through the checklist, read the errata, then take the 10-question check. Answers are collapsed at the end.

## 1. Quote

> "If I have seen further it is by standing on the shoulders of giants."
> — **Isaac Newton**, letter to Robert Hooke, 1675/76

This week you stood on Laplace, Bayes and Gauss. Today you check that you can stand there without the book.

## 2. Today at a glance

| | |
| --- | --- |
| **Topic** | Weekly review: tooling and probability (Week 1, Days 1–6) |
| **Phase** | 1 · Maths |
| **Reading** | None new. Optional re-read of the week's book-notes in the repo (MDL Ch 1–3, printed pp 1–65 (PDF viewer pp 29–93)) — summarised in section 3, no need to open the book |
| **Time budget** | 30 min: 10 min checklist · 5 min errata · 15 min knowledge check (10 questions) |

## 3. Review checklist — the week's ideas

Tick each line only if you can explain it out loud in two sentences *and* do the small example without notes. Anything you can't tick: open that day's README in the repo.

### Monday — NumPy, pandas, Matplotlib

- [ ] **Vectorisation**: do the work on the whole array at once, no Python loops. *Real life:* a cashier scanning a whole basket with one weigh-scale instead of item by item.
- [ ] **Axes**: `axis=0` collapses rows → one answer per **column**; `axis=1` collapses columns → one answer per **row**. On CCPP `X.shape = (9568, 5)`, `X.mean(axis=0)` has shape `(5,)`.
- [ ] **Mean, variance, std**: mean = centre; variance = average squared distance from the mean; std = its square root, back in the original units. NumPy's default `ddof=0`, pandas' default `ddof=1`.
- [ ] **Broadcasting**: `(X - X.mean(axis=0)) / X.std(axis=0)` standardises every column in one line.
- [ ] **dtype**: `np.array([1, 2, 3, 4.0])` becomes `float64` — one float upgrades them all.

### Tuesday — sample spaces, sum and product rules

- [ ] **Sample space** = every possible outcome; **event** = a subset of it.
- [ ] **Complement**: P(not A) = 1 − P(A).
- [ ] **Sum rule**: P(A or B) = P(A) + P(B) − P(A and B). Subtract the overlap once.
- [ ] **Conditional**: P(A | B) = P(A and B) / P(B) — "shrink the world to B, then look for A".
- [ ] **Product rule**: P(A and B) = P(A | B) · P(B). Only for independent events does it become P(A)P(B).
- [ ] **Total probability**: P(defect) = Σ P(defect | line) · P(line).

### Wednesday — joint, marginal, independence

- [ ] **Joint table**: every cell P(A = a, B = b); all cells add to 1.
- [ ] **Marginal**: add across a row or column ("sum out" the other variable).
- [ ] **Independence test**: A ⟂ B if P(A, B) = P(A) · P(B) for every cell.
- [ ] **Mutually exclusive ≠ independent**: if they can't co-occur, knowing one tells you the other didn't happen → dependent.
- [ ] **Chain rule**: P(A, B, C) = P(A | B, C) · P(B | C) · P(C).
- [ ] **Conditional independence**: A and B can be dependent overall but independent once you know C (this is what Naive Bayes assumes).

### Thursday — distributions

| Question you are asking | Distribution | Real-life cue | scipy.stats |
| --- | --- | --- | --- |
| One yes/no trial | Bernoulli(p) | Is this one part defective? | `bernoulli` |
| How many successes in n fixed trials? | Binomial(n, p) | Defective bulbs in a box of 10 | `binom` |
| How many events in a fixed time/space, no upper limit? | Poisson(λ) | Customer calls per hour | `poisson` |
| A continuous measurement piling up around a centre | Normal(μ, σ) | Ambient temperature, sensor noise | `norm` |

- [ ] Mean/variance: Binomial np, np(1−p); Poisson λ, λ; Normal μ, σ².
- [ ] **QQ plot**: points on the straight line → the fit is good; bending tails → heavier/lighter tails than normal.
- [ ] **Overdispersion**: count data with variance ≫ mean is *not* Poisson.
- [ ] **68–95–99.7 rule** for the normal: ±1σ, ±2σ, ±3σ.

### Friday — Bayes' theorem

- [ ] P(H | E) = P(E | H) · P(H) / P(E). Prior × likelihood, divided by the evidence.
- [ ] **Base-rate trap**: a good test for a rare thing still gives mostly false alarms.
- [ ] **Natural frequencies**: imagine 10,000 cases and count — it's the same maths, easier to trust.
- [ ] **Odds form**: posterior odds = prior odds × likelihood ratio, where LR = P(E | H) / P(E | not H).
- [ ] Reusing the posterior as the next prior is only valid if the two pieces of evidence are **conditionally independent** given the truth.
- [ ] Naive Bayes: P(class | x) ∝ P(class) · Π P(xᵢ | class); use logs and Laplace smoothing in practice.

### Saturday — lab: anomaly base rates

- [ ] You defined an abnormal event on CCPP, estimated a prior and conditionals from counts, did a Bayes update and confirmed it with Monte Carlo.
- [ ] Key lesson: treating "hot hour" and "high vacuum" as independent signals gave ≈ 0.53 while the direct count was ≈ 0.16 — correlated evidence counted twice makes you **overconfident**.
- [ ] Your one-page lab README is committed under `day6-sat-anomaly-base-rates/`.

**When to use it — Naive Bayes** (in the Algorithm coverage check): a fast, strong baseline for text and other many-feature, small-data classification (spam filters, ticket routing). If the features are few and strongly correlated (like CCPP's temperature and vacuum), logistic regression is usually the better choice, because it doesn't double-count overlapping evidence.

## 4. Book errata found this week (MDL Ch 1–3)

MDL page offset: printed page = PDF viewer page − 28. Every item was checked by running code during the week.

| Printed p (PDF p) | What the book says | What is correct now |
| --- | --- | --- |
| 1–4 (29–32) | Old minimum library versions | Use current versions (Colab / `requirements.txt`) |
| 6 (34) | 333 silently becomes 77 in a `uint8` array | NumPy 2 raises `OverflowError` for out-of-range Python ints; the wrap only happens with `.astype` |
| 12 (40) | p near 1 means the groups are the same | A large p means *no evidence* of a difference, not proof of sameness |
| 12 (40) | p "2.7 %" | Printed output is 0.0218; random runs differ |
| 12–13 (40–41) | `import matplotlib.pylab as plt` | `import matplotlib.pyplot as plt` |
| 25 (53), Eq 2.5 | P(A and B) = P(A)P(B) with no condition | Only for independent events; general form P(B \| A)P(A) |
| 25 (53) | Mutually exclusive reasoning ("P(B) = 0") | P(A and B) = 0; P(B) itself is not 0 |
| 27 (55) | (364/365)ⁿ presented as exact | An approximation; the exact product gives 0.507 at 23 people |
| 29 (57) | `randint(0, 364)` | `randint(0, 365)` — the upper bound is exclusive |
| 39 (67) | Simulation samples with replacement | `np.random.choice(50, 3, replace=False)`; result → 0.7745 |
| 44 (72) | `scipy.misc.face` | `scipy.datasets.face` (needs `pooch`) |
| 54 (82) | Normal pdf exponent −(x−μ)²/σ² | −(x−μ)²/(2σ²) |
| 54 (82) | Beta with a = b is uniform | Only when a = b = 1 |
| 61–62 (89–90) | Chains a second test by reusing the posterior | Valid only if the tests' errors are conditionally independent |
| 62 (90) | "uninformed prior" | Standard term: uninformative (flat) prior |
| 63 (91) | P(x) = Π P(xᵢ), features "independent" | P(x \| y) = Π P(xᵢ \| y): conditional independence given the class |
| 64 (92) | P(0 \| x) = P(x \| 0)P(0) | ∝, not = |
| 64 (92) | Bin [0, 3] into 0, 1, 2 by truncating | 3.0 truncates to 3, a fourth bin; use `np.clip(np.floor(x), 0, 2)` |

## 5. Sunday routine (instead of hands-on)

1. **Redo one missed question** from any day's knowledge check this week (the repo has them in each day folder). Write the corrected working in your notes. *Why:* the mistake you fix yourself is the one you don't repeat.
2. **Finish anything open in the Saturday lab** — especially Step 7 (the two-signal update that breaks). [Open the lab in Colab](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week01-probability/day6-sat-anomaly-base-rates/lab.ipynb).
3. **Push your notebooks** to GitHub (your solutions go in the TODO cells or a `solutions/` folder).

Done = one corrected question in your notes, the lab README committed, and the 10-question check below taken.

## 6. Notes prompts

- Which of this week's rules do I still reach for a formula sheet to use? Write it from memory now.
- In my own words: why does a 95 %-accurate alarm for a 1-in-100 event mostly cry wolf?
- One place in my own sensor data where two signals are correlated, so I must not multiply them as if independent.

## 7. Knowledge check — whole week (10 questions, 15 min)

1. **Predict the output (Mon).** With `a = np.array([[1, 2, 3], [4, 5, 6]])`, what do `print(a.mean(axis=0), a.mean(axis=0).shape)` and `print(a.sum(axis=1))` print?
2. **Sum rule (Tue).** One card from a 52-card deck. P(heart or king)?
3. **Product rule (Tue).** A tray has 20 parts, 3 of them defective. An inspector picks 2 without putting the first back. P(both defective)?
4. **Joint table (Wed).** Shift × defect, as probabilities: day & defect 0.02, day & OK 0.58, night & defect 0.03, night & OK 0.37. Find P(defect), P(defect | night), and say whether shift and defect are independent.
5. **Concept (Wed).** A part can be "scrapped" or "shipped", never both. Are those two events independent? One-line reason.
6. **Binomial (Thu).** Each bulb in a box of 10 is defective with probability 0.1, independently. P(exactly one defective)? P(at least one)?
7. **Poisson (Thu).** A help desk averages 3 calls an hour. P(no calls in an hour)? P(at most one)?
8. **Normal (Thu).** Ambient temperature ~ Normal(μ = 20 °C, σ = 5 °C). P(T > 30 °C)? About what fraction of hours fall between 15 and 25 °C?
9. **Bayes, real life (Fri).** 2 % of machines in a fleet have a worn bearing. A vibration test flags 90 % of worn bearings and 3 % of healthy ones. A machine is flagged. P(worn | flagged)? Then use the odds form to update for a *second, independent* test with the same accuracy that also flags it.
10. **What would go wrong if… (Fri/Sat).** You feed temperature *and* "feels-like temperature" into Naive Bayes as two separate features. What goes wrong with the predicted probabilities, and what would you do instead?

**Scoring:** 9–10 → start Week 2 as planned · 6–8 → re-read the weak day's README tonight · 0–5 → redo the weak day's book-notes and add 30 min before Monday's session.

## 8. Next week (Week 2: statistics and information theory) — preview

Week 1 asked "*if* I know the rules, what's likely?" Week 2 flips it: "*given* data, what can I conclude, and how sure am I?"

| Day | Topic | Reading | In one beginner line |
| --- | --- | --- | --- |
| Mon | Data types, summary stats, quantiles, box plots | MDL Ch 4, printed pp 68–83 (PDF viewer pp 96–111) | Median and IQR describe data that has outliers better than mean and std — like describing a street's house prices without one mansion skewing it |
| Tue | Missing data, covariance, Pearson vs Spearman | MDL Ch 4, printed pp 83–92 (PDF viewer pp 111–120); BITS C2 statistics | How to fill gaps honestly, and whether two sensors "move together" in a straight line (Pearson) or just in the same order (Spearman) |
| Wed | Hypothesis tests, t-test, p-values, confidence intervals | MDL Ch 4, printed pp 92–102 (PDF viewer pp 120–130); BITS C1 statistics | Is the new website button really better, or is it luck? |
| Thu | Sampling, CLT, bootstrap, chi-square | BITS C1 | Why averages are bell-shaped even when the raw data isn't; resampling your own data to get error bars |
| Fri | Entropy, cross-entropy, KL, mutual information (GAP) | Free: Bishop *PRML* §1.6 or Cover & Thomas Ch 2 | Measuring "surprise" — and the exact loss function every classifier and LLM is trained on |
| Sat | Lab: statistical EDA report | — | Full EDA + tests + drift check on CCPP or UCI household power; one-page README |

## 9. Tomorrow

Monday, Week 2: summary statistics, quantiles and box plots — you'll flag outliers in CCPP with the median and IQR.

## 10. GitHub

Committed today: `week01-probability/day7-sun-review/` (weekly-review.md), plus README and QUOTES.md updates.



## 11. Answers

<details>
<summary>Show answers</summary>


1. `[2.5 3.5 4.5] (3,)` then `[ 6 15]`. `axis=0` collapses the 2 rows → one mean per column: (1+4)/2, (2+5)/2, (3+6)/2. `axis=1` sums across each row: 1+2+3 = 6, 4+5+6 = 15.
2. 13/52 + 4/52 − 1/52 = 16/52 = **0.308**. The king of hearts is counted in both groups, so subtract it once.
3. (3/20) × (2/19) = 6/380 = **0.0158**. After the first defective is removed, only 2 defective remain among 19.
4. P(defect) = 0.02 + 0.03 = **0.05**. P(night) = 0.03 + 0.37 = 0.40, so P(defect | night) = 0.03/0.40 = **0.075**. **Not independent**: P(day)·P(defect) = 0.60 × 0.05 = 0.03, but the table says 0.02 (equivalently, the defect rate is 3.3 % on days vs 7.5 % at night).
5. **No — they are dependent.** Mutually exclusive: P(scrapped and shipped) = 0, but P(scrapped)·P(shipped) > 0. Knowing a part was shipped tells you for certain it was not scrapped.
6. P(X = 1) = 10 × 0.1 × 0.9⁹ = **0.387**. P(X ≥ 1) = 1 − 0.9¹⁰ = 1 − 0.349 = **0.651**.
7. λ = 3: P(0) = e⁻³ = **0.0498**. P(≤ 1) = e⁻³(1 + 3) = 4e⁻³ = **0.199**.
8. 30 °C is z = (30 − 20)/5 = 2 standard deviations up, so P(T > 30) = **0.0228** (about 2.3 % of hours). 15–25 °C is ±1σ → about **68 %** (exactly 0.683).
9. Evidence: 0.90 × 0.02 + 0.03 × 0.98 = 0.018 + 0.0294 = 0.0474. Posterior: 0.018/0.0474 = **0.380 (38 %)**. Odds form: prior odds 2 : 98; LR = 0.90/0.03 = 30; after one flag 60 : 98 (= 0.380 ✓); after a second independent flag 1800 : 98 → 1800/1898 = **0.948 (about 95 %)**. Valid only because the second test's errors are independent of the first's.
10. The two features carry almost the same information, but Naive Bayes multiplies their likelihoods as if they were separate evidence. The same evidence is **counted twice**, so posteriors are pushed towards 0 or 1 — **overconfident** (exactly what happened in Saturday's lab: 0.53 vs the true 0.16). Fix: keep only one of the pair (check the correlation matrix first), combine them into one feature, or use a model that handles correlation, such as logistic regression.

</details>
