# Week 1 · Friday · Bayes' theorem

**Phase 1 — Maths recap on real data** · Read: Kneusel, *Math for Deep Learning*, Ch 3, printed pp 59–65 (PDF viewer pp 87–93); BITS Course 3 (probability) · 90 min

## Why this day matters

Data usually tells you "how often the evidence appears when the cause is present" (a test's hit rate, how often spam contains "free", how big tumours are in malignant cases). Decisions need the reverse: "how likely is the cause, now that I see this evidence?" Bayes' theorem is the one-line formula that turns the first into the second. It's the reason a 99 %-accurate fraud detector can still be wrong most of the time it fires, the basis of the Naive Bayes classifier, and the idea behind regularisation as a "prior" (Week 3).

## Start here: new words

| Word | Meaning | Everyday example |
| --- | --- | --- |
| **Prior** P(H) | belief in a hypothesis H before the new evidence | 1 in 1,000 card payments is fraud |
| **Likelihood** P(E \| H) | how often the evidence E appears if H is true | the fraud detector flags 99 % of frauds |
| **Evidence** P(E) | how often E appears at all, from every cause | how often the detector flags anything |
| **Posterior** P(H \| E) | belief in H after seeing E | chance a flagged payment is really fraud |
| **Base rate** | the prior, when it's a population frequency | 0.8 % of the screened group has the disease |
| **Sensitivity** (recall, true-positive rate) | P(test + \| condition) | 0.9 for the book's mammogram |
| **False-positive rate** | P(test + \| no condition) = 1 − specificity | 0.07 for the book's mammogram |
| **Odds** | p / (1 − p) | p = 0.2 → odds 0.25, "1 to 4" |
| **Likelihood ratio** | P(E \| H) / P(E \| not H) | 0.99 / 0.02 = 49.5 |

You already know conditional probability, the product rule, the law of total probability (Tuesday) and conditional independence (Wednesday). Today uses all four.

## 1. Deriving Bayes' theorem

The product rule written both ways:

```
P(H, E) = P(E | H) · P(H) = P(H | E) · P(E)
⇒  P(H | E) = P(E | H) · P(H) / P(E)
```

The denominator comes from the law of total probability (sum over every cause):

```
P(E) = P(E | H) P(H) + P(E | not H) P(not H)            (two hypotheses)
P(E) = Σₖ P(E | Hₖ) P(Hₖ)                               (many hypotheses)
```

So the posterior is just "my cause's share of all the ways the evidence can happen".

**Worked example (factory).** Machine A makes 60 % of parts with 2 % defective; machine B makes 40 % with 5 % defective. A defective part turns up.
- A's share: 0.6 × 0.02 = 0.012. B's share: 0.4 × 0.05 = 0.020. Total 0.032.
- P(B | defective) = 0.020 / 0.032 = **0.625**. B makes fewer parts but most defects.

## 2. Base rates and natural frequencies

Bank example: 0.1 % of payments are fraud; the detector flags 99 % of frauds and 2 % of honest payments.

Count 100,000 payments: 100 frauds → 99 flagged. 99,900 honest → 1,998 flagged. Flagged total = 2,097, of which 99 are fraud: **P(fraud | flag) = 0.047**.

The formula gives the same: 0.99 × 0.001 / (0.99 × 0.001 + 0.02 × 0.999) = 0.0472.

**Lesson:** when the condition is rare, even a small false-positive rate on the huge "no" group produces most of the positives. Counting people (natural frequencies) is the fastest way to sanity-check any Bayes answer.

## 3. Updating, and the odds form

Posterior becomes the new prior when more evidence arrives. With two hypotheses it's easiest in **odds**:

```
posterior odds = prior odds × likelihood ratio
odds = p / (1 − p),   p = odds / (1 + odds)
```

Fraud example: prior odds = 1/999 = 0.001001. LR = 0.99/0.02 = 49.5. Posterior odds = 0.04955 → p = 0.0472 ✔.
A second, independent flag: odds = 0.04955 × 49.5 = 2.453 → **p = 0.710**.

Each independent piece of evidence just multiplies the odds by its LR (or adds its log-LR). The "independent" part matters: two alarms triggered by the same glitch are not two pieces of evidence.

## 4. Bayes as a classifier (preview of Naive Bayes, Week 7)

For classes y and features x:

```
P(y | x) ∝ P(x | y) · P(y)                 (drop P(x): same for every class)
Naive:  P(x | y) ≈ Πᵢ P(xᵢ | y)            (features independent within each class)
Predict: argmax_y [ log P(y) + Σᵢ log P(xᵢ | y) ]
```

**Spam example.** P(spam) = 0.3; "free" appears in 40 % of spam, 5 % of normal mail.
Scores: spam 0.3 × 0.4 = 0.12, normal 0.7 × 0.05 = 0.035 → P(spam | "free") = 0.12/0.155 = **0.774**.
Add the word "meeting" (2 % of spam, 10 % of normal mail): spam 0.12 × 0.02 = 0.0024, normal 0.035 × 0.1 = 0.0035 → P(spam) = **0.407**. One word changed the verdict.

Two practical fixes:
- **Laplace smoothing:** add a small count α to every (feature value, class) cell, so an unseen value doesn't force a probability of 0.
- **Logs:** multiplying hundreds of probabilities underflows to 0.0. Sum log-probabilities instead.

## 5. What the breast-cancer data shows (scikit-learn copy, 569 tumours)

`load_breast_cancer()` codes **0 = malignant, 1 = benign**. Malignant: 212 / 569 = 0.373.

Mean radius binned at 12, 15 and 18:

| Bin | Benign | Malignant | P(bin \| M) | P(bin \| B) | P(M \| bin) |
| --- | --- | --- | --- | --- | --- |
| < 12 | 163 | 6 | 0.0283 | 0.4566 | 0.0355 |
| 12–15 | 181 | 45 | 0.2123 | 0.5070 | 0.1991 |
| 15–18 | 13 | 69 | 0.3255 | 0.0364 | 0.8415 |
| ≥ 18 | 0 | 92 | 0.4340 | 0.0000 | 1.0000 |

Bayes on the likelihoods reproduces the direct row fractions exactly, as it must. With a 5 % prior instead of 37 %, the 15–18 posterior drops from 0.84 to **0.32**.

Adding a second feature (mean concave points ≥ 0.05) with the naive product gives 0.983 for the 15–18 bin, but the true fraction in that cell is 0.922 (59 of 64). Radius and concave points are correlated, so the naive model counts the same evidence twice and becomes **overconfident**.

## Common mistakes

- **Swapping the conditional:** reporting P(+ | disease) when asked for P(disease | +).
- **Ignoring the base rate:** forgetting the huge "no" group in the denominator.
- **Using the false-positive rate as P(evidence):** P(+) needs the total over all causes.
- **Trusting the dataset's class mix as the real-world prior:** curated datasets are often balanced or enriched.
- **Chaining updates on correlated evidence:** only conditionally independent evidence multiplies cleanly.
- **sklearn label coding:** in `load_breast_cancer`, target 0 is malignant.

## Free references

- 3Blue1Brown, "Bayes theorem, the geometry of changing beliefs" (YouTube)
- Seeing Theory, chapter "Bayesian Inference" → Bayes' theorem: https://seeing-theory.brown.edu/
- Blitzstein & Hwang, *Introduction to Probability*, Ch 2 (free PDF at probabilitybook.net)
- scikit-learn user guide, Naive Bayes: https://scikit-learn.org/stable/modules/naive_bayes.html
