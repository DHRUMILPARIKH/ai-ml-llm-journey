# Book notes · Week 1 · Friday · Bayes' theorem

**Kneusel, *Math for Deep Learning*, Ch 3 "More Probability", sections "Bayes' Theorem" to the chapter Summary, printed pp 59–65 (PDF viewer pp 87–93).** Companion syllabus item: BITS Pilani WILP, Course 3 (probability).

You don't need to open the book. Each section is explained below in plain words, with every number re-checked in code.

## 1. Bayes' theorem: deriving it in four lines (p 59)

**The idea.** The product rule (Tuesday) can be written two ways, because "A and B" is the same event as "B and A":

- P(A, B) = P(A | B) · P(B)
- P(A, B) = P(B | A) · P(A)

Set the two right-hand sides equal and divide by P(A):

**P(B | A) = P(A | B) · P(B) / P(A)**   (the book's Equation 3.1)

That's all Bayes' theorem is: a way to **flip** a conditional probability. You know "how often the evidence shows up when the cause is there" and want "how likely the cause is now that you've seen the evidence".

**The book's names for the four pieces** (learn these, they appear everywhere in ML):

| Piece | Name | Plain meaning |
| --- | --- | --- |
| P(B) | **prior** | what you believed before seeing the evidence |
| P(A \| B) | **likelihood** | how often you'd see this evidence if B were true |
| P(A) | **evidence** (marginal) | how often you'd see this evidence at all, whatever the cause |
| P(B \| A) | **posterior** | what you believe after seeing the evidence |

**Real-life analogy.** Your phone buzzes at 2 a.m. "Is it an emergency?" The prior is how rare emergencies are. The likelihood is how often emergencies come with a 2 a.m. call. The evidence is how often you get 2 a.m. calls for any reason (wrong numbers, spam). The posterior is your updated worry.

**Why it matters for ML.** Every classifier that outputs "probability of class y given features x" is estimating a posterior P(y | x). Bayes' theorem tells you how that posterior is built from class frequencies (priors) and how the features look inside each class (likelihoods).

## 2. Cancer or not, redux (pp 60–61)

**The idea.** The book returns to its Chapter 2 opening example (you met it on Tuesday): a screening mammogram is positive. What is the chance of breast cancer?

The book's numbers (it says they're for illustration only):

- likelihood P(+ | cancer) = 0.9 (the test catches 90 % of cancers)
- prior P(cancer) = 0.008 (0.8 % of women in the group)
- false-positive rate P(+ | no cancer) = 0.07

The key step is the **evidence** P(+). It is *not* 0.07. You get it with the **law of total probability** (Tuesday): add up the ways to get a positive.

P(+) = 0.9 × 0.008 + 0.07 × 0.992 = 0.0072 + 0.06944 = 0.07664

P(cancer | +) = 0.0072 / 0.07664 = **0.0939 ≈ 9 %** ✔ (checked in code; the book prints 0.094)

**Why so low?** Count it as people. Out of 1,000 women: 8 have cancer, and about 7 of them test positive. Of the 992 without cancer, about 69 test positive anyway. So of ~76 positives, only ~7 are real: about 9 %. The healthy group is so much bigger that its small error rate swamps the true cases. This is the **base-rate fallacy**: many doctors in the study the book cites answered "90 %", which is P(+ | cancer), not P(cancer | +).

**Real-life analogy.** A shop's security gate beeps. Almost every beep is a customer with a forgotten tag, not a thief, because customers vastly outnumber thieves.

**Why it matters for ML.** A fraud or fault detector with 99 % recall can still produce mostly false alarms when the event is rare. That's why you'll study precision vs recall (Week 7) and why accuracy alone lies on imbalanced data.

## 3. Updating the prior (pp 61–62)

**The idea.** After the first positive test, 9.4 % is the new belief. If a second, independent mammogram is also positive, use 0.094 as the **new prior** and run Bayes again:

P = 0.9 × 0.094 / (0.9 × 0.094 + 0.07 × 0.906) = **0.572 ≈ 57 %** ✔ (with the unrounded 0.0939 you get 0.5714: same answer)

Note that P(no cancer) also moves, from 0.992 to 0.906, because the two must still add up to 1.

**Today's posterior is tomorrow's prior.** That's the Bayesian way of learning from a stream of evidence.

**Where priors come from (book, p 62).** From real belief or data (here, the rate in the general population). When you know nothing, people use a flat (uniform) prior. The book calls this the "uninformed prior"; the standard term is **uninformative** (or non-informative) prior.

**Real-life analogy.** A batsman edges two balls in a row in the slips' direction. After the first edge you think "maybe a bad shot". After the second you update, and now you think "he's struggling against this bowler".

**Hidden assumption (the book doesn't say it).** Chaining the update like this assumes the two tests make their errors **independently, given the true state** (conditional independence, previewed on Wednesday). If whatever fooled the first reader (say, dense tissue) also fools the second, the 57 % is too high.

**Why it matters for ML.** Online learning, Kalman filters, spam filters that learn from your clicks, and Bayesian A/B testing all repeat this "posterior becomes prior" loop.

## 4. Bayes' theorem in machine learning: Naive Bayes (pp 62–64)

**The idea.** Turn Bayes into a classifier. For each class y, compute

P(y | x) = P(x | y) · P(y) / P(x)

and pick the class with the biggest value.

The book makes three moves:

1. **Drop the denominator.** P(x) is the same for every class, so it doesn't change which class wins. The leftover P(x | y)·P(y) is the **unnormalised posterior**. Divide by the sum over classes if you want real probabilities back.
2. **Estimate P(y) by counting.** Class frequency in the training data. (This assumes the training mix matches the real world; see the hands-on, where changing the prior from 37 % to 5 % changes the answer a lot.)
3. **The naive step.** x has many features (x₀, x₁, …). Estimating their full joint probability needs huge data. So assume the features are independent **within each class**, and multiply:
   P(x | y) ≈ P(x₀ | y) · P(x₁ | y) · … · P(xₙ₋₁ | y)
   That assumption is almost never true (neighbouring pixels are not independent), hence "naive". It still works surprisingly well, and early spam filters were built this way.

**Continuous features.** Two workarounds: **bin** them into categories, or assume each feature is **normal within each class** and plug its per-class mean and standard deviation into the normal density (that's Gaussian Naive Bayes).

**Worked example (not in the book; checked in code).** Spam filter. 30 % of messages are spam. The word "free" appears in 40 % of spam and 5 % of normal mail.
Spam score 0.3 × 0.4 = 0.12; normal score 0.7 × 0.05 = 0.035. Spam wins. Normalised: 0.12 / 0.155 = **0.774**.

**Real-life analogy.** A shopkeeper guesses "tourist or local?" from clues (big backpack, asks for directions, pays in cash). Each clue is scored separately and the scores are multiplied, even though backpack and asking for directions clearly go together.

**Why it matters for ML.** Naive Bayes is a fast, strong baseline for text (Week 7 and Week 11). The "drop the denominator, compare scores" trick also explains why softmax outputs and LLM next-token scores are often handled as unnormalised log-scores.

**Two practical traps the book doesn't mention** (both covered in today's hands-on):

- **Zero counts.** If a feature value never appears in a class in training, its probability is 0 and wipes out the whole product. Fix: add a small count to every cell (Laplace smoothing; scikit-learn's `alpha`).
- **Underflow.** Multiplying hundreds of small probabilities rounds to 0.0 in floating point. Add **log**-probabilities instead. (0.01 multiplied 400 times prints 0.0; the sum of logs is a healthy −1842.07.)

## 5. Bayesians and frequentists (p 64) and the chapter summary (p 65)

**The idea.** Bayesians treat probability as a degree of belief that evidence updates. Frequentists treat it as the long-run frequency of repeated experiments. The book says the old fight is fading and both toolkits are useful. Chapter 4 (Week 2) switches to the frequentist view: hypothesis tests and p-values, the way most published ML results are reported.

**Real-life analogy.** A weather forecaster saying "70 % chance of rain tomorrow" is speaking like a Bayesian (there is only one tomorrow). A factory reporting "2 % of units fail" is speaking like a frequentist (millions of units).

**Why it matters for ML.** Regularisation is a Bayesian prior in disguise (Week 3: L2 = Gaussian prior). Model comparisons with confidence intervals are frequentist (Week 2). You'll use both.

## Errata and outdated points

No code appears on these pages, so there is no outdated API today. Every number was re-computed in Python.

| Page | What the book says | What is correct / clearer |
| --- | --- | --- |
| 61 | P(cancer \| +) = 0.094 | 0.0939 (rounding only; ✔). Second update 0.572 vs 0.5714 with unrounded prior: same conclusion |
| 61–62 | Chains a second positive test by reusing the posterior as the prior | Valid only if the two tests' errors are independent given the true state (conditional independence). Correlated errors make 57 % an overestimate |
| 62 | "uninformed prior" | Standard term: **uninformative** (non-informative, flat) prior |
| 63 | Writes P(x) = P(x₀)P(x₁)…P(xₙ₋₁) "ignoring y" and calls the features "independent" | It should read **P(x \| y) = ∏ P(xᵢ \| y)**, and the assumption is **conditional independence given the class**. Plain independence would make P(x) identical for every class and the classifier useless |
| 64 | P(0 \| x) = P(x \| 0)P(0) | Should be **∝** (proportional to), not =. The book calls it "unnormalized", but the equals sign is wrong as written |
| 64 | Bin a feature in [0, 3] into 0, 1, 2 "by truncating the fractional part" | A value of exactly 3.0 truncates to 3, a fourth bin (checked: `np.trunc(3.0) = 3`). Use `np.clip(np.floor(x), 0, 2)` or `np.digitize` |

**What today's brief adds beyond the book:** the odds form of Bayes (multiply by a likelihood ratio), natural-frequency counting for intuition, Laplace smoothing and log-probabilities, and a real-data check that the "naive" assumption makes posteriors overconfident when features are correlated.
