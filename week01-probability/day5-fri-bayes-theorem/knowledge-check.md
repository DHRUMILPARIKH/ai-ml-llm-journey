# Knowledge check · Week 1 · Friday · Bayes' theorem

Take it **after** the concept, book notes and hands-on. Part A is the quick check. Part B is the post-learning analysis quiz.

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book notes + 30 min extra on Sunday.

## Part A — Quick check

1. In P(B | A) = P(A | B) · P(B) / P(A), name each of the four pieces. Why is P(A | B) usually **not** equal to P(B | A)?
2. A machine has a real fault in 2 % of hours. Its alarm fires in 95 % of fault hours and in 10 % of normal hours. The alarm just fired. What is P(fault | alarm)?
3. Predict the output:

   ```python
   import numpy as np
   prior = np.array([0.5, 0.3, 0.2])
   lik   = np.array([0.1, 0.4, 0.5])
   post  = prior * lik
   print(post.argmax(), round(post.sum(), 2))
   print(np.round(post / post.sum(), 3))
   ```

## Part B — Post-learning analysis quiz

4. **Pick the method.** Your phone must label each incoming SMS as spam or not, using which of 5,000 words appear in it. Which approach would you use, and why not the others?
   (a) Estimate the full joint probability of all 5,000 words for each class, then apply Bayes.
   (b) Apply Bayes, assume the words are independent within each class, add log-probabilities and pick the larger score.
   (c) Always predict the more common class.
5. A bottling plant has two lines. Line 1 makes 70 % of bottles and 1 % of them leak. Line 2 makes 30 % and 4 % of them leak. A leaking bottle turns up. What is the probability it came from Line 2?
6. **From the book.** In the second-mammogram update, P(no cancer) changes from 0.992 to 0.906. Why? And what unstated assumption does chaining the two tests make?
7. **From your hands-on.** Using the dataset's prior P(malignant) = 0.373, you found P(malignant | mean radius in [15, 18)) ≈ 0.84, with likelihoods P(bin | malignant) = 0.3255 and P(bin | benign) = 0.0364. If the same likelihoods held in a setting where only 5 % of cases are malignant, what would the posterior be? What does this tell you about the 0.84?
8. **What would go wrong if…** you built a Naive Bayes classifier from today's radius bins with no smoothing, and a new sample has mean radius ≥ 18 but every other feature looks clearly benign?

<details>
<summary>Answers</summary>

1. P(B | A) = **posterior**, P(A | B) = **likelihood**, P(B) = **prior**, P(A) = **evidence** (marginal). They differ because P(B | A) = P(A | B) · P(B) / P(A): they're equal only when P(A) = P(B). Example: P(wet road | rain) ≈ 1, but P(rain | wet road) is lower (sprinklers, washing).
2. Evidence = 0.95 × 0.02 + 0.10 × 0.98 = 0.019 + 0.098 = 0.117. Posterior = 0.019 / 0.117 = **0.162 (≈ 16 %)**. Most alarms are false because faults are rare.
3. `1 0.27` then `[0.185 0.444 0.37 ]`. Unnormalised: [0.05, 0.12, 0.10]; the largest is index 1; the sum is 0.27; divide each by 0.27.
4. **(b)**. (a) needs a probability for every combination of 5,000 words, which no dataset can estimate. (c) ignores the message. (b) needs only one count per word per class, and logs prevent underflow when multiplying thousands of small numbers.
5. Line 2: 0.30 × 0.04 = 0.012. Line 1: 0.70 × 0.01 = 0.007. P(Line 2 | leak) = 0.012 / 0.019 = **0.632**. Line 2 is less than a third of output but produces most leaks.
6. Because the prior was updated to P(cancer) = 0.094, and the two cases must still sum to 1: 1 − 0.094 = 0.906. The hidden assumption: the two tests' errors are **independent given the true state** (conditional independence). If they share a cause of error, 57 % overstates the risk.
7. 0.3255 × 0.05 / (0.3255 × 0.05 + 0.0364 × 0.95) = 0.01627 / 0.05087 = **0.320**. The 0.84 is tied to this dataset's class mix (37 % malignant). The likelihoods carry over to a new setting; the prior doesn't. Always ask what the real base rate is.
8. In training, **no benign sample** had radius ≥ 18, so P(bin | benign) = 0. That zero multiplies the whole benign score to 0, so the model says "malignant, probability 1.0" no matter what the other features say. Fix: Laplace smoothing (add a small count to every cell; `alpha` in scikit-learn). With `alpha = 1` the radius-only posterior becomes 0.989 instead of 1.0.

</details>
