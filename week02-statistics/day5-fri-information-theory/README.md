# Week 2 · Friday · Entropy, cross-entropy, KL divergence, mutual information

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week02-statistics/day5-fri-information-theory/exercise.ipynb)

**Phase 1 · Maths. GAP topic** (added beyond the two source syllabi). Plan reading: Bishop, *Pattern Recognition and Machine Learning*, §1.6, or Cover & Thomas, *Elements of Information Theory*, Ch 2. Both are free or library books, not in the course folder, so these notes teach the topic in full. As a book companion, see [book-notes.md](book-notes.md): Kneusel, *Math for Deep Learning*, Ch 6, "Kullback-Leibler Divergence", printed pp 151–153 (PDF viewer pp 179–181), plus the remark on p 144 (PDF p 172).

Files: [book-notes.md](book-notes.md) · [knowledge-check.md](knowledge-check.md) · [exercise.ipynb](exercise.ipynb)

All week you described data: centre, spread, correlation, tests. Today's four ideas measure something different: **uncertainty and surprise.** They matter because almost every classifier you will train, including every LLM, is trained by minimising a cross-entropy, and KL divergence shows up in drift monitoring, variational autoencoders, knowledge distillation and RLHF.

## 0. Words you need today

| Term | Plain meaning |
| --- | --- |
| Distribution P | A list of outcomes and their probabilities, adding up to 1. Example: payment method at a shop = {cash 0.5, UPI 0.4, card 0.1}. |
| Logarithm | log₂(8) = 3 because 2³ = 8. Logs turn multiplication into addition. log of a number below 1 is negative. |
| Bit | Unit of information when you use log₂. One bit = the answer to one fair yes/no question. |
| Nat | Same idea with the natural log ln. 1 nat = 1/ln 2 ≈ 1.443 bits. PyTorch and SciPy default to nats. |
| Surprise (self-information) | −log p(x). Rare events (small p) are very surprising; certain events (p = 1) have surprise 0. |
| Entropy H(P) | Average surprise of outcomes drawn from P. High = hard to predict. |
| Cross-entropy H(P, Q) | Average surprise when outcomes come from P but you *believe* Q. |
| KL divergence D_KL(P‖Q) | The **extra** surprise from believing Q instead of the truth P. Always ≥ 0. |
| Mutual information I(X; Y) | How much knowing X reduces your uncertainty about Y. 0 = useless for predicting Y. |
| Support | The outcomes with probability above 0. |
| Convention 0 · log 0 = 0 | An outcome that never happens adds nothing to an average. |

## 1. Surprise and entropy

**Real-life example.** Your morning train. On a line where the train is late 50 % of the time, the daily announcement ("late" / "on time") tells you a lot. On a line that is late 10 % of the time, "on time" is barely news; "late" is a shock, but rare. Entropy is the *average* news value per day.

**Equation.**

```
surprise(x) = −log₂ p(x)
H(P) = −Σₓ p(x) log₂ p(x)          (bits; use ln for nats)
```

**Worked calculation 1 — the two train lines.**

- 50/50 line: H = −(0.5 log₂ 0.5 + 0.5 log₂ 0.5) = −(0.5 × (−1) + 0.5 × (−1)) = **1 bit**.
- 90/10 line: log₂ 0.9 = −0.152, log₂ 0.1 = −3.322. H = −(0.9 × (−0.152) + 0.1 × (−3.322)) = 0.137 + 0.332 = **0.469 bits**.

The predictable line carries less than half the information per day.

**Worked calculation 2 — Titanic survival.** 342 of 891 passengers survived: p = 0.3838. H = −(0.3838 log₂ 0.3838 + 0.6162 log₂ 0.6162) = 0.3838 × 1.382 + 0.6162 × 0.698 = **0.961 bits**. You will reuse this number in the hands-on.

**Facts worth remembering.**

- H ≥ 0, and H = 0 only when one outcome is certain.
- For k outcomes, H ≤ log₂ k, reached by the uniform distribution. A fair die: log₂ 6 = 2.585 bits. Book's 13-outcome uniform: log₂ 13 = 3.700 bits.
- Entropy is about **probabilities, not values.** Relabelling outcomes (1, 2, 3 → "a", "b", "c") does not change H. Variance would change; entropy would not.

**Why use it.** Measuring how unpredictable a label or a categorical feature is; the split criterion in decision trees (information gain, Week 8); the "temperature" of an LLM's next-token distribution (high entropy = the model is unsure).

**Not for.** Comparing spread of numeric values (use SD/IQR). Entropy of a continuous variable ("differential entropy") can be negative and changes with units, so don't compare it across features.

## 2. Cross-entropy

**Real-life example.** A weather app says "80 % chance of rain". It doesn't rain. How bad was that forecast? Cross-entropy scores it by the surprise the app *should* feel: −ln(0.2) = 1.609 nats. Had it said 50 %, the score would be −ln(0.5) = 0.693. Had it said 10 % rain (90 % dry), only −ln(0.9) = 0.105. Confident and wrong is punished hard; confident and right costs almost nothing.

**Equation.**

```
H(P, Q) = −Σₓ p(x) log q(x)
```

P is the truth (or the data), Q is the model's belief.

**In classification** the truth for one example is one-hot: p = 1 for the correct class, 0 elsewhere. The sum collapses to one term:

```
loss for one example = −log q(correct class)
binary version (log loss): −[y log q + (1 − y) log(1 − q)]
```

**Worked calculation.** An image model outputs [cat 0.7, dog 0.2, rabbit 0.1]; the truth is cat. Loss = −ln 0.7 = **0.357 nats**. If the truth were rabbit: −ln 0.1 = **2.303 nats**. Averaged over a test set, this is exactly what `torch.nn.CrossEntropyLoss` and `sklearn.metrics.log_loss` report.

**Why use it.** It's the training loss for logistic regression, softmax classifiers and every LLM (next-token cross-entropy). Perplexity, the standard LLM metric, is just exp(average cross-entropy in nats).

**Not for.** Regression on continuous targets (use MSE/MAE). It's also not a readable business metric on its own: a log loss of 0.42 means little to a manager, so report accuracy or calibration too.

## 3. KL divergence

**Real-life example.** A shop's payment mix last month was P = {cash 0.5, UPI 0.4, card 0.1}. This month it is Q = {cash 0.3, UPI 0.6, card 0.1}. Has customer behaviour shifted, and by how much? KL gives one number.

**Equation and the key identity.**

```
D_KL(P‖Q) = Σₓ p(x) log( p(x) / q(x) )
H(P, Q) = H(P) + D_KL(P‖Q)       cross-entropy = unavoidable surprise + extra surprise
```

**Worked calculation (natural log).**

- cash: 0.5 × ln(0.5/0.3) = 0.5 × 0.5108 = 0.2554
- UPI: 0.4 × ln(0.4/0.6) = 0.4 × (−0.4055) = −0.1622
- card: 0.1 × ln(0.1/0.1) = 0
- D_KL(P‖Q) = **0.0932 nats**

Some terms are negative, but the total is never negative (Gibbs' inequality).

Check the identity: H(P) = 0.9433 nats, H(P, Q) = −(0.5 ln 0.3 + 0.4 ln 0.6 + 0.1 ln 0.1) = 1.0366 nats, and 0.9433 + 0.0932 = 1.0366. ✓

The other direction: D_KL(Q‖P) = 0.3 ln(0.3/0.5) + 0.6 ln(0.6/0.4) + 0 = −0.1532 + 0.2433 = **0.0900 nats**. Different: KL is **not symmetric**, so it is not a true distance.

**Why minimising cross-entropy = minimising KL.** When training, P is the data and is fixed, so H(P) is a constant. Lowering H(P, Q) can only lower D_KL(P‖Q). That's why "train with cross-entropy" and "make the model's distribution close to the data's" are the same thing.

**The zero trap.** If q(x) = 0 where p(x) > 0, the term is p log(p/0) = ∞. A drift check whose new month has an empty histogram bin blows up. Fixes: share the same bin edges for both months and add a small count to every bin (smoothing), or use the symmetric, always-finite Jensen–Shannon divergence.

**Which direction?** D_KL(P‖Q) with P = reference (training data, last month) and Q = the new data is the usual drift convention; the Population Stability Index (PSI) used in credit scoring is D_KL(P‖Q) + D_KL(Q‖P).

**Why use it.** Data-drift monitoring; variational autoencoders (Week 15); knowledge distillation (student matches teacher's probabilities); RLHF and DPO, where a KL penalty keeps the fine-tuned LLM close to its starting model (Week 21).

**Not for.** Distributions with non-overlapping support (it goes to ∞: use Jensen–Shannon or Wasserstein). And not as a symmetric "distance" in clustering or nearest-neighbour search.

## 4. Mutual information

**Real-life example.** A cricket captain wants to know: does winning the toss tell me anything about winning the match? If match results are just as uncertain after you know the toss, MI = 0. If knowing the toss removes some of the uncertainty, MI > 0.

**Equation (three equivalent forms).**

```
I(X; Y) = H(Y) − H(Y | X)                     uncertainty removed
        = Σₓ Σᵧ p(x, y) log( p(x, y) / (p(x) p(y)) )
        = D_KL( joint ‖ product of marginals )
```

The last form explains it: if X and Y are independent, p(x, y) = p(x) p(y) (Week 1 Wednesday), the ratio is 1, log 1 = 0, so MI = 0.

**Worked calculation — Titanic sex vs survival.**

| | died | survived | total |
| --- | --- | --- | --- |
| female | 81 | 233 | 314 |
| male | 468 | 109 | 577 |

1. H(survived) = 0.961 bits (section 1).
2. Females: p(survive) = 233/314 = 0.742 → H = 0.824 bits. Males: p = 109/577 = 0.189 → H = 0.699 bits.
3. H(survived | sex) = (314/891) × 0.824 + (577/891) × 0.699 = 0.290 + 0.453 = 0.743 bits.
4. I = 0.961 − 0.743 = **0.218 bits**, so knowing sex removes 0.218/0.961 ≈ **23 %** of the uncertainty about survival.

**Why use it.** Feature screening that catches *any* dependence, not only straight-line ones (`mutual_info_classif`, Week 9); information gain in decision trees is MI between a split and the label; ICA and representation learning.

**Not for.**

- **High-cardinality features.** A passenger's row number has MI = H(survived) = 0.961 bits with survival, the maximum possible, because each row identifies its own label. It's a lookup, not a pattern. Use adjusted MI or a held-out check.
- **Continuous variables without care.** Binned MI rises with the number of bins (bias), and the kNN estimator in sklearn changes with the random seed. Compare features only with the same estimator.
- Direction or sign: MI says "related", never "higher fare → more survival".

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| How unpredictable is this one variable? | Entropy H(P) | "Is the train announcement ever news?" |
| How good are my model's probabilities against the truth? | Cross-entropy / log loss | Scoring the weather app |
| How far has this distribution moved from the reference? | KL divergence D_KL(P‖Q) (smoothed), or PSI / Jensen–Shannon | This month's payment mix vs last month's |
| Does feature X tell me anything about target Y, in any shape? | Mutual information I(X; Y) | "Does the toss help predict the match?" |
| Is the relationship a straight line, and which way? | Pearson / Spearman correlation (Tuesday) | Temperature up, power down |

## Common mistakes

1. Mixing bits and nats. `scipy.special.rel_entr`, `scipy.stats.entropy` (default), `sklearn.metrics.mutual_info_score` and PyTorch all use nats. Divide by ln 2 = 0.693 to get bits.
2. Swapping KL arguments. `scipy.stats.entropy(p, q)` = D_KL(p‖q); the first argument is the one being averaged over.
3. Histograms with different bin edges for the two datasets. KL is then meaningless. Fix the edges from the reference data.
4. Forgetting smoothing, then reporting KL = inf.
5. Reading MI of a near-unique column as "very predictive".
6. Using PyTorch's `CrossEntropyLoss` on probabilities. It expects raw scores (logits) and applies log-softmax itself.

## Free references

- Bishop, *Pattern Recognition and Machine Learning*, §1.6 (free PDF on the author's Microsoft Research page).
- Cover & Thomas, *Elements of Information Theory*, Ch 2.
- Claude Shannon, "A Mathematical Theory of Communication" (1948), Part I.
- scikit-learn user guide: "Mutual information" under feature selection.
