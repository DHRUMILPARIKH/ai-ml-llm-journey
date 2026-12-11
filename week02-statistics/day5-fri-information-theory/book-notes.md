# Book notes · Week 2 · Friday · Entropy, cross-entropy, KL, mutual information

**Today's plan lists a free reading** (Bishop, *PRML* §1.6, or Cover & Thomas, Ch 2). Neither is in the course folder, so the full topic is taught in this folder's [README](README.md).

The course book that does touch today's topic is Kneusel's *Math for Deep Learning*. It has no chapter on information theory, but its linear-algebra chapter has a short section on KL divergence: **Ch 6 "More Linear Algebra", section "Kullback-Leibler Divergence", printed pp 151–153 (PDF viewer pp 179–181)**, introduced by a remark in "Vector Norms and Distance Metrics", **printed p 144 (PDF viewer p 172)**. The book does not cover entropy, cross-entropy or mutual information.

You don't need to open the book. Every number below was re-run in code (NumPy 2.5, SciPy 1.18).

## 1. Norms vs distances, and why KL is "used as one" (p 144)

**The idea.** The section on vector norms says people in deep learning use "norm" and "distance" loosely. A proper distance should give the same answer whichever way round you feed it the two inputs: f(x, y) = f(y, x). The book's example of something called a distance that breaks this rule is the KL divergence.

**Checked and extended.** Correct. A true distance (a *metric*) needs three properties: it is zero only for identical inputs, it is symmetric, and it obeys the triangle inequality (going via a third point is never shorter). KL fails both symmetry and the triangle inequality.

**Analogy.** The "distance" from home to office by a one-way road system: 4 km there, 6 km back. Useful for planning, but not a distance in the strict sense.

**Why it matters for ML.** Algorithms that assume a metric (k-nearest neighbours with tree indexes, k-means) can misbehave if you plug KL in. Use it where the direction has a meaning: "data P, model Q".

## 2. Definition: relative entropy, bits vs nats (p 151)

**The idea.** KL divergence, also called *relative entropy*, compares two probability distributions over the same outcomes: lower means more alike, 0 means identical. The book gives the discrete formula D_KL(P‖Q) = Σ P(x) log₂(P(x)/Q(x)), says the result is in bits with log₂ and in nats with ln, names SciPy's `scipy.special.rel_entr` as the implementation (natural log, so nats) and points out again that D_KL(P‖Q) ≠ D_KL(Q‖P).

**Checked.** The formula and the facts are right. One thing to note now, because it matters on the next page: the formula is printed with log₂, but the code uses `rel_entr`, which uses ln. So the book's printed results are in **nats**, not bits.

**Analogy.** Your phone's keyboard learnt your typing from English messages (Q). You start texting in Gujarati transliteration (P). The suggestions now fit badly. KL(P‖Q) measures how many extra "surprises" per word the keyboard suffers because its model is the old one.

**Why it matters for ML.** It's the gap between the data distribution and the model's distribution, the thing cross-entropy training shrinks (README, section 3).

## 3. The worked example: uniform vs two binomials (pp 151–152)

**The book's example.** Draw 1,000,000 values from three distributions over the outcomes 0–12: a uniform one (every value equally likely) and two binomials B(12, 0.9) and B(12, 0.4) (12 trials with success chance 0.9 or 0.4 per trial, count the successes). Turn each sample into a histogram with `np.bincount`, divide by the total to get probabilities, then compute KL of each binomial against the uniform with `rel_entr(...).sum()`. One run gave D_KL(B(12,0.9)‖uniform) = 1.1826 and D_KL(B(12,0.4)‖uniform) = 0.6218.

**Numbers checked.** I also computed the exact values from the formulas, with no sampling:

| Quantity | Book (one run) | Exact | My run (seed 0) |
| --- | --- | --- | --- |
| D_KL(B(12, 0.9) ‖ U) | 1.1826 | 1.1847 nats = 1.709 bits | 1.1827 nats |
| D_KL(B(12, 0.4) ‖ U) | 0.6218 | 0.6194 nats = 0.894 bits | 0.6196 nats |

So the book's numbers are fine and are in nats. A neat shortcut: when Q is uniform over 13 values, D_KL(P‖U) = ln 13 − H(P) in nats. B(12, 0.9) has low entropy (1.99 bits, it's piled up at 10–12), so it sits far from uniform; B(12, 0.4) has 2.81 bits, closer to the uniform's maximum of log₂ 13 = 3.70 bits.

**The reverse direction, which the book doesn't run.** Exact D_KL(U‖B(12, 0.9)) = 7.52 nats, more than six times 1.18. And with the *sampled* histograms it is infinite: in a million draws from B(12, 0.9), the outcomes 0, 1 and 2 never appear (their probabilities are about 10⁻¹², 10⁻¹⁰ and 10⁻⁹), so Q has zeros where the uniform P doesn't. This is the zero trap from the README in a real example.

**Analogy.** A shop's footfall by hour. A shop busy only in the evening (B(12, 0.9)) is very unlike "equally busy all day" (uniform). A shop busy around midday with a spread (B(12, 0.4)) is less unlike it.

**Why it matters for ML.** It's the exact recipe of a drift check: histogram both datasets on the same bins, normalise, sum `rel_entr`. You do that today on CCPP.

## 4. Checking by eye: Figure 6-1 (p 153)

**The idea.** The book plots the three histograms and argues that B(12, 0.4) is centred and spread over more values, so it "looks" more uniform than B(12, 0.9). The smaller KL agrees with the picture.

**Checked.** Agreed, and the entropies above put a number on "spread over more values".

**Why it matters for ML.** Always plot the two distributions next to a drift number. A KL value alone doesn't tell you *which* bins moved; the per-bin terms from `rel_entr` (before `.sum()`) do.

## Errata and outdated code

| Page | What the book says | What is correct now |
| --- | --- | --- |
| 151 | Formula with log₂ and "output is in bits"; the code then uses `rel_entr` | `rel_entr` uses ln, so the printed results (1.1826, 0.6218) are in **nats**. In bits they would be about 1.71 and 0.89. Label units every time. |
| 152 | `p` is "a 12-element vector" | `randint(0, 13)` gives 13 values (0–12), so `p` has **13** elements. Same for `q` and `w`. |
| 152 | `np.bincount(q)` with no length given | Safe here only by luck: if the largest value isn't drawn, the array is shorter and `rel_entr` fails on mismatched shapes. Use `np.bincount(x, minlength=13)`. |
| 152 | `np.random.randint`, `np.random.binomial`; "NumPy uses the Mersenne Twister" | True for the legacy `np.random` functions. Current NumPy recommends `rng = np.random.default_rng(seed)` with `rng.integers(0, 13, N)` and `rng.binomial(12, 0.9, N)`; its default generator is PCG64. |
| 311 (index) | "Kullback-Leiber divergence" | Spelling: Kullback-**Leibler**. |
| 144 | KL breaks the symmetry property | Also breaks the triangle inequality, so it fails two of the metric rules. |

## What today's README adds beyond the book

Entropy, cross-entropy (the loss every classifier and LLM is trained on), the identity H(P, Q) = H(P) + D_KL(P‖Q), the zero trap and smoothing, Jensen–Shannon and PSI, and mutual information with a worked Titanic example.
