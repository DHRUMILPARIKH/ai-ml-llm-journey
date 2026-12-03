# Book notes · Week 1 · Tuesday · Sample spaces, sum and product rules

**Kneusel, *Math for Deep Learning*, Ch 2 “Probability”, printed pp 17–32 (PDF viewer pp 45–60)**

You don't need to open the book. Each section is explained below in plain words, with real-life examples and the book's mistakes flagged.

## Why the chapter starts here (p 17)

Probability is everywhere in deep learning: a classifier's output is a probability, classes in real data appear at different rates, and network weights start as random draws. The book's other point: humans are bad at probability, so you learn the rules instead of trusting your gut.

## 1. Basic words (pp 18–19)

- **Probability:** a number from 0 (never) to 1 (certain). 0.25 = 25 %.
- **Interval brackets:** `[0, 1]` includes both ends, while `[0, 1)` includes 0 but not 1. `np.random.random()` returns values in `[0, 1)`: it can return 0 but never exactly 1.
- **Sample space:** every possible outcome. Coin: {H, T}. Die: {1, …, 6}. These are *discrete*. A sensor reading between 0 and 1 has a *continuous* sample space, which is the usual case in deep learning.
- **Event:** one outcome or a group of outcomes you care about, e.g. “roll a 4”.
- **Random variable:** a name for the outcome before you know it. The book writes discrete ones in capitals (X) and continuous ones in lower case (x). P(X = heads) = 0.5 reads “the chance X comes out heads is 0.5”.
- **Continuous variables:** you ask about ranges, not exact values. P(random number in [0, 0.25)) = 0.25.

## 2. Humans are bad at probability (pp 19–21)

**Monty Hall:** three doors, a car behind one. You pick a door, the host (who knows) opens a different door with a goat, and offers you the switch. **Switch: you win 2/3 of the time.** Why: your first pick is right only 1/3 of the time. In the other 2/3, the host is forced to reveal the only other goat, so the remaining door must hold the car.

**Cancer or not?** A screening test: 0.8 % of women in their 40s have the disease, the test catches 90 % of them, and 7 % of healthy women also test positive. Picture 1,000 women: 8 have it, and about 7 of those test positive. Of the 992 without it, about 69 test positive. So of 76 positives, only 7 are real: **about 9 %**, not the 70–90 % many doctors guessed. The lesson: always account for how rare the condition is (the **base rate**). Friday's Bayes' theorem formalises this.

**Industrial parallel:** if a fault is rare, most alarms will be false even when the detector is good. That's Saturday's lab.

## 3. Probability of an event (pp 21–24)

```
0 ≤ P(A) ≤ 1                          (2.1)
Σ P(all outcomes) = 1                  (2.2)
P(not A) = 1 − P(A)   (complement)     (2.3)
```

Die: P(not 4) = 1 − 1/6 = 5/6 ≈ 0.833.

**Counting method:** if you can list every outcome and each is equally likely, P(event) = (ways it happens) / (all ways).
- Two dice: 36 combinations, and 6 of them sum to 7, so P(7) = 6/36 ≈ 0.167. Only 1 way gives 2 or 12, so P = 1/36 ≈ 0.028.
- Three coins: P(0 heads) = 1/8, P(1) = 3/8, P(2) = 3/8, P(3) = 1/8.

The book checks the coin table with a 1,000,000-run simulation and gets 0.125 / 0.375 / 0.375 / 0.125. That's the habit for this whole programme: **compute it, then simulate it.**

## 4. Sum rule (p 24) and mutually exclusive vs independent

- **Mutually exclusive:** the two events can't both happen (heads and tails on one flip).
- **Independent:** one event happening doesn't change the other's chance (two separate coins).
- These are different things. Mutually exclusive events (with nonzero chances) are actually *dependent*: if one happens, the other's chance drops to 0.

Sum rule, mutually exclusive case: **P(A or B) = P(A) + P(B)**. Die: P(4 or 5) = 1/6 + 1/6 = 1/3.

## 5. Product rule (p 25)

**P(A and B) = P(A) · P(B)**, but **only when A and B are independent.**

⚠️ **The book states this as if it always holds** (Eq. 2.5) and only adds the general version later (Eq. 2.8, p 31: P(A and B) = P(B | A) · P(A)). Learn the general one: it's always correct, and the simple one is the special case where P(B | A) = P(B).

The book's example: 50 % female × 80 % brown-eyed = 40 % brown-eyed females. That's fine, because eye colour doesn't depend on sex. Then × lightning risk (≈ 1 in 1.22 million per year): out of ~331 million in the US, about 109 brown-eyed women struck per year. That matches roughly 270 strikes × 0.4 = 108. A nice sanity check of a calculation against real counts.

## 6. Sum rule revisited (pp 25–26)

When events **can overlap**: **P(A or B) = P(A) + P(B) − P(A and B).**

Coin hoard: 20 coins, 12 Roman, 9 silver, 6 of them silver *and* Roman. Adding 9/20 + 12/20 = 1.05, which is more than 1 and so impossible, because the 6 silver Roman coins were counted twice. Subtract them once: (9 + 12 − 6)/20 = **0.75.**

**Real life:** in a maintenance log, P(pump fault or valve fault) needs the overlap subtracted when both fail together.

## 7. The birthday paradox (pp 26–30)

How many people before there's a better-than-50 % chance two share a birthday? **23**, far fewer than most people guess. The reason is that the number of *pairs* grows fast: 23 people make C(23, 2) = 253 pairs.

The book's route: P(one pair doesn't match) = 364/365. With n pairs, P(no match) ≈ (364/365)ⁿ, which drops below 0.5 at n = 253.

⚠️ **Two things to know:**
1. That formula treats the 253 pairs as independent. They aren't quite (if A = B and B = C, then A = C). So it's an *approximation*. The exact calculation multiplies 365/365 × 364/365 × … × 343/365 for 23 people, which gives P(no match) = 0.4927, so P(shared) = **0.507**. Same answer, 23, but now you know why it's exact.
2. **Bug in the book's simulation code:** `np.random.randint(0, 364)` returns 0–363, which is only 364 days. It should be `randint(0, 365)`. The effect is tiny, but it's a classic off-by-one.

**Where this matters in engineering:** hash collisions and duplicate IDs. Collisions happen much sooner than intuition says.

## 8. Conditional probability (pp 30–31)

Bag: 8 red, 2 blue.
- **Put the marble back** after drawing: the second draw is unaffected, so the draws are **independent**. P(blue) stays 0.2.
- **Keep the marble:** the bag changes. After keeping a red, P(red again) = 7/9 ≈ 0.78. The draws are **dependent**.

**P(B | A)** = probability of B *given that* A happened. General product rule: **P(A and B) = P(B | A) · P(A)**. Two reds kept in a row: (8/10)(7/9) ≈ **0.622**. (With replacement it would be 0.8 × 0.8 = 0.64.)

**Big warning from the book:** P(B | A) is usually **not** P(A | B). P(positive test | disease) = 90 %, but P(disease | positive test) = 9 %. Mixing them up is one of the most expensive mistakes in data work.

## 9. Total probability (pp 31–32)

If the population splits into groups that don't overlap and cover everyone:

**P(A) = Σ P(A | groupᵢ) · P(groupᵢ)**

Book's example: three cities with 2,000, 1,000 and 3,000 people, and blue-eye rates of 12 %, 3 % and 21 %. P(blue) = 0.12 × 1/3 + 0.03 × 1/6 + 0.21 × 1/2 = **0.15.**

**Plant version:** three production lines make 50 %, 30 % and 20 % of output with defect rates 1 %, 2 % and 5 %. P(defect) = 0.005 + 0.006 + 0.010 = 2.1 %.

## Errata at a glance

| Page | Issue | Correct version |
| --- | --- | --- |
| 25, Eq. 2.5 | P(A and B) = P(A)P(B) stated without conditions | true only for independent events; general form P(B \| A)P(A) (Eq. 2.8) |
| 25 | mutually exclusive reasoning (“P(B) = 0”) is muddled | P(A and B) = 0 because they can't co-occur; P(B) itself is not 0 |
| 27 | (364/365)ⁿ presented as exact | an approximation; the exact product gives 0.507 at 23 people |
| 29 | `randint(0, 364)` | `randint(0, 365)` for 365 days |

## Knowledge check (post-learning, 5 questions)

1. What's the probability of *not* rolling a 4 with one die?
2. 20 coins: 12 Roman, 9 silver, 6 silver Roman. P(silver or Roman)?
3. A bag has 8 red and 2 blue marbles. You draw two and *keep* the first. P(both red)? What would it be with replacement?
4. Three lines make 50 %, 30 % and 20 % of output with defect rates 1 %, 2 % and 5 %. P(a random part is defective)?
5. Are “mutually exclusive” and “independent” the same thing? One-line reason.

<details>
<summary>Answers</summary>

1. 1 − 1/6 = **5/6 ≈ 0.833** (complement rule).
2. (9 + 12 − 6)/20 = **0.75**: subtract the overlap once.
3. (8/10)(7/9) ≈ **0.622** without replacement; (0.8)(0.8) = **0.64** with replacement.
4. 0.5(0.01) + 0.3(0.02) + 0.2(0.05) = **0.021** (total probability).
5. **No.** Mutually exclusive events can't happen together, so knowing one happened tells you the other didn't. That makes them dependent, not independent.

</details>
