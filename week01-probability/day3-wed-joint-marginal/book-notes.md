# Book notes · Week 1 · Wednesday · Joint and marginal probability, independence

**Kneusel, *Math for Deep Learning*, Ch 2 “Probability”, printed pp 32–39 (PDF viewer pp 60–67)**

You don't need to open the book. Each section is explained below in plain words.

## 1. Joint and marginal: the two words (pp 32–33)

- **Joint probability:** the chance that several things are true *at the same time*. Whenever you say “and”, you're computing a joint probability. Example: P(male **and** colour-blind).
- **Marginal probability:** the chance of one thing *regardless of the others*. Example: P(colour-blind), whatever the sex.

**Real life:** a shift report table of machine (A, B) × outcome (pass, fail). “Machine B and fail” is joint. “Fail, any machine” is marginal.

## 2. Joint probability tables (pp 33–34)

The book imagines a survey of 1,000 people (colour blindness affects about 1 in 12 men and 1 in 200 women):

|  | Colour-blind | Not | Total |
| --- | --- | --- | --- |
| Male | 42 | 456 | 498 |
| Female | 3 | 499 | 502 |
| Total | 45 | 955 | 1,000 |

A table of counts like this is a **contingency table**. Divide every cell by 1,000 and it becomes a **joint probability table**: P(male, colour-blind) = 0.042.

What you can do with it:
- **Predict counts in a bigger group:** in 20,000 people, expect 20,000 × 0.042 = **840** colour-blind men and 20,000 × 0.003 = **60** colour-blind women.
- **Marginals = sum across what you don't care about:** P(colour-blind) = 0.042 + 0.003 = **0.045** (column sum). P(female) = 0.003 + 0.499 = **0.502** (row sum). The name comes from writing those totals in the *margins*.

```
P(X = x) = Σ over y of P(X = x, Y = y)
```

The book's caveat: the table comes from only 1,000 people, so the 50.2 % female figure is an estimate. With 100,000 people it would sit closer to the true split. (That's the law of large numbers, Thursday.)

## 3. Three variables: the Titanic table (pp 34–37)

Survived (dead/alive) × sex (M/F) × cabin class (1/2/3), as joint probabilities from 887 passengers. Read it the same way, just with one more dimension.

| Question | How | Result |
| --- | --- | --- |
| P(dead, male, 3rd class) | read one cell | 0.334 |
| P(dead) | add all 6 “dead” cells | 0.615 |
| P(dead, male) | add the 3 classes for dead men | 0.524 |
| P(male) | add all 6 male cells | 0.647 |
| **P(dead \| male)** | joint ÷ marginal = 0.524 / 0.647 | **0.81** |
| P(alive \| female) | 0.263 / 0.354 | **0.743** |
| P(dead **or** male) | 0.615 + 0.647 − 0.524 | 0.738 |

The definition of conditional probability falls out of the product rule:

```
P(B | A) = P(A, B) / P(A)
```

**The trap the book points out:** P(dead, male) = 0.524 means “a randomly picked passenger is a man who died”. P(dead | male) = 0.81 means “*among men*, 81 % died”. Same data, very different questions. In reports, always say which one you mean.

**Real life:** P(fail, night shift) is the share of all batches that failed on nights. P(fail | night shift) is the failure rate *of* night shifts. Only the second tells you whether nights are worse.

## 4. Chain rule for probability (pp 37–39)

The product rule P(A, B) = P(A | B) P(B), applied again and again, splits any joint probability into one-at-a-time steps:

```
P(X, Y, Z)    = P(X | Y, Z) · P(Y | Z) · P(Z)
P(A, B, C, D) = P(A | B, C, D) · P(B | C, D) · P(C | D) · P(D)
```

**Book's example:** 50 people at a party, 4 have been to Boston in autumn. Pick 3 people (different people, so without replacement). P(none of them has been)?
- 1st person: 46/50
- 2nd, given the 1st hadn't: 45/49
- 3rd, given neither had: 44/48
- Multiply: (46/50)(45/49)(44/48) = **0.7745**

⚠️ **Bug in the book's check:** the simulation uses `np.random.randint(0, 50, 3)`, which can pick *the same person twice* (that's sampling **with** replacement). It reports 0.778, which matches (46/50)³ = 0.7787, not 0.7745. The fix is `np.random.choice(50, 3, replace=False)`. The difference is small here, but it's a real modelling error to watch for.

**Why the chain rule matters later:** a language model generates text exactly this way. P(sentence) = P(word₁) × P(word₂ | word₁) × P(word₃ | word₁, word₂) × … You'll see it again in Week 17.

## Errata at a glance

| Page | Issue | Correct version |
| --- | --- | --- |
| 39 | simulation samples with replacement | use `np.random.choice(50, 3, replace=False)`; its result should approach 0.7745 |

## Knowledge check (post-learning, 5 questions)

1. From the colour-blind table, what are P(colour-blind) and P(colour-blind | male)?
2. In the Titanic table, P(dead, male) = 0.524 and P(male) = 0.647. Find P(dead | male) and say in words how it differs from P(dead, male).
3. With 4 of 50 party guests having been to Boston, what's the chance that 3 people picked at random (all different) include none of them?
4. In a group of 20,000 people, how many colour-blind women would the table predict?
5. Write P(A, B, C) using the chain rule.

<details>
<summary>Answers</summary>

1. 0.042 + 0.003 = **0.045**; 0.042 / 0.498 ≈ **0.084**.
2. **0.81**. P(dead, male) is the share of *all passengers* who were men who died; P(dead | male) is the share of *men* who died.
3. (46/50)(45/49)(44/48) ≈ **0.7745**.
4. 20,000 × 0.003 = **60**.
5. P(A, B, C) = **P(A | B, C) · P(B | C) · P(C)** (any order of variables works).

</details>
