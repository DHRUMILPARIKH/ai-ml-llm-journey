# Week 1 · Tuesday · Sample spaces, sum and product rules

**Phase 1 — Maths recap on real data** · Read: Kneusel, *Math for Deep Learning*, Ch 2 (pp 46–60) · 90 min

## Why this day matters

Every classifier you build later outputs a probability, every loss you minimise is a log-probability, and every Bayesian update is the product rule rearranged. Today you get the rules exact, and you check each one against counts from real data rather than taking it on trust.

## 1. Sample space, outcomes, events

- **Experiment:** a process with an uncertain result (roll a die, pick a Titanic passenger at random).
- **Sample space Ω:** the set of all possible outcomes. For "pick a passenger", Ω is the 891 passengers.
- **Event:** a subset of Ω. "Survived" (S) is the subset of passengers with `survived == 1`.
- **Probability of an event (equally likely outcomes):** P(A) = |A| / |Ω|. With data, this is the relative frequency: count of rows where A holds ÷ total rows. In NumPy, that is `mask.mean()` for a boolean mask.

Kolmogorov's axioms, which everything else follows from:

```
1. P(A) ≥ 0 for every event A
2. P(Ω) = 1
3. If A and B are mutually exclusive (A ∩ B = ∅):  P(A ∪ B) = P(A) + P(B)
```

Direct consequences: P(not A) = 1 − P(A), and 0 ≤ P(A) ≤ 1.

## 2. The sum rule (addition rule)

For any two events:

```
P(A ∪ B) = P(A) + P(B) − P(A ∩ B)
```

Subtract the overlap, or it gets counted twice. When A and B are mutually exclusive, the overlap is zero and you get axiom 3.

**Two names, one idea.** Kneusel calls the addition rule the *sum rule*. Many ML texts (Bishop, *Pattern Recognition and Machine Learning*) use "sum rule" for **marginalisation**:

```
P(A) = Σ_b P(A, B = b)
```

Both are the same principle: add up the probability of disjoint pieces. Marginalisation is tomorrow's topic, so know both meanings.

## 3. Conditional probability

```
P(A | B) = P(A ∩ B) / P(B),   defined only when P(B) > 0
```

Intuition: shrink the sample space to B and ask what fraction of it is also A. With data: filter to the rows where B holds, then take the mean of A's mask. `df[df.pclass == 1].survived.mean()` *is* P(S | first class).

## 4. The product rule

Rearrange the definition:

```
P(A ∩ B) = P(A | B) · P(B) = P(B | A) · P(A)
```

For independent events, P(A | B) = P(A), and the rule collapses to P(A ∩ B) = P(A) · P(B). Independence is tested on Wednesday; do not assume it.

Chain rule (the product rule applied repeatedly):

```
P(A, B, C) = P(A | B, C) · P(B | C) · P(C)
```

This is exactly how a language model scores a sentence: P(w₁, …, wₙ) = Π P(wᵢ | w₁, …, wᵢ₋₁). You will meet it again in Week 17.

## 5. Law of total probability

If B₁, …, B_k partition Ω (disjoint, together cover everything):

```
P(A) = Σ_k P(A | B_k) · P(B_k)
```

The overall survival rate is a weighted average of the per-class survival rates, weighted by class size. Setting both sides of the product rule equal and dividing gives Bayes' theorem (Friday):

```
P(B | A) = P(A | B) · P(B) / P(A)
```

## 6. What the Titanic counts say (seaborn copy, 891 passengers)

| Class | Passengers | Survived | P(S \| class) |
| --- | --- | --- | --- |
| 1st | 216 | 136 | 0.630 |
| 2nd | 184 | 87 | 0.473 |
| 3rd | 491 | 119 | 0.242 |
| All | 891 | 342 | 0.384 |

Check by hand: (136 + 87 + 119) / 891 = 342 / 891 = 0.384. That is the law of total probability.

## Common mistakes

1. **Confusing P(A | B) with P(B | A).** P(S | 1st) = 136/216 = 0.630, but P(1st | S) = 136/342 = 0.398. Different denominators, different questions.
2. **Treating "mutually exclusive" as "independent".** If two events with non-zero probability can't happen together, they are strongly *dependent*: knowing one happened tells you the other didn't.
3. **Using the product rule P(A)·P(B) without independence.** Always write P(A | B)·P(B) first, then simplify only if you have evidence.
4. **Forgetting the overlap in the sum rule.** P(S ∪ female) is not P(S) + P(female).
5. **Trusting a conditional estimate from a tiny group.** The standard error of a proportion is √(p(1 − p)/n). For 1st class, √(0.630 · 0.370 / 216) ≈ 0.033. Filter down to 10 passengers and the estimate is nearly meaningless.

## Free references

- Blitzstein & Hwang, *Introduction to Probability*, Ch 1–2 (free PDF and Stat 110 lectures): https://stat110.net
- Seeing Theory, "Basic Probability" and "Compound Probability" (interactive): https://seeing-theory.brown.edu
- MIT OCW 6.041 *Probabilistic Systems Analysis*, Lectures 1–2: https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/
