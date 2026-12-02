# Week 1 · Wednesday · Joint and marginal probability, independence

**Phase 1 — Maths recap on real data** · Read: Kneusel, *Math for Deep Learning*, Ch 2 (pp 60–67) · 90 min

## Why this day matters

A dataset is a sample from a joint distribution over all its columns. Every model you train later is an attempt to describe that joint distribution, or a conditional slice of it. Today you build a joint table from real counts, recover the marginals by summing, and test whether two variables are independent. Naive Bayes, feature selection, drift checks and the chi-square test all rest on this.

## 1. Joint probability

For two discrete random variables X and Y, the **joint distribution** gives the probability of every pair of values:

```
P(X = x, Y = y)        for every x, y
Σ_x Σ_y P(X = x, Y = y) = 1
```

With data, it is a **contingency table** of counts divided by n. For the Titanic (891 passengers), sex × survived:

| | died (0) | survived (1) | row total |
| --- | --- | --- | --- |
| female | 81 | 233 | 314 |
| male | 468 | 109 | 577 |
| column total | 549 | 342 | 891 |

Divide every cell by 891 and you have the joint table. For example P(female, survived) = 233/891 ≈ 0.2615.

## 2. Marginal probability (marginalisation)

To get the distribution of one variable, sum the joint over the other:

```
P(X = x) = Σ_y P(X = x, Y = y)        (row sums)
P(Y = y) = Σ_x P(X = x, Y = y)        (column sums)
```

The name comes from writing these totals in the *margins* of the table. This is the ML-textbook "sum rule" (Bishop), and it is the same principle as yesterday's law of total probability: P(X = x) = Σ_y P(X = x | Y = y)·P(Y = y).

Titanic: P(female) = 314/891 ≈ 0.3524, P(survived) = 342/891 ≈ 0.3838.

In NumPy, with `J` of shape (rows = X values, columns = Y values):

```python
p_x = J.sum(axis=1)   # sum across columns → one number per row → P(X)
p_y = J.sum(axis=0)   # sum down rows → one number per column → P(Y)
```

`axis=k` means "collapse axis k". Getting the axis backwards is the single most common bug today.

## 3. Conditional probability from the joint

```
P(Y = y | X = x) = P(X = x, Y = y) / P(X = x)
```

Divide each row of the joint table by its row total: every row then sums to 1. In pandas, that is `pd.crosstab(..., normalize='index')`. Titanic: P(survived | female) = 0.2615 / 0.3524 = 233/314 ≈ 0.742, P(survived | male) = 109/577 ≈ 0.189.

## 4. Independence

Events A and B are **independent** when any one of these equivalent statements holds (assuming P(A), P(B) > 0):

```
P(A ∩ B) = P(A) · P(B)
P(A | B) = P(A)
P(B | A) = P(B)
```

Knowing B tells you nothing about A. Random variables X and Y are independent when the product holds **for every cell**:

```
P(X = x, Y = y) = P(X = x) · P(Y = y)      for all x, y
```

So the test is: is the joint table equal to the outer product of its marginals? In NumPy: `np.allclose(J, np.outer(p_x, p_y))`.

Titanic, sex × survived: P(female, survived) = 0.2615, but P(female)·P(survived) = 0.3524 × 0.3838 ≈ 0.1353. The joint is almost double the product, so sex and survival are strongly dependent. With real data the two will never match exactly even for truly independent variables; deciding whether a gap is "real" needs a test (chi-square, Week 2 Thursday). Today you just measure the gap.

If A and B are independent, so are A and Bᶜ, Aᶜ and B, and Aᶜ and Bᶜ. Proof for the first: P(A ∩ Bᶜ) = P(A) − P(A ∩ B) = P(A) − P(A)P(B) = P(A)(1 − P(B)) = P(A)P(Bᶜ).

## 5. Independent is not the same as mutually exclusive

Mutually exclusive: P(A ∩ B) = 0, they cannot both happen. Independent: P(A ∩ B) = P(A)P(B) > 0. If two events with non-zero probability are mutually exclusive, they are *dependent*: learning A happened tells you B did not.

## 6. Pairwise vs mutual independence

Three events are **mutually independent** only if every pair is independent **and** P(A ∩ B ∩ C) = P(A)P(B)P(C). Pairwise independence is not enough.

Classic example: toss two fair coins. A = first coin heads, B = second coin heads, C = the coins match. Each has probability 1/2. Each pair intersects with probability 1/4 = (1/2)(1/2), so they are pairwise independent. But A ∩ B ∩ C = {HH}, with probability 1/4, not 1/8. Once you know A and B, C is certain.

## 7. Conditional independence (preview)

X and Y are conditionally independent given Z when

```
P(X, Y | Z) = P(X | Z) · P(Y | Z)
```

Independence and conditional independence do not imply each other. Naive Bayes (Week 10) assumes every feature is conditionally independent of every other given the class, which is almost never true and often works anyway. Today's notebook has a bonus step: does survival still depend on class once you condition on sex?

## Common mistakes

- Summing along the wrong axis and getting the other variable's marginal.
- Normalising by row (`normalize='index'`) when you wanted the joint (`normalize='all'`). Only the joint table sums to 1 overall.
- Checking independence in one cell only. For variables, every cell must satisfy the product.
- Treating "uncorrelated" as "independent". Independence implies zero correlation, not the other way round (Week 2).
- Reading a small gap between J and the outer product as proof of independence, or a gap of any size as proof of dependence, without considering sample size.

## Free references

- Harvard Stat 110 (Blitzstein): https://projects.iq.harvard.edu/stat110 — lectures 2–4 and the free book cover independence and conditioning.
- Seeing Theory, "Compound probability" and "Probability distributions": https://seeing-theory.brown.edu/
- `pandas.crosstab`: https://pandas.pydata.org/docs/reference/api/pandas.crosstab.html
- `numpy.outer`: https://numpy.org/doc/stable/reference/generated/numpy.outer.html
