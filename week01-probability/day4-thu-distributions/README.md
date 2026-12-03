# Week 1 · Thursday · Distributions: Bernoulli, binomial, Poisson, normal

**Phase 1 — Maths recap on real data** · Read: Kneusel, *Math for Deep Learning*, Ch 3 (pp 69–87) · 90 min

## Why this day matters

A distribution is a model of how a quantity varies. Almost every loss function you will meet is the negative log-likelihood of one of today's four distributions: binary cross-entropy is Bernoulli, mean squared error is Gaussian, Poisson regression is the standard model for counts. Today you learn the four shapes, their means and variances, and — the part that matters in practice — how to check whether real data actually follows one.

## 1. Discrete vs continuous

- A **discrete** random variable has a **probability mass function (PMF)**: P(X = k), summing to 1 over all k.
- A **continuous** random variable has a **probability density function (PDF)** f(x), integrating to 1. f(x) is *not* a probability; it can exceed 1. Probabilities come from areas: P(a ≤ X ≤ b) = ∫ₐᵇ f(x) dx.
- Both have a **cumulative distribution function (CDF)**: F(x) = P(X ≤ x).

```
E[X]   = Σ k·P(X = k)          (discrete)     ∫ x f(x) dx    (continuous)
Var[X] = E[(X − E[X])²] = E[X²] − (E[X])²
```

## 2. Bernoulli — one yes/no trial

```
X ∈ {0, 1},  P(X = 1) = p,  P(X = 0) = 1 − p
P(X = x) = pˣ (1 − p)¹⁻ˣ
E[X] = p        Var[X] = p(1 − p)
```

Variance is largest at p = 0.5 (0.25) and zero at p = 0 or 1. Example: "this hour the alarm fires" or "this passenger survived". The log of the PMF, x·log p + (1 − x)·log(1 − p), is exactly binary cross-entropy with the sign flipped.

## 3. Binomial — count of successes in n independent Bernoulli trials

```
K ~ Binomial(n, p)
P(K = k) = C(n, k) pᵏ (1 − p)ⁿ⁻ᵏ,   C(n, k) = n! / (k! (n − k)!)
E[K] = np       Var[K] = np(1 − p)
```

The mean and variance follow from K being a sum of n independent Bernoullis: means add, and for independent variables variances add.

Worked example: an alarm fires in any given hour with probability 0.1, independently. Over 10 hours, P(exactly 2) = 45 × 0.1² × 0.9⁸ ≈ 0.1937.

Assumptions to check: fixed n, **same p** every trial, trials **independent**. Sensor alarms usually break the last two (alarms cluster).

## 4. Poisson — count of events in a fixed interval

```
K ~ Poisson(λ),  k = 0, 1, 2, …
P(K = k) = λᵏ e^(−λ) / k!
E[K] = λ        Var[K] = λ
```

**Mean equals variance.** That is the fingerprint you test on real data. Use it for counts with no fixed upper limit: calls per hour, defects per batch, taxi pickups per hour.

**Where it comes from.** Take Binomial(n, p) with n → ∞ and p → 0 while np = λ stays fixed; the binomial PMF tends to the Poisson PMF. So "many opportunities, each rare, independent" gives Poisson. Check: Binomial(10, 0.1) gives P(K = 2) ≈ 0.1937; Poisson(1) gives e⁻¹/2 ≈ 0.1839. Close, and closer as n grows.

**Fitting it.** The maximum-likelihood estimate is the sample mean: λ̂ = (1/n) Σ kᵢ. (Derivation: log L = Σ [kᵢ log λ − λ − log kᵢ!]; set d/dλ = Σ kᵢ/λ − n = 0.)

**Overdispersion.** If the sample variance is well above the mean, the Poisson model is wrong — usually because λ itself varies (busy hours vs quiet hours). A mixture of Poissons with different rates always has variance > mean. The dispersion index Var/Mean is the quick check: ≈ 1 fits, ≫ 1 overdispersed. The standard fix is to model λ as depending on covariates (Poisson regression, Phase 2) or to use a negative binomial.

## 5. Normal (Gaussian)

```
X ~ N(μ, σ²)
f(x) = 1 / (σ √(2π)) · exp( −(x − μ)² / (2σ²) )
E[X] = μ        Var[X] = σ²
Standardise:  Z = (X − μ) / σ  ~  N(0, 1)
```

- 68–95–99.7 rule: about 68.3 % of mass within ±1σ, 95.4 % within ±2σ, 99.7 % within ±3σ. 95 % exactly is ±1.96σ.
- **MLE fit:** μ̂ = sample mean, σ̂² = (1/n) Σ (xᵢ − μ̂)². Note the **1/n**, not 1/(n − 1): the MLE is biased; the 1/(n − 1) version (`ddof=1`) is unbiased. With n = 9,568 the difference is negligible, but know which one `np.std` (ddof=0) and `pandas.Series.std` (ddof=1) use.
- Why it is everywhere: the **central limit theorem** — sums/averages of many independent effects tend to normal. And if you assume Gaussian noise, maximising likelihood is the same as minimising squared error (you will prove this in Week 3).

## 6. Checking a fit: the QQ plot

A histogram with a fitted curve on top is a weak check; your eye forgives a lot. A **quantile–quantile plot** is sharper:

1. Sort the data: x₍₁₎ ≤ … ≤ x₍ₙ₎.
2. Plotting positions: pᵢ = (i − 0.5) / n.
3. Theoretical quantiles: zᵢ = Φ⁻¹(pᵢ) for the standard normal (`scipy.stats.norm.ppf`).
4. Plot x₍ᵢ₎ against zᵢ. If the data is normal, points lie on the line x = μ̂ + σ̂·z.

Reading it:
- S-shape with ends bending *away* from the line (low end below, high end above) → heavier tails than normal.
- Ends bending *toward* the centre → lighter (shorter) tails, e.g. a bounded variable.
- A curve bending one way → skew.
- A step or kink in the middle → two groups mixed (bimodal).

`scipy.stats.probplot` uses slightly different plotting positions (Filliben's), so expect small differences from your hand version at the very ends.

For discrete counts, the equivalent check is a bar chart of observed frequencies next to n·P(K = k) from the fitted PMF, plus the dispersion index.

## 7. Common mistakes

- Treating a PDF value as a probability.
- Using `ddof=1` in one place and `ddof=0` in another and then wondering why numbers differ in the 4th decimal.
- Fitting a Poisson to counts whose rate obviously changes over time (time of day, weekday) and calling the misfit "noise".
- Forgetting empty bins: if no events occurred in an hour, that hour is a **0 count**, not a missing row. `resample(...).size()` keeps them only if the index covers every hour — reindex to be sure.
- Assuming a variable is normal because the histogram "looks bell-shaped". Use the QQ plot.

## 8. Mapping to scipy.stats

| Distribution | Object | PMF/PDF | Mean / var |
| --- | --- | --- | --- |
| Bernoulli | `stats.bernoulli(p)` | `.pmf(k)` | `.mean()`, `.var()` |
| Binomial | `stats.binom(n, p)` | `.pmf(k)` | `.mean()`, `.var()` |
| Poisson | `stats.poisson(mu)` | `.pmf(k)` | `.mean()`, `.var()` |
| Normal | `stats.norm(loc, scale)` | `.pdf(x)` | `.cdf`, `.ppf` (inverse CDF) |

Note: `scale` in `stats.norm` is σ, not σ².

## Free references

- Seeing Theory, *Probability Distributions* (interactive): https://seeing-theory.brown.edu/probability-distributions/
- Penn State STAT 414, *Introduction to Probability Theory*: https://online.stat.psu.edu/stat414/
- Allen Downey, *Think Stats* (free online): https://greenteapress.com/wp/think-stats-2e/
- SciPy `stats` reference: https://docs.scipy.org/doc/scipy/reference/stats.html
