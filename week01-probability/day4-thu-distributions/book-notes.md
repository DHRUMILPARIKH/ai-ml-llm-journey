# Book notes · Week 1 · Thursday · Distributions: Bernoulli, binomial, Poisson, normal

**Kneusel, *Math for Deep Learning*, Ch 3 “More Probability”, printed pp 41–58 (PDF viewer pp 69–86)**. Bayes' theorem (pp 59–65) is Friday.

You don't need to open the book. Each section is explained below in plain words.

## 1. A distribution is a “value generator” (p 41)

Think of a distribution as a machine that gives you random values on request. You can't predict the next one, but you know which values are common. A fair die gives each face equally often: that's the **uniform** distribution. A loaded die is a different distribution.

**Why deep learning cares (the book's main reason):** before training, every weight in a network is set to a random starting value drawn from a uniform or normal distribution. “He initialisation” (Week 12) uses a normal.

## 2. Histograms → probabilities (pp 42–45)

Count how often each value occurs (a histogram), then divide by the total count. The counts become probabilities. That's how you estimate a distribution from data.

- Two dice: 1 way to make 2, 6 ways to make 7, out of 36. So P(7) = 6/36 ≈ 0.167, and the bars form a triangle peaking at 7.
- 10,000 random digits 0–9: each count lands near 1,000, so each probability is about 0.1. More samples give a better estimate.

```python
counts = np.bincount(samples)
probs  = counts / counts.sum()
```

**Bins:** too few hide detail, too many leave empty gaps. **Code note:** the book's image example uses `scipy.misc.face`, which has been removed. Use `scipy.datasets.face` (it needs `pooch`).

## 3. Binomial (pp 46–47)

P(X = k) = C(n, k) pᵏ (1 − p)ⁿ⁻ᵏ: k successes in n independent tries, each with chance p.

- 3 heads in 3 fair flips: **0.125**, the same as ½ × ½ × ½.
- Game show (Monty Hall): non-switchers win with p = 1/3. P(7 of 13 players win) ≈ **0.069**. If they switch, p = 2/3 and P ≈ **0.138**.
- n = 5, p = 0.3: P(0…5) = 0.168, 0.360, 0.309, 0.132, 0.028, 0.002. The full list is the **PMF**, and it sums to 1.
- Simulate with `np.random.binomial(5, 0.3, size=1000)` and the histogram trick. You get about 0.36 for k = 1.

## 4. Bernoulli (p 48)

A binomial with **n = 1**: a single yes/no trial. `np.random.binomial(1, 0.3, size=1000)` gives roughly 300 ones. Use it for any yes/no event with a known chance.

## 5. Poisson (pp 48–49)

P(k) = λᵏ e^(−λ) / k!. Use it when you know the **average count per interval** (λ), not a per-trial chance. The book's examples are radioactive decays and X-ray photons, the same shape of problem as calls reaching a help desk.

With λ = 5, counts of 4 and 5 are most common (≈ 0.175 each), but 1,000 samples produced a 15. There's **no upper limit**, unlike the binomial.

## 6. Sampling from your own distribution (pp 49–51, optional)

The book uses a research library (the Fast Loaded Dice Roller). For learning, NumPy does it in one line:

```python
np.random.choice(4, size=1000, p=[0.6, 0.2, 0.1, 0.1])
```

## 7. Continuous distributions (pp 51–54)

The chance of an *exact* value (500.000… g) is **zero**, because there are infinitely many values. You only ask about **ranges**, and the probability is the **area under the curve** over that range. Uniform on [0, 1]: P(0 to 0.25) = 0.25.

| Shape | What it looks like | Real-life fit |
| --- | --- | --- |
| Uniform | flat | random starting weights, random numbers |
| Normal | symmetric bell; μ = centre, σ = width; ~68 % within μ ± σ | measurement noise, fill weights |
| Gamma | ≥ 0 with a long right tail; looks more normal as the shape k grows | waiting times, repair times |
| Beta | between 0 and 1; hump on the right if a > b; flat when a = b = 1 | fractions, probabilities, yields |

⚠️ **Typo in the book (Table 3-2, p 54):** the normal density is printed with exponent −(x−μ)²/σ². The correct exponent is **−(x−μ)²/(2σ²)**. Code the printed version and your curve won't match `scipy.stats.norm`.

⚠️ **Loose wording (p 54):** “if a = b the beta becomes uniform” is only true for a = b = 1. Other equal values give a symmetric hump.

## 8. Central limit theorem (pp 55–57)

Take many samples, average each one, and plot the averages. They form a **bell curve**, whatever the original shape.

- **Real life:** single customer bills are lopsided (mostly small, a few huge). The *average bill of 50 customers*, day after day, comes out bell-shaped.
- **Book's demos:** averages from the lopsided Beta(5, 2) form a bell at 5/7 ≈ 0.714. A lopsided die over 0–4 with probabilities (0.1, 0.6, 0.1, 0.1, 0.1) gives averages that form a bell at **1.5**.
- Rule of thumb: about 30 or more values per sample. You'll use the CLT for hypothesis tests in Week 2.

## 9. Law of large numbers (p 58)

The bigger **one** sample gets, the closer its average gets to the true average. Real life: a batsman's average after 2 innings tells you little, but after 100 innings it's his real level.

**Don't confuse the two:** the LLN is about *one sample growing*. The CLT is about *many samples*, whose averages form a bell.

## What the chapter doesn't cover (the brief adds it)

Means and variances of each distribution, fitting a distribution to real data, QQ plots, and overdispersion. See this folder's README and notebook.

## Errata at a glance

| Page | Issue | Correct version |
| --- | --- | --- |
| 44 | `scipy.misc.face` | `scipy.datasets.face` |
| 54 | normal pdf exponent −(x−μ)²/σ² | −(x−μ)²/(2σ²) |
| 54 | a = b makes beta uniform | only when a = b = 1 |
