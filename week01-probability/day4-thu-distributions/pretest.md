# Pre-test · Week 1 · Thursday

Take it before reading. Retake it after the hands-on.

Scoring: **3/3** fast-track (hands-on only) · **2/3** as planned · **0–1/3** as planned + 30 min extra reading on Sunday.

1. **Concept.** For a Poisson distribution, how are the mean and the variance related? You count events per hour over a month and find the variance is about 3× the mean. What does that tell you about the Poisson model?

2. **Calculation.** An alarm fires in any given hour with probability 0.1, independently of other hours. Over 10 hours, what is P(exactly 2 alarms)? What are the mean and variance of the number of alarms?

3. **Predict the output.**

   ```python
   from scipy import stats
   print(round(stats.norm.cdf(1.96), 3))
   print(stats.binom(n=4, p=0.5).pmf(2))
   print(stats.poisson(mu=2).mean(), stats.poisson(mu=2).var())
   ```

<details>
<summary>Answers</summary>

1. **Mean = variance = λ.** Variance ≈ 3× the mean is **overdispersion**: the counts are not Poisson with one fixed rate. Usually the rate itself varies (busy vs quiet hours), so you need a rate that depends on covariates (e.g. hour of day) or a negative binomial.
2. Binomial(10, 0.1): P(K = 2) = C(10, 2)·0.1²·0.9⁸ = 45 × 0.01 × 0.4305 ≈ **0.1937**. Mean = np = **1**; variance = np(1 − p) = **0.9**.
3. Φ(1.96) ≈ 0.975 (the two-sided 95 % point). C(4, 2)/2⁴ = 6/16 = 0.375. Poisson mean and variance are both μ.

   ```
   0.975
   0.375
   2.0 2.0
   ```

</details>
