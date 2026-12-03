# Knowledge check · Week 1 · Thursday · Distributions

Take it **after** the concept, book notes and hands-on. Part A is the quick check (it used to be the pre-test). Part B is the post-learning analysis quiz.

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book notes + 30 min extra on Sunday.

## Part A — Quick check

1. For a Poisson distribution, how are the mean and variance related? Hourly event counts show variance ≈ 3× the mean. What does that say about the model?
2. An alarm fires in any hour with probability 0.1, independently. Over 10 hours, P(exactly 2 alarms)? What are the mean and variance of the count?
3. Predict the output:

   ```python
   from scipy import stats
   print(round(stats.norm.cdf(1.96), 3))
   print(stats.binom(n=4, p=0.5).pmf(2))
   print(stats.poisson(mu=2).mean(), stats.poisson(mu=2).var())
   ```

## Part B — Post-learning analysis quiz

4. **Pick the distribution:** (a) emails arriving per hour; (b) whether one loan defaults; (c) defective parts in a batch of 50; (d) the weight of a filled packet.
5. A compressor stops on average 3 times a week. What is the probability of a week with no stoppage? With at most one?
6. Fill weights are normal with μ = 50 g and σ = 5 g. What fraction of packets weigh more than 60 g?
7. You average 30 sensor readings every day for 100 days and plot the 100 daily averages. Which theorem predicts the shape, and what shape? Which theorem says the average of all 3,000 readings is close to the true mean?
8. Hourly taxi pickups: mean 8.65, variance 26.4, and 4.6 % of hours had zero pickups where a Poisson fit predicts 0.02 %. Would you size capacity with a single Poisson(8.65)? What would you do instead?

<details>
<summary>Answers</summary>

1. Mean = variance = λ. Variance ≈ 3× the mean is **overdispersion**: one fixed rate doesn't fit. The rate varies (e.g. by hour), so model λ with covariates or use a negative binomial.
2. C(10,2)·0.1²·0.9⁸ ≈ **0.1937**; mean np = **1**; variance np(1−p) = **0.9**.
3. `0.975` / `0.375` / `2.0 2.0`: Φ(1.96) ≈ 0.975; C(4,2)/2⁴ = 6/16; Poisson mean and variance both equal μ.
4. (a) **Poisson**: counts per interval, no fixed maximum. (b) **Bernoulli**: one yes/no. (c) **Binomial**: successes out of a fixed n = 50. (d) **Normal**: a continuous measurement around a target.
5. P(0) = e⁻³ ≈ **0.050**; P(≤ 1) = e⁻³(1 + 3) ≈ **0.199**.
6. z = (60 − 50)/5 = 2, and P(Z > 2) ≈ **0.0228**, about 2.3 %.
7. **Central limit theorem**: the daily averages form a bell curve around the true mean. **Law of large numbers**: one big sample's average approaches the true mean.
8. **No.** The data is overdispersed (variance ≈ 3× mean, and far too many empty hours) because the rate changes through the day. Fit a separate λ per hour of day (or use Poisson regression), then size capacity for the busiest hours.

</details>
