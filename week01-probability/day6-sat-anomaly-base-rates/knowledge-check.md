# Knowledge check · Week 1 · Saturday · Lab: anomaly base rates

Take it **after** the lab. Five questions on the whole week (Mon–Sat).

**Scoring (5 questions):** 5 → move on · 3–4 → re-read the weak day on Sunday · 0–2 → redo the weak day's book notes + 30 min extra on Sunday.

1. **Predict the output (Mon).**

   ```python
   import numpy as np
   a = np.array([[1, 2], [3, 4]])
   print(a.mean(axis=0))
   print(a.std(axis=1))
   ```

2. **Rules and independence (Tue–Wed).** On a production line, P(A = paint defect) = 0.4, P(B = label defect) = 0.5 and P(A and B) = 0.2. Are A and B independent? What is P(A or B)?

3. **Poisson (Thu).** A conveyor averages 2 breakdowns a week, and breakdowns arrive independently at a steady rate. What is the probability of a week with no breakdowns? With at most one?

4. **Bayes (Fri).** A vibration alarm catches 90 % of real bearing faults and fires falsely in 5 % of healthy hours. Faults are present in 1 % of hours. The alarm fires. What is P(fault | alarm)?

5. **What would go wrong if… (Sat).** In today's lab you multiplied the "hot hour" and "high vacuum" likelihoods as if they were independent signals, and got P(low output | both) ≈ 0.53. The direct count was 0.16. Explain what went wrong, and give one way to detect it before trusting a two-signal update.

<details>
<summary>Answers</summary>

1. `[2. 3.]` then `[0.5 0.5]`. `axis=0` collapses the rows, giving one mean per column: (1+3)/2 = 2 and (2+4)/2 = 3. `axis=1` works across each row: the row [1, 2] has mean 1.5 and population std (ddof = 0) √((0.25 + 0.25)/2) = 0.5; the same for [3, 4].
2. **Independent**: P(A) · P(B) = 0.4 × 0.5 = 0.2 = P(A and B). Sum rule: P(A or B) = 0.4 + 0.5 − 0.2 = **0.7**.
3. With λ = 2: P(0) = e⁻² = **0.135**. P(at most 1) = e⁻² (1 + 2) = 3e⁻² = **0.406**.
4. Evidence: 0.9 × 0.01 + 0.05 × 0.99 = 0.009 + 0.0495 = 0.0585. Posterior: 0.009 / 0.0585 = **0.154 (about 15 %)**. Faults are rare, so most alarms are false even with a decent sensor.
5. The two signals are **not conditionally independent**: ambient temperature and exhaust vacuum are strongly correlated (r ≈ 0.84), so they largely report the same thing. Multiplying their likelihoods counts that evidence twice and makes the posterior overconfident; here it even pointed the wrong way. Check before trusting it: compare P(H, V | class) with P(H | class) · P(V | class) for each class (0.1875 vs 0.2455 for low-output hours; 0.0351 vs 0.0080 for normal ones), or look at the correlation of the two signals. If they don't match, estimate the joint likelihood directly from counts or use a model that handles correlated features.

</details>
