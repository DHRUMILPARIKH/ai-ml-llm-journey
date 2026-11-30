# Pre-test · Week 1 · Tuesday

Take it before reading. Retake it after the hands-on.

Scoring: **3/3** fast-track (hands-on only) · **2/3** as planned · **0–1/3** as planned + 30 min extra reading on Sunday.

1. **Concept.** Events A and B are mutually exclusive and both have non-zero probability. Can they be independent? Why or why not?

2. **Calculation.** Roll two fair six-sided dice. What is P(the sum is 7 **or** at least one die shows a 6)? Give the exact fraction.

3. **Predict the output.**

   ```python
   import pandas as pd
   df = pd.DataFrame({'cls': [1, 1, 2, 3, 3, 3], 'surv': [1, 0, 1, 0, 0, 1]})
   print(df.surv.mean(), df.groupby('cls').surv.mean().tolist())
   ```

<details>
<summary>Answers</summary>

1. **No.** Mutually exclusive means P(A ∩ B) = 0. Independence needs P(A ∩ B) = P(A)·P(B), which is > 0. Knowing A happened tells you B did not, so they are dependent.
2. Sum = 7: 6 outcomes. At least one 6: 11 outcomes. Both (1,6) and (6,1): 2. Sum rule: (6 + 11 − 2)/36 = **15/36 = 5/12 ≈ 0.417**.
3. Overall mean 3/6 = 0.5. Per class: cls 1 → 0.5, cls 2 → 1.0, cls 3 → 1/3. Printed: `0.5 [0.5, 1.0, 0.3333333333333333]`. Check with total probability: 0.5·(2/6) + 1.0·(1/6) + (1/3)·(3/6) = 0.5.

</details>
