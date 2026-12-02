# Pre-test · Week 1 · Wednesday

Take it before reading. Retake it after the hands-on.

Scoring: **3/3** fast-track (hands-on only) · **2/3** as planned · **0–1/3** as planned + 30 min extra reading on Sunday.

1. **Concept.** A and B are independent events. Are A and "not B" also independent? Justify in one line.

2. **Calculation.** X and Y each take the values 0 or 1, with joint probabilities P(0,0) = 0.12, P(0,1) = 0.28, P(1,0) = 0.18, P(1,1) = 0.42 (first value is X). Find P(X = 1), P(Y = 1) and P(Y = 1 | X = 1). Are X and Y independent?

3. **Predict the output.**

   ```python
   import numpy as np
   J = np.array([[0.1, 0.3],
                 [0.2, 0.4]])
   print(J.sum(axis=0), J.sum(axis=1))
   print(np.allclose(J, np.outer(J.sum(axis=1), J.sum(axis=0))))
   ```

<details>
<summary>Answers</summary>

1. **Yes.** P(A ∩ Bᶜ) = P(A) − P(A ∩ B) = P(A) − P(A)P(B) = P(A)(1 − P(B)) = P(A)P(Bᶜ).
2. P(X = 1) = 0.18 + 0.42 = **0.60**; P(Y = 1) = 0.28 + 0.42 = **0.70**; P(Y = 1 | X = 1) = 0.42 / 0.60 = **0.70**. It equals P(Y = 1), and every cell equals the product of its marginals (0.4·0.3 = 0.12, 0.4·0.7 = 0.28, 0.6·0.3 = 0.18, 0.6·0.7 = 0.42), so **yes, independent**.
3. `axis=0` sums down the rows → column sums `[0.3 0.7]`; `axis=1` → row sums `[0.4 0.6]`. The outer product is `[[0.12, 0.28], [0.18, 0.42]]`, not J, so the second line prints `False`.

   ```
   [0.3 0.7] [0.4 0.6]
   False
   ```

</details>
