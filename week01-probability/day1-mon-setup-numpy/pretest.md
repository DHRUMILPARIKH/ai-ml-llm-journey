# Pre-test · Week 1 · Monday

Take it before reading. Retake it after the hands-on.

Scoring: **3/3** fast-track (hands-on only) · **2/3** as planned · **0–1/3** as planned + 30 min extra reading on Sunday.

1. **Concept.** Why is `x.sum()` on a NumPy array of 1 million floats much faster than `sum(x)` with a Python loop?

2. **Calculation.** For `[2, 4, 4, 4, 5, 5, 7, 9]`, compute the mean, the population standard deviation (ddof=0) and the sample standard deviation (ddof=1).

3. **Predict the output.**

   ```python
   import numpy as np
   a = np.arange(6).reshape(2, 3)
   print(a.mean(axis=0), a.sum(axis=1))
   ```

<details>
<summary>Answers</summary>

1. NumPy runs one compiled C loop over contiguous memory. The Python loop pays interpreter and object overhead for every single element.
2. Mean = 5. Squared deviations sum to 32. Population std = √(32/8) = **2.000**. Sample std = √(32/7) ≈ **2.138**.
3. `a = [[0, 1, 2], [3, 4, 5]]`. Column means `[1.5 2.5 3.5]`, row sums `[ 3 12]`. Printed: `[1.5 2.5 3.5] [ 3 12]`

</details>
