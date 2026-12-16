# Knowledge check · Week 3 · Wednesday · Determinant, inverse, rank, solving Ax = b

Take it **after** the concept, book notes and hands-on. Part A is the quick check. Part B is the post-learning analysis quiz.

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book notes + 30 min extra on Sunday.

## Part A — Quick check

**1. (Concept)** A 3 × 3 matrix A has rank 2. What is det(A)? Does A have an inverse? How many solutions can Ax = b have?

**2. (Calculation)** A = [[4, 7], [2, 6]]. Compute det(A) and A⁻¹ by hand, then solve Ax = b for b = (1, 2).

**3. (Predict the output)**

```python
import numpy as np
A = np.array([[2., 1.], [4., 2.]])
print(np.linalg.matrix_rank(A))
print(round(np.linalg.det(A), 6))
B = np.diag([2., 5.])
print(np.linalg.inv(B))
print(np.linalg.det(3 * np.eye(3)))
```

## Part B — Post-learning analysis quiz

**4. (Pick the method)** Choose `np.linalg.solve`, `np.linalg.lstsq`, `np.linalg.cond`/`matrix_rank`, or SGD for each: (a) a dairy blends 3 milks to hit exact fat, protein and water targets (3 equations, 3 unknowns); (b) fit power output from 4 sensors on 9,568 hours; (c) 50 million rows × 2,000 features arriving every day; (d) before fitting, check whether two of your sensor features are nearly redundant.

**5. (Real-life calculation)** At a stationery shop, 3 pens + 2 notebooks cost ₹110 and 1 pen + 4 notebooks cost ₹120. Write Ax = b, compute det(A), and find the prices using the 2 × 2 inverse formula.

**6. (From the book)** The book states that the product of two symmetric matrices is commutative, AB = BA. Is this true? Give a 2 × 2 counterexample or a proof, and state the correct fact.

**7. (From your hands-on)** On raw CCPP data you found κ(XᵀX) ≈ 4.5 × 10¹⁰; after standardising the features it was ≈ 24. (a) Roughly how many significant digits are at risk in each case? (b) Why does standardising change κ but not the predictions? (c) The AT coefficient changed from −1.98 to −14.7. Explain both numbers in plain words.

**8. (What would go wrong if…)** You add a sixth column to the CCPP design matrix: AT converted to °F (1.8·AT + 32), and then solve the normal equations with `np.linalg.solve`.

<details>
<summary>Answers (open after you have tried all 8)</summary>

**1.** det(A) = **0** (rank below n always means det = 0). **No inverse** (singular). Ax = b has either **no solution** (b is outside the plane the columns span) or **infinitely many** (b is inside it): never exactly one.

**2.** det = 4·6 − 7·2 = 24 − 14 = **10**. A⁻¹ = (1/10)[[6, −7], [−2, 4]] = **[[0.6, −0.7], [−0.2, 0.4]]**. x = A⁻¹b = (0.6·1 − 0.7·2, −0.2·1 + 0.4·2) = **(−0.8, 0.6)**. Check: 4(−0.8) + 7(0.6) = −3.2 + 4.2 = 1 ✓; 2(−0.8) + 6(0.6) = −1.6 + 3.6 = 2 ✓.

**3.** Output (checked in NumPy 2.5):
```
1
0.0
[[0.5 0. ]
 [0.  0.2]]
27.0
```
Row 2 is twice row 1, so rank 1 and det 0. A diagonal matrix inverts entry by entry (1/2, 1/5). det(3I₃) = 3³ = 27, not 3.

**4.** (a) `solve`: square, exact, one answer expected. (b) `lstsq` (or the normal equations on well-scaled data): more equations than unknowns. (c) **SGD**: too big for memory and keeps arriving; a closed form would need the whole XᵀX rebuilt each day. (d) `cond` (and `matrix_rank` for exact redundancy): a large κ flags near-dependence.

**5.** A = [[3, 2], [1, 4]], x = (pen, notebook), b = (110, 120). det = 3·4 − 2·1 = **10**. A⁻¹ = (1/10)[[4, −2], [−1, 3]]. pen = (4·110 − 2·120)/10 = 200/10 = **₹20**; notebook = (−110 + 3·120)/10 = 250/10 = **₹25**. Check: 60 + 50 = 110 ✓; 20 + 100 = 120 ✓.

**6.** **False.** A = [[1, 2], [2, 3]], B = [[0, 1], [1, 0]] are both symmetric. AB = [[2, 1], [3, 2]], BA = [[2, 3], [1, 2]], not equal. Correct fact: (AB)ᵀ = BᵀAᵀ = BA, so AB is symmetric **if and only if** A and B commute.

**7.** (a) Digits lost ≈ log₁₀ κ: about **10.7** of float64's ~16 digits in raw units (only ~5 left), about **1.4** after standardising. (b) Standardising is just a change of units for each column (shift and rescale). The set of possible fitted lines is the same, so the best predictions are identical; only the coordinates of w change, and the new coordinates make the columns comparable in size, which is what κ measures. (c) Raw: each extra **1 °C** lowers output by about **1.98 MW**, holding V, AP and RH fixed. Standardised: each extra **standard deviation** of temperature (about 7.45 °C) lowers it by 1.9775 × 7.452 ≈ **14.7 MW**. Same effect, different ruler; the standardised one lets you compare features (AP is only 0.37 MW per SD).

**8.** The new column is an exact combination of existing ones: AT_F = 1.8·AT + 32·(intercept column). So X has 6 columns but **rank 5**, and XᵀX is **singular** in exact arithmetic: infinitely many w fit equally well. In floating point it is not exactly singular, so `solve` may raise `LinAlgError: Singular matrix` or, as on our run, **silently return numbers**: AT coefficient −6.53 and AT_F coefficient +2.53, meaningless on their own (−6.53 + 1.8·2.53 ≈ −1.98, the true combined effect). The determinant does not warn you (it was −1.3 × 10¹⁹), but `matrix_rank` (5 < 6) and `cond` (≈ 8 × 10¹⁸, close to 1/machine-epsilon) do. Fix: drop the duplicate, or use `lstsq`/`pinv` (minimum-norm answer) or ridge.

</details>
