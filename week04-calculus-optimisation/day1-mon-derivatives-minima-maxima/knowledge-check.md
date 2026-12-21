# Knowledge check · Week 4 · Monday · Derivatives, minima and maxima

Take it **after** the concept, book notes and hands-on (15 min).

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book section and add 30 min on Sunday.

## Part A: quick check

**1. (Concept)** A loss curve has slope −36 at w = 2. (a) Should you raise or lower w to reduce the loss? (b) At another point the slope is exactly 0. Is that surely a minimum? Give one example that supports your answer.

**2. (Calculation)** f(x) = x³ − 6x² + 9x + 1. Find the stationary points, classify each one with f″, and give f at each.

**3. (Predict the output)**

```python
import numpy as np
f = lambda x: x**2
h = 0.5
print((f(3 + h) - f(3)) / h)
print((f(3 + h) - f(3 - h)) / (2 * h))
print(np.gradient(np.array([0., 1., 4., 9.])))
```

## Part B: post-learning analysis quiz

**4. (Pick the method)** Choose from *solve f′ = 0 and check f″*, *central difference*, *chain rule / backpropagation*, *np.gradient after smoothing*. (a) You have a profit formula and want the best price. (b) A boiler simulator with no formula: how does fuel use react to a small change in one setpoint? (c) Slopes of the loss for 1,000,000 network weights, at every training step. (d) A log of hourly temperatures: how fast is it warming at each hour?

**5. (Real-life calculation)** A delivery van's cost per km at speed v (km/h) is c(v) = 360 / v + v / 10 rupees: driver time plus fuel. Find the cheapest speed, prove it is a minimum, and give the cost there. Compare with 40 and 80 km/h.

**6. (From the book)** On p 170 the book differentiates (x² + 2x − 3) / (x³ − 9) and ends with (x⁴ + 4x³ − 9x² + 18x + 18) / (x³ − 9)². Evaluate that at x = 1. Then use f(1) and f(1.1) to show that it can't be right, and say what went wrong.

**7. (Interpret your hands-on)** On CCPP with one weight you found the MSE slope −203.1 at w = −4 and +241.2 at w = 0. Near the bottom it was −3.185 at w = −2.2 and +7.921 at w = −2.1. (a) Which way should w move from −4, and from 0? (b) Estimate the best w from the last two numbers. (c) What does that w mean in plain words?

**8. (What would go wrong if…)** …you measured the slope of the CCPP loss at w = 0 (loss 291.25, true slope 241.16) with float32 numbers and h = 10⁻⁷, believing "smaller h is always better"?

<details>
<summary><b>Answers (open after you've tried all 8)</b></summary>

**1.** (a) **Raise w.** A negative slope means the loss falls as w increases. (b) **No.** x³ has slope 0 at x = 0 but is neither a minimum nor a maximum. A hilltop such as −x² at 0 also has slope 0. You need the sign change (− to +) or f″ > 0.

**2.** f′ = 3x² − 12x + 9 = 3(x − 1)(x − 3) = 0 → **x = 1 and x = 3**. f″ = 6x − 12. At x = 1: f″ = −6 < 0 → **maximum**, f(1) = 1 − 6 + 9 + 1 = **5**. At x = 3: f″ = +6 > 0 → **minimum**, f(3) = 27 − 54 + 27 + 1 = **1**. Both are only local: x³ runs to ±∞.

**3.**

```
6.5
6.0
[1. 2. 4. 5.]
```

Forward: (12.25 − 9) / 0.5 = 6.5, off by h = 0.5. Central: (12.25 − 6.25) / 1 = 6.0, exact for a parabola. `np.gradient` uses central differences inside the array, (4 − 0) / 2 = 2 and (9 − 1) / 2 = 4, and one-sided ones at the two ends, 1 and 5.

**4.** (a) **Solve f′ = 0 and check f″**: you have a formula. (b) **Central difference**: run the simulator at setpoint ± a small step. (c) **Chain rule / backpropagation**: central differences would need 2,000,000 loss evaluations per step. (d) **np.gradient after smoothing**: you have data points, not a formula, and differences amplify sensor noise.

**5.** c′(v) = −360 / v² + 1 / 10 = 0 → v² = 3600 → **v = 60 km/h**. c″(v) = 720 / v³ = 720 / 216,000 = 0.0033 > 0 → a minimum ✓. c(60) = 6 + 6 = **₹12 per km**. At 40: 9 + 4 = ₹13. At 80: 4.5 + 8 = ₹12.50. Both are dearer ✓.

**6.** At x = 1 the book's answer is (1 + 4 − 9 + 18 + 18) / (−8)² = 32 / 64 = **+0.5**, so the function should be rising. But f(1) = 0 / (−8) = 0 and f(1.1) = 0.41 / (−7.669) = −0.0535: it is **falling**. The measured slope is about −0.53 with h = 0.1, and −0.5 as h → 0. The simplified top lost its **minus sign**.

**7.** (a) From −4 the slope is negative, so **increase** w. From 0 the slope is positive, so **decrease** w. Both arrows point to the valley between them. (b) The slope crosses zero between −2.2 and −2.1. By straight-line interpolation: −2.2 + 0.1 × 3.185 / (3.185 + 7.921) = −2.2 + 0.0287 = **−2.171**. This is exact, not approximate, because the slope of a parabola is a straight line. (c) Each extra °C of ambient temperature goes with about **2.17 MW less** output, when temperature is the only input. (Last week's four-feature fit gave −1.98: the other sensors took over part of the effect.)

**8.** You get rubbish: **0.0** in our run. Near 291, float32 numbers are about 0.00003 apart. The true change in the loss is 241 × 10⁻⁷ ≈ 0.000024, smaller than that gap, so f(h) and f(0) round to the same number and their difference is 0. A model would think it has finished training. Use float64 and a central difference with h around 10⁻⁴: error about 10⁻¹⁰ in our run.

</details>
