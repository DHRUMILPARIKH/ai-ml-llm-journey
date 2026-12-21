# Week 4 · Monday · Derivatives, minima and maxima

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week04-calculus-optimisation/day1-mon-derivatives-minima-maxima/exercise.ipynb)

**Reading:** Kneusel, *Math for Deep Learning*, Ch 7, printed pp 164–181 (PDF viewer pp 192–209), explained in [book-notes.md](book-notes.md). BITS C1 maths.
**Hands-on:** plot MSE against one weight on CCPP and measure the slope at each point: [exercise.ipynb](exercise.ipynb)
**Check:** [knowledge-check.md](knowledge-check.md)

---

## Start here: words you need today

| Term | Plain meaning |
| --- | --- |
| **Function** f(x) | A machine: put a number in, get one number out. Example: hours worked in, pay out. |
| **Slope** | Rise ÷ run: how much the output changes when the input goes up by 1. |
| **Δx** ("delta x") | The change in x between two points. **h** is the same thing when it is a small step. |
| **Limit** (h → 0) | The value something settles on as h gets closer and closer to 0. |
| **Secant / tangent** | A secant line cuts a curve at two points (average slope). A tangent just touches it at one point (slope right there). |
| **Derivative** f′(x), also dy/dx | The slope of the tangent at x: how fast the output is changing at this exact input. |
| **Second derivative** f″(x) | The derivative of the derivative: how fast the slope itself is changing (the bend). |
| **Stationary point** | A point where the curve is momentarily flat: f′(x) = 0. |
| **Extremum** (plural extrema) | A minimum (valley bottom) or a maximum (hilltop). |
| **Local / global** | Local = lowest or highest in its neighbourhood. Global = lowest or highest anywhere. |
| **Weight** w and **loss** | A weight is a dial inside a model. The loss is one number saying how wrong the model is. MSE (mean squared error, last week) is a loss. **Training = turning w until the loss is as low as possible.** |

## A picture first

![Left: secant lines closing in on the tangent of x² at 1. Right: the maximum and minimum of x³ − 2x + 4](slopes-and-extrema.png)

## Idea 1 · The derivative: your speedometer

**Real life.** You drive 60 km in 1.5 hours. Your *average* speed is 60 ÷ 1.5 = 40 km/h: that is a secant slope. The speedometer shows your speed *right now*: that is the derivative of position with respect to time.

**Equation.** f′(x) = the limit, as h → 0, of [ f(x + h) − f(x) ] / h

**Worked calculation.** f(x) = x², slope at x = 3 (f(3) = 9):

| Step h | f(3 + h) | (f(3 + h) − 9) / h |
| --- | --- | --- |
| 1 | 16 | 7 |
| 0.1 | 9.61 | 6.1 |
| 0.01 | 9.0601 | 6.01 |
| → 0 | | **→ 6** |

By algebra: ((3 + h)² − 9) / h = (6h + h²) / h = 6 + h, and as h → 0 this is exactly 6. For any x the same steps give f′(x) = 2x.

**How to read it.** f′(3) = 6 means: near x = 3, a small increase of 0.01 in x raises f by about 6 × 0.01 = 0.06. The **sign** gives the direction (+ rising, − falling); the **size** gives the steepness.

**Why use it.** "If I nudge this dial a little, what happens to the result?" is the question behind pricing, control tuning, and every training step of a neural network (dial = weight, result = loss).

**Not for.** Big changes. The derivative is a local promise: f′(3) = 6 predicts f(5) ≈ 9 + 12 = 21, but f(5) = 25. It also doesn't exist at sharp corners, such as |x| at 0.

## Idea 2 · The rules: shortcuts, so you never do limits by hand

**Real life.** Buying in dollars, then paying in rupees with GST: ₹ per $ × GST factor. When one change feeds into the next, the rates **multiply**. That is the chain rule.

| Rule | Formula | Tiny example |
| --- | --- | --- |
| Constant | (c)′ = 0 | (42)′ = 0 |
| Power | (a xⁿ)′ = n a xⁿ⁻¹ | (4x²)′ = 8x |
| Sum | (f + g)′ = f′ + g′ | (x² + 3x)′ = 2x + 3 |
| Product | (f g)′ = f′ g + f g′ | (x · eˣ)′ = eˣ + x eˣ |
| Quotient | (f / g)′ = (f′ g − f g′) / g² | (1 / x)′ = −1 / x² |
| **Chain** | f(g(x))′ = f′(g(x)) · g′(x) | ((3x − 12)²)′ = 2(3x − 12) · 3 |
| Exponential | (eˣ)′ = eˣ | |
| Natural log | (ln x)′ = 1 / x, for x > 0 | |

**Worked calculation (the most useful one in ML).** One data row has input x = 3 and true value 12. The model predicts w · x, and the squared error is L(w) = (3w − 12)².
1. Outer function: (something)² → 2 × something = 2(3w − 12).
2. Inner function: 3w − 12 → its derivative with respect to w is 3.
3. Multiply: L′(w) = 6(3w − 12).
4. At w = 2: L′ = 6 × (6 − 12) = **−36**. Negative: raising w lowers the error, so raise w.
5. Zero when 3w = 12, so w = **4**: a perfect prediction. ✓

**Why use it.** Backpropagation (Week 5) is this chain rule applied layer after layer.

**Not for.** Functions you have no formula for (a simulator, a lab test). Use Idea 5.

## Idea 3 · The second derivative: is the road bending up or down?

**Real life.** Position → speed (first derivative) → acceleration (second derivative). The push into your seat is f″, not f′.

**Equation.** f″(x) = derivative of f′(x). f″ > 0: the curve bends up like a bowl. f″ < 0: it bends down like a cap.

**Worked calculation.** f(x) = x³ − 2x + 4 → f′(x) = 3x² − 2 → f″(x) = 6x. At x = 1, f″ = 6: bowl-shaped. At x = −1, f″ = −6: cap-shaped.

**Why use it.** It tells a valley from a hilltop, and says how sharply the loss reacts to a weight, which decides how big a training step is safe.

**Not for.** Deciding anything when f″ = 0. The test is silent there (see Idea 4).

## Idea 4 · Minima and maxima: where the slope is zero

**Real life.** A samosa stall. Too cheap: no margin. Too dear: no customers. Somewhere in between, profit peaks. At the peak, a tiny price change makes no difference: the slope is zero.

**Recipe.**
1. Compute f′(x).
2. Solve f′(x) = 0 → the stationary points.
3. Check f″ there: **positive → minimum; negative → maximum; zero → undecided**, so look at the sign of f′ just left and right (− then + is a minimum; + then − is a maximum; same sign on both sides is neither).
4. Also check the ends of the allowed range: the best value can sit at an edge where the slope isn't zero.

**Worked calculation.** Each samosa costs ₹10 to make. At price p you sell 100 − 2p a day.
1. Profit(p) = (p − 10)(100 − 2p) = −2p² + 120p − 1000.
2. Profit′(p) = −4p + 120 = 0 → p = **₹30**.
3. Profit″ = −4 < 0 → a maximum ✓.
4. Profit(30) = 20 × 40 = **₹800** a day. Check the neighbours: ₹29 → 19 × 42 = 798; ₹31 → 21 × 38 = 798. Both lower ✓.

**Trap.** f′ = 0 is not proof of a minimum. For x³ at 0 the slope is zero, but the curve keeps rising. For x⁴ at 0 there *is* a minimum, yet f″(0) = 0.

**Why use it.** Fitting any model means finding the weights where the loss is lowest. For one weight and MSE you can solve f′(w) = 0 on paper, which you will do today.

**Not for.** Deep networks: millions of weights and no way to solve f′ = 0 directly. There you use the slope as a pointer and step downhill, w ← w − (small step) × f′(w). That is **gradient descent**, Saturday's lab.

## Idea 5 · The numerical derivative: measure the slope without a formula

**Real life.** Tuning a shower. You don't know the formula from tap angle to temperature. You nudge the tap a little each way and feel the difference.

**Equations.**
- Forward: [ f(x + h) − f(x) ] / h. Error shrinks in step with h.
- **Central: [ f(x + h) − f(x − h) ] / (2h)**. Error shrinks with h², so it is much better for one extra evaluation.

**Worked calculation.** f(x) = x³ − 2x + 4 at x = 1. True slope: 3 − 2 = 1. Take h = 0.1:
1. f(1) = 3; f(1.1) = 1.331 − 2.2 + 4 = 3.131; f(0.9) = 0.729 − 1.8 + 4 = 2.929.
2. Forward: (3.131 − 3) / 0.1 = **1.31** (31 % off).
3. Central: (3.131 − 2.929) / 0.2 = **1.01** (1 % off).

**How small should h be?** Not as small as possible. Computers keep about 16 digits; with a tiny h, f(x + h) and f(x − h) agree in almost all of them, and subtracting leaves rounding noise. For values of ordinary size, h around 10⁻⁴ to 10⁻⁶ is a good start for central differences.

**Why use it.** To check your hand-made derivative ("gradient checking"), and for black boxes such as simulators.

**Not for.** Training big models: one million weights would need two million loss evaluations per step. Nor for raw noisy sensor data: differences amplify noise, so smooth first.

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| How fast is it changing right now? | f′(x) | Speedometer |
| One thing feeds another: what is the overall rate? | Chain rule | $ → ₹ → ₹ with GST |
| Speeding up or slowing down? Bowl or cap? | f″(x) | Push into your seat |
| Best price, lowest cost, and I have a formula | Solve f′ = 0, then check f″ and the edges | Samosa stall |
| No formula, but I can run it | Central difference | Nudging the shower tap |
| Is my hand-made derivative right? | Compare with a central difference | Checking a bill twice |
| Too many dials to solve f′ = 0 | Gradient descent (Saturday) | Walking downhill in fog |

## Derivations worth doing once on paper

**Power rule for x².** ((x + h)² − x²) / h = (2xh + h²) / h = 2x + h → 2x. For xⁿ, expanding (x + h)ⁿ gives xⁿ + n xⁿ⁻¹ h + (terms with h² or higher). Subtract xⁿ, divide by h, let h → 0: only n xⁿ⁻¹ survives.

**Product rule.** f(x + h) g(x + h) − f(x) g(x) = [f(x + h) − f(x)] g(x + h) + f(x) [g(x + h) − g(x)]. Divide by h and let h → 0: f′g + fg′.

**Sigmoid (you'll need it in Week 5).** σ(x) = 1 / (1 + e⁻ˣ) = (1 + e⁻ˣ)⁻¹. Chain rule: σ′ = −(1 + e⁻ˣ)⁻² · (−e⁻ˣ) = e⁻ˣ / (1 + e⁻ˣ)² = σ(1 − σ). At x = 0: 0.5 × 0.5 = 0.25, the steepest it ever gets.

**MSE for one weight.** With centred data, L(w) = mean((w x − t)²).
1. Each row, by the chain rule: 2 (w x − t) · x.
2. Average: L′(w) = 2 · mean(x (w x − t)) = 2 (w · mean(x²) − mean(x t)).
3. Set to zero: **w\* = mean(x t) / mean(x²)**, which is covariance ÷ variance, the regression slope from Week 2.
4. L″(w) = 2 · mean(x²) > 0 unless every x is the same. So the curve is a bowl everywhere, with exactly one valley.

**Why central beats forward.** Taylor's formula: f(x ± h) = f ± h f′ + (h²/2) f″ ± (h³/6) f‴ + …
- Forward: [f(x + h) − f] / h = f′ + **(h/2) f″** + …: error in step with h.
- Central: the f″ terms cancel, leaving f′ + **(h²/6) f‴** + …: error in step with h². For a parabola f‴ = 0, so the central difference is exact for any h, apart from rounding.
- Check with f = x³ − 2x + 4 at x = 1, h = 0.1: central error = (0.01 / 6) × 6 = 0.01 → 1.01 ✓. Forward error = 0.05 × 6 + 0.01 = 0.31 → 1.31 ✓.

**Rounding.** The subtraction also carries an error of about (10⁻¹⁶ × size of f) / h, which grows as h shrinks. Balancing the two gives h ≈ 10⁻⁸ for forward and h ≈ 10⁻⁵ for central, when f and x are of ordinary size.

## Common mistakes

- Forgetting the inner derivative in the chain rule: ((3x − 12)²)′ is **not** 2(3x − 12).
- Reading f′ = 0 as "minimum". Check f″ or the signs on both sides.
- Reading f″ = 0 as "not an extremum". x⁴ has a minimum at 0 with f″(0) = 0.
- Forgetting the edges of the allowed range (a price cap, a valve limit).
- Making h as small as possible in a numerical derivative.
- Using float32 for finite differences.
- Thinking a slope of −203 means "far from the best". Slope size depends on units and bend, not just distance.

## Free references

- Gilbert Strang, *Calculus* (free online textbook, MIT OpenCourseWare).
- 3Blue1Brown, *Essence of Calculus* (YouTube), chapters on derivatives and the chain rule.
- Khan Academy, *Differential Calculus*, for practice sheets with answers.
- SciPy docs: `scipy.optimize.minimize_scalar`, `scipy.optimize.approx_fprime`, `scipy.differentiate.derivative` (SciPy 1.15 or newer; the old `scipy.misc.derivative` has been removed).
