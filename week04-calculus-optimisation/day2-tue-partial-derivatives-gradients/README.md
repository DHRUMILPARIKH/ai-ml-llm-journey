# Week 4 · Tuesday · Partial derivatives and gradients

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week04-calculus-optimisation/day2-tue-partial-derivatives-gradients/exercise.ipynb)

**Reading:** Kneusel, *Math for Deep Learning*, Ch 7, printed pp 181–191 (PDF viewer pp 209–219), explained in [book-notes.md](book-notes.md).
**Hands-on:** derive the gradient of the multi-feature MSE on CCPP, code it, and check it with finite differences: [exercise.ipynb](exercise.ipynb)
**Check:** [knowledge-check.md](knowledge-check.md)

---

## Start here: words you need today

Monday covered derivatives, slopes, h → 0, minima and maxima. Week 3 covered vectors, dot products, norms and unit vectors. New today:

| Term | Plain meaning |
| --- | --- |
| **Function of several variables** f(x, y) | A machine with several input dials and one output number. Example: your phone bill depends on data used *and* minutes called. |
| **Partial derivative** ∂f/∂x | The slope when you turn only the x dial and keep every other dial frozen. ∂ is a curly d, read "partial". |
| **Mixed partial** ∂²f/∂x∂y | Take ∂/∂y first, then ∂/∂x of the result. It measures how the x-slope changes as y changes (an interaction). |
| **Multivariable chain rule** | When an input affects the output through several routes, multiply along each route and **add** the routes. |
| **Gradient** ∇f | All the partial derivatives stacked in one vector: (∂f/∂x₁, …, ∂f/∂xₙ). ∇ is read "del" or "nabla". |
| **Scalar field / vector field** | A scalar field gives one number at every point (temperature in a room). A vector field gives an arrow at every point (wind on a map). The gradient of a scalar field is a vector field. |
| **Directional derivative** D_u f | The slope if you walk in direction u (a unit vector): D_u f = u · ∇f. |
| **Contour line** | A line joining points with the same output, like height lines on a trekking map. |
| **Gradient check** | Comparing your formula for ∇f against slopes measured by finite differences. |
| **Relative error** | ‖measured − formula‖ / ‖formula‖. Below about 1e−6 means "the formula is right". |

## A picture first

![Left: gradient arrows of x² + xy + y² with the book's point. Right: contours of CCPP MSE against two weights, with downhill arrows](gradient-fields.png)

Left: the book's bowl, with the gradient at (0.5, −0.4) in red. Right: the real MSE of a two-weight model on power-plant data. Downhill arrows (−∇) cross the contour lines at right angles; they don't point at the minimum (green star) unless the bowl is round.

## Idea 1 · Partial derivative: turn one dial, freeze the rest

**Real life.** A fielder throws a cricket ball. The distance it carries (ignoring air resistance) is d(v, θ) = v² sin(2θ) / g, with speed v, angle θ and g = 9.81 m/s². Two questions a coach can ask: "If you throw 1 m/s harder at the same angle, how much further does it go?" and "If you keep the same speed but change the angle by one degree?" Each is a partial derivative.

**Equation.** ∂f/∂x = the limit, as h → 0, of [ f(x + h, y) − f(x, y) ] / h. y doesn't move.

**Worked calculation** at v = 30 m/s, θ = 30° (so 2θ = 60°, sin 60° = 0.8660, cos 60° = 0.5):

1. Distance: d = 900 × 0.8660 / 9.81 = **79.45 m**.
2. Freeze θ; differentiate v² → 2v: ∂d/∂v = 2v sin(2θ) / g = 60 × 0.8660 / 9.81 = **5.297 m per (m/s)**.
3. Freeze v; differentiate sin(2θ) → 2 cos(2θ) (chain rule): ∂d/∂θ = 2v² cos(2θ) / g = 1800 × 0.5 / 9.81 = **91.74 m per radian**.
4. One degree is π/180 = 0.01745 rad, so that's 91.74 × 0.01745 = **1.60 m per degree**.
5. Check by measuring: d(31, 30°) − d(29, 30°) = 10.59 m over 2 m/s → 5.297 ✓.

**How to read it.** At this point, extra speed buys 5.3 m per m/s; steepening the angle by one degree buys 1.6 m. Both are positive, so both help. At θ = 45°, ∂d/∂θ = 0: the angle is already the best one.

**Why use it.** Any time an outcome has several causes and you want the effect of one with the others held fixed: pricing (price vs advertising), process tuning (temperature vs pressure), and every weight in a model.

**Not for.** Big moves, or moving two dials at once. Partials are local and one-at-a-time; for a combined move you need the gradient and the directional derivative (Idea 2).

## Idea 2 · The gradient: one arrow that says "uphill is that way"

**Real life.** You're on a hill in fog with a trekking map. The gradient is an arrow drawn at your feet: it points straight uphill, and its length says how steep. To descend fastest, walk the opposite way.

**Equations.**
- ∇f(x) = (∂f/∂x₁, ∂f/∂x₂, …, ∂f/∂xₙ)
- Slope in direction u (‖u‖ = 1): D_u f = u · ∇f = ‖∇f‖ cos θ
- Steepest uphill: u = ∇f / ‖∇f‖ (slope +‖∇f‖). Steepest downhill: u = −∇f / ‖∇f‖ (slope −‖∇f‖). Along the contour: slope 0.

**Worked calculation.** f(x, y) = x² + 3y² at the point (2, 1):

1. ∂f/∂x = 2x = 4; ∂f/∂y = 6y = 6. So ∇f = (4, 6).
2. Steepness: ‖∇f‖ = √(16 + 36) = √52 = **7.211**.
3. Walk in direction u = (0.6, 0.8) (a unit vector: 0.36 + 0.64 = 1): D_u f = 0.6 × 4 + 0.8 × 6 = 2.4 + 4.8 = **7.2**, just below the maximum.
4. Steepest uphill direction: (4, 6) / 7.211 = (0.555, 0.832).
5. Direction along the contour: (0.832, −0.555): slope 0.832 × 4 − 0.555 × 6 = 0.

**Why use it.** Gradient descent (Saturday's lab), sensitivity analysis ("which input matters most here?"), and saliency maps that show which pixels a vision model looked at.

**Not for.** Finding the minimum in one jump. The arrow shows the best *direction at this point*. On a stretched bowl it points across the valley, not towards its bottom. It also says nothing at sharp corners (|x|, ReLU at 0) without extra rules.

## Idea 3 · The multivariable chain rule: add up every route

**Real life.** Petrol prices rise. Your monthly travel cost rises through two routes: cab fares and bus fares. Total effect = (rise in cab fare × how much you use cabs) + (rise in bus fare × how much you use buses).

**Equation.** If f depends on x and y, and both depend on r:
∂f/∂r = (∂f/∂x)(∂x/∂r) + (∂f/∂y)(∂y/∂r)

**Worked calculation: the ML version.** One training example, two features: x = (2, −1), target y = 4. Model ŷ = w₁x₁ + w₂x₂ + b with w = (1, 3), b = 0.5. Loss L = (ŷ − y)².

1. Prediction: ŷ = 2 − 3 + 0.5 = −0.5. Error e = ŷ − y = −4.5. L = 20.25.
2. Outer slope: dL/dŷ = 2e = −9.
3. Inner slopes: ∂ŷ/∂w₁ = x₁ = 2; ∂ŷ/∂w₂ = x₂ = −1; ∂ŷ/∂b = 1.
4. Multiply: ∂L/∂w₁ = −9 × 2 = **−18**; ∂L/∂w₂ = −9 × −1 = **+9**; ∂L/∂b = **−9**.
5. Read it: increase w₁ and b, decrease w₂. All three moves raise ŷ towards 4.

**Why use it.** Whenever there are layers: loss ← prediction ← weights. Backpropagation (Week 5) is this rule run backwards through a network.

**Not for.** Forgetting a route. If a variable reaches f by two paths and you only follow one, the answer is silently wrong. A gradient check catches this.

## Idea 4 · The gradient of the MSE, and how to check it

**Real life.** A shop weighing scale is calibrated against a known 1 kg weight before it's trusted. Your gradient formula is checked against slopes measured by nudging each weight.

**Equations.** Stack n examples in X (one row each, first column all 1s for the intercept) and targets in y.
- MSE(w) = (1/n) Σᵢ (xᵢ · w − yᵢ)²
- Using Idea 3 on each term: ∂MSE/∂wⱼ = (2/n) Σᵢ (xᵢ · w − yᵢ) xᵢⱼ
- All j at once: **∇MSE(w) = (2/n) Xᵀ(Xw − y)**. In words: errors, weighted by each feature, averaged, times 2.
- Check: gⱼ ≈ [MSE(w + h eⱼ) − MSE(w − h eⱼ)] / (2h), where eⱼ is 1 in place j, 0 elsewhere. Relative error ‖g_num − g‖ / ‖g‖ should be about 1e−7 or smaller.

**Worked calculation.** Three points x = (−1, 0, 1), y = (2, 1, −3); model ŷ = wx + b. At (w, b) = (1, 1):

1. Predictions (0, 1, 2); errors e = (−2, 0, 5).
2. ∂/∂w = (2/3)(−2 × −1 + 0 × 0 + 5 × 1) = (2/3)(7) = **4.667**.
3. ∂/∂b = (2/3)(−2 + 0 + 5) = (2/3)(3) = **2.0**.
4. MSE = (4 + 0 + 25) / 3 = 9.667. Both partials are positive: lower w and b.
5. At (w, b) = (−2.5, 0) the predictions are (2.5, 0, −2.5) and the errors (0.5, −1, 0.5); both partials are 0 and MSE = 0.5. That's the minimum.

**Why use it.** Every hand-written gradient (custom losses, research code, today's notebook) should pass a gradient check before you train with it. PyTorch has `torch.autograd.gradcheck` for the same purpose.

**Not for.** Training. A finite-difference gradient costs 2 loss evaluations per weight: 10 for today's model, 2 billion per step for a 1-billion-weight model. Use it to *test* analytic or autograd gradients on a few weights, not to replace them.

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| How does the output change if I move only this one input? | Partial derivative ∂f/∂xⱼ | "Throw harder, same angle" |
| Which way is the output rising fastest, and how steeply? | Gradient ∇f, length ‖∇f‖ | Arrow on the hillside |
| How fast does it change along my chosen path? | Directional derivative u · ∇f | Walking a diagonal trail |
| Which way should I move the weights to cut the loss? | −∇L | Walking downhill in fog |
| The input affects the output through several stages or routes | Multivariable chain rule | Petrol → cab and bus fares |
| Is my gradient code right? | Central-difference gradient check | Calibrating a scale |
| How does one slope change as another input changes? | Mixed partial ∂²f/∂x∂y | Price effect when an advert runs |

## Common mistakes

- **Forgetting to freeze the other variables.** In ∂/∂x of 3xyz, the answer is 3yz, not 3yz + 3xz + 3xy.
- **Mixing up uphill and downhill.** The gradient points uphill. Gradient descent subtracts it.
- **Sign of the error.** (2/n) Xᵀ(Xw − y) and (2/n) Xᵀ(y − Xw) differ by a minus sign. Use the wrong one and training climbs: loss goes up every step.
- **Sum vs mean.** Σ instead of mean makes the gradient n times larger. The direction is the same, but your learning rate is now 7,654 times too big.
- **Too small an h.** With h = 1e−9 rounding errors dominate (relative error ~1e−5 in today's notebook, against ~1e−9 at h = 1e−5).
- **Expecting the gradient to point at the minimum.** It points across contour lines. It only aims at the minimum when the bowl is perfectly round.

## Free references

- 3Blue1Brown, *Essence of Calculus*, and Khan Academy, "Partial derivatives" and "Gradient" (Multivariable calculus unit).
- Gilbert Strang, *Calculus* (MIT OpenCourseWare, free PDF), Ch 13 "Partial Derivatives".
- Stanford CS231n notes, "Optimization: Stochastic Gradient Descent", section on gradient checking.
- PyTorch docs: `torch.autograd.gradcheck`. SciPy docs: `scipy.optimize.check_grad`.
