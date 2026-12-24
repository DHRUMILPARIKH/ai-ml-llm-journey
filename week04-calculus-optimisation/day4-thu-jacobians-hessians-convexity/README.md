# Week 4 · Thursday · Jacobians, Hessians, convexity, second-derivative test

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week04-calculus-optimisation/day4-thu-jacobians-hessians-convexity/exercise.ipynb)

**Reading:** Kneusel, *Math for Deep Learning*, Ch 8 "Matrix Calculus" (from "Jacobians and Hessians" to the end of the chapter), printed pp 205–220 (PDF viewer pp 233–248), explained in [book-notes.md](book-notes.md).
**Checklists:** BITS course 1 (maths foundations: convexity). IITD Module 3 "Mathematical Foundations for Machine Learning" lists "Convex and Non-Convex, Gradient and Hessian, Positive Definite and Semi-Definite, Second Derivative Test" under optimisation. Today covers all four.
**Hands-on:** the Hessian of the least-squares loss on CCPP is 2XᵀX; its eigenvalues prove the loss is convex, and its condition number shows why scaling matters: [exercise.ipynb](exercise.ipynb)
**Check:** [knowledge-check.md](knowledge-check.md)

---

## Start here: words you need today

Monday: derivative, second derivative, f″ test. Tuesday: partial derivatives, gradient. Wednesday: Jacobian as a table of partials, layouts, gradient of ‖X**w** − **y**‖². Week 3: eigenvalues, eigenvectors, determinant, inverse, condition number of a matrix. New today:

| Term | Plain meaning |
| --- | --- |
| **Critical point** | A point where the gradient is zero: flat in every direction. It can be a bottom, a top, or a saddle. |
| **Hessian** H | The table of all second partial derivatives of a single-number function: Hᵢⱼ = ∂²f/∂xᵢ∂xⱼ. It measures **curvature**: how the slope itself changes. |
| **Symmetric matrix** | Equal to its own transpose (Hᵢⱼ = Hⱼᵢ). Hessians of smooth functions are symmetric because the order of differentiation doesn't matter. |
| **Positive definite (PD)** | A symmetric matrix whose eigenvalues are all > 0. Equivalent: **v**ᵀH**v** > 0 for every non-zero **v**. The surface curves **up** in every direction. |
| **Positive semi-definite (PSD)** | All eigenvalues ≥ 0. Curves up or stays flat; never curves down. |
| **Indefinite** | Some eigenvalues > 0 and some < 0: up in one direction, down in another. That is a saddle. |
| **Saddle point** | A critical point that is a minimum along one direction and a maximum along another, like a mountain pass or a horse's saddle. |
| **Convex function** | A function whose graph is a bowl: the straight line (chord) between any two points on the graph never goes below the graph. |
| **Condition number** κ | For a PD Hessian: largest eigenvalue ÷ smallest. It says how stretched the bowl is. κ = 1 is a round bowl; κ = 10¹⁰ is a long thin canyon. |
| **Taylor approximation** | Replacing a curve near a point by a straight line (1st order) or a parabola (2nd order) built from the derivatives at that point. |
| **Newton's method** | Jump straight to the bottom of the local parabola: step = −H⁻¹∇f. A "second-order" method because it uses the Hessian. |
| **First-order method** | Uses only the gradient (gradient descent, SGD, Adam). |

## The one-line summary

The **Jacobian** is the first derivative of a vector function; the **Hessian** is the second derivative of a scalar function. The Hessian's **eigenvalues** say whether a flat point is a bottom, a top or a saddle, whether a loss is **convex** (one bottom, no traps), and, through the **condition number**, how hard gradient descent will find it.

---

## Idea 1 · The Jacobian: the best linear guess for a vector function

**Real life.** A phone's fitness app turns (running speed, minutes) into (calories, distance). If you run a bit faster and a bit longer, how do both outputs change? The Jacobian is the "exchange-rate table" between small input changes and small output changes.

**Equation.** For **f**: ℝᵐ → ℝⁿ, J is n × m with Jᵢⱼ = ∂fᵢ/∂xⱼ. Near a point **a**: **f**(**a** + Δ**x**) ≈ **f**(**a**) + J Δ**x**.

**Worked calculation.** **f**(x₀, x₁) = (x₀²x₁, 3x₀ + x₁²) at **a** = (2, 1).
1. **f**(2, 1) = (4·1, 6 + 1) = (4, 7).
2. Partials: ∂f₀/∂x₀ = 2x₀x₁ = 4; ∂f₀/∂x₁ = x₀² = 4; ∂f₁/∂x₀ = 3; ∂f₁/∂x₁ = 2x₁ = 2. So J = [[4, 4], [3, 2]].
3. Move by Δ**x** = (0.1, −0.1): J Δ**x** = (0.4 − 0.4, 0.3 − 0.2) = (0, 0.1). Predicted **f** ≈ (4, 7.1).
4. Exact: **f**(2.1, 0.9) = (4.41·0.9, 6.3 + 0.81) = (3.969, 7.11). The guess is off by only (−0.031, 0.01): the error shrinks like Δx², so it is tiny for small steps.

**Why use it.** Backpropagation multiplies the Jacobians of the layers (Week 5). Robotics (joint angles → hand position), Newton's method for systems of equations, and the stability of dynamic systems all use it.

**Not for.** Large steps: it is a straight-line guess, so it fails when you move far from **a** or across a kink.

## Idea 2 · The Hessian: curvature of a loss surface

**Real life.** Driving on a hill road. The gradient is how steep the road is under the car. The Hessian is how fast the steepness changes: a gentle curve vs. a sharp hairpin. A good driver brakes before the hairpin; a second-order optimiser shortens its step where curvature is high.

**Equation.** H = [∂²f/∂xᵢ∂xⱼ] = J(∇f), the Jacobian of the gradient. Near **a**: f(**a** + Δ) ≈ f(**a**) + ∇f(**a**)ᵀΔ + ½ ΔᵀH Δ.

**Worked calculation.** A shop's cost model (₹ thousand) for price x and ad spend y: f(x, y) = x² + xy + 2y² − 4x − 6y.
1. Gradient: ∂f/∂x = 2x + y − 4; ∂f/∂y = x + 4y − 6.
2. Second partials: ∂²f/∂x² = 2, ∂²f/∂y² = 4, ∂²f/∂x∂y = ∂²f/∂y∂x = 1. So H = [[2, 1], [1, 4]]: constant, because f is quadratic.
3. Critical point: 2x + y = 4 and x + 4y = 6. From the first, y = 4 − 2x; then x + 16 − 8x = 6, so x = 10/7 ≈ 1.429 and y = 8/7 ≈ 1.143.
4. f there = −44/7 ≈ −6.286.

**Why use it.** It tells you the shape around a point, which is what the second-derivative test, Newton's method and the condition number all need.

**Not for.** Large models as a full matrix: a network with k weights has a k × k Hessian (k = 10⁹ means 10¹⁸ entries). In practice people use Hessian-vector products or diagonal approximations instead.

## Idea 3 · The second-derivative test with eigenvalues

**Real life.** Standing in fog at a flat spot. Walk a step in every direction. If every direction goes up, you're in a pit (minimum). If every direction goes down, you're on a summit (maximum). If some go up and some go down, you're on a mountain pass (saddle).

**Rule.** At a critical point (∇f = 0), look at the eigenvalues λᵢ of H:

| Eigenvalues | Hessian is | Point is |
| --- | --- | --- |
| all > 0 | positive definite | local **minimum** |
| all < 0 | negative definite | local **maximum** |
| some > 0, some < 0 | indefinite | **saddle** |
| some = 0, the rest one sign | semi-definite | **test is inconclusive** |

For 2 × 2: det H = λ₁λ₂ and trace = λ₁ + λ₂. det > 0 and H₁₁ > 0 → min; det > 0 and H₁₁ < 0 → max; det < 0 → saddle; det = 0 → inconclusive.

**Worked calculation (shop, continued).** H = [[2, 1], [1, 4]].
1. trace = 6, det = 2·4 − 1·1 = 7.
2. λ = (6 ± √(36 − 28))/2 = 3 ± √2 = 4.414 and 1.586. Both > 0.
3. So (10/7, 8/7) is a **minimum**: the cheapest price/ad mix.

**Saddle.** f = x² − y² at (0, 0): H = diag(2, −2), eigenvalues 2 and −2 → saddle (a Pringles crisp).
**Inconclusive.** f = x⁴ + y⁴ and f = −x⁴ − y⁴ both have H = 0 at the origin, yet one is a minimum and the other a maximum. Zero eigenvalues tell you nothing; look at higher-order terms or nearby values.

**Why use it.** It confirms that a solution is a minimum and not a saddle. In deep learning, analyses of the eigenvalues of the loss Hessian explain sharp vs. flat minima and why training stalls near saddles.

**Not for.** Points where the gradient is not zero (the test only applies at critical points), or non-smooth functions at their kinks (ReLU at 0, |x| at 0).

## Idea 4 · Convexity: one valley, no traps

**Real life.** A salad bowl vs. an egg tray. Drop a marble anywhere in the bowl and it rolls to the single bottom. In the egg tray it gets stuck in whichever cup it lands in. Convex losses are bowls.

**Definition.** f is convex if, for any points **a**, **b** and any 0 ≤ θ ≤ 1: f(θ**a** + (1 − θ)**b**) ≤ θ f(**a**) + (1 − θ) f(**b**). The chord lies on or above the graph.
**Test for smooth f.** f is convex ⇔ H is **PSD at every point**. If H is PD everywhere, f is strictly convex and has at most one minimum.

**Worked calculation.**
1. f(x) = x², a = −1, b = 3, θ = 0.5: f(midpoint) = f(1) = 1; average of the ends = (1 + 9)/2 = 5. 1 ≤ 5 ✓.
2. Least squares L(**w**) = ‖X**w** − **y**‖²: H = 2XᵀX. For any **v**: **v**ᵀ(2XᵀX)**v** = 2‖X**v**‖² ≥ 0. So H is always PSD and the loss is **convex**, for every dataset. If X has full column rank, X**v** ≠ 0 for **v** ≠ 0, so H is PD and the minimum is unique.
3. Logistic loss: H = Xᵀ S X / n with S = diag(pᵢ(1 − pᵢ)), each pᵢ(1 − pᵢ) between 0 and 0.25. Same argument: PSD, so convex.

**Why use it.** For a convex loss, any local minimum is the global minimum, and gradient descent with a sensible step size will find it. Linear regression, ridge, lasso, logistic regression and SVMs are all convex; that is why they are reliable.

**Not for.** Neural networks: their losses are **non-convex** (many minima and saddles). The guarantees above do not apply; we rely on good initialisation, SGD noise and over-parameterisation instead.

## Idea 5 · The condition number: why feature scaling matters

**Real life.** A cricket ground that is round vs. one that is 1 m wide and 1 km long. Aim at the centre of the round one and you get there directly. On the long thin strip, every throw that is a little off in the narrow direction bounces wall to wall (zig-zags) while you barely move along the length.

**Equation.** κ = λ_max / λ_min of the (PD) Hessian. Gradient descent is stable only for step η < 2/λ_max. With η = 1/λ_max, the error in the flattest direction shrinks by a factor (1 − 1/κ) per step, so the number of steps grows roughly like κ · ln(1/ε).

**Worked calculation.** f(x, y) = ½(x² + 100y²): H = diag(1, 100), κ = 100.
1. Largest safe step: η < 2/100 = 0.02. Take η = 0.01.
2. y-update: y ← y − 0.01·100y = 0: y is solved in **one** step.
3. x-update: x ← x − 0.01x = 0.99x. To shrink x by 1000×: n = ln(1000)/ln(1/0.99) = 6.908/0.01005 ≈ 687.3, so **688** steps.
4. Rescale y′ = 10y: f = ½(x² + y′²), κ = 1, η = 1 solves both in one step.

**Why use it.** It explains why we standardise features before gradient descent (today's hands-on: CCPP's κ drops from about 4.5 × 10¹⁰ to about 24), why tiny eigenvalues from collinear features make weights unstable, and why adaptive optimisers (RMSProp, Adam) help.

**Not for.** Closed-form solvers like `np.linalg.lstsq` care less (they use SVD), though extreme κ still costs digits of accuracy (Week 3).

## Idea 6 · Newton's method: use the curvature to jump

**Real life.** Two GPS apps. One only knows which way is downhill (gradient descent): it takes many small steps. The other also knows how the road curves (Hessian): it estimates where the valley floor is and jumps there.

**Equations.**
- Root finding: xₙ₊₁ = xₙ − f(xₙ)/f′(xₙ); for vector **f**: **x**ₙ₊₁ = **x**ₙ − J⁻¹**f**(**x**ₙ).
- Minimisation (roots of the gradient): **x**ₙ₊₁ = **x**ₙ − H⁻¹∇f(**x**ₙ). In code, solve H**d** = ∇f; don't form H⁻¹.

**Worked calculation.**
1. √2 as the root of 2 − x², from x₀ = 1: x₁ = 1 − (1)/(−2) = 1.5; x₂ = 1.5 − (−0.25)/(−3) = 1.41667; x₃ = 1.4142157; x₅ = 1.4142135623730951, all 16 digits. The number of correct digits roughly doubles every step ("quadratic convergence").
2. Shop cost from (0, 0): ∇f = (−4, −6); H⁻¹ = (1/7)[[4, −1], [−1, 2]]; step = −H⁻¹∇f = (1/7)(16 − 6, −4 + 12) = (10/7, 8/7). **One step lands exactly on the minimum**, because f is quadratic. The same happens for least squares on CCPP.

**Why use it.** Small, smooth problems where precision matters: logistic regression solvers (`newton-cg`, IRLS), statistics packages, physics. Quasi-Newton (L-BFGS) approximates H cheaply and is scikit-learn's default for `LogisticRegression`.

**Not for.** Big neural networks (a k × k matrix and an O(k³) solve per step), or non-convex regions: Newton finds **critical points**, not minima, so near a saddle it can jump straight to the saddle.

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| How do several outputs react to small input changes? | Jacobian J | Fitness app: speed and minutes → calories and distance |
| How curved is my loss around here? | Hessian H = J(∇f) | Hill road: gentle bend or hairpin |
| Is this flat point a min, max or saddle? | Eigenvalues of H at ∇f = 0 | Fog test: step every way and feel up/down |
| Will gradient descent find the global minimum? | Convexity: H PSD everywhere | Salad bowl vs. egg tray |
| Why is gradient descent so slow? | Condition number κ = λ_max/λ_min | Long thin cricket strip |
| Fast and precise on a small smooth problem? | Newton / L-BFGS | GPS that knows the road's curvature |
| Millions of weights? | First-order (SGD, Adam), with scaled inputs | Small, cheap steps in the right direction |

## Common mistakes

1. **Using `np.linalg.eig` on a Hessian.** It returns complex numbers in NumPy 2.x and doesn't sort. Use `np.linalg.eigvalsh` for symmetric matrices: real values, ascending.
2. **Applying the test where ∇f ≠ 0.** Eigenvalues there describe curvature, not the type of point.
3. **Reading zero eigenvalues as "minimum".** Zero means inconclusive.
4. **Forgetting the 1/n.** The Hessian of the *mean* squared error is (2/n)XᵀX; of the *sum* it is 2XᵀX. Same eigenvectors, same κ, eigenvalues n times smaller.
5. **Inverting H.** Solve H**d** = **g** with `np.linalg.solve` (or Cholesky). It is faster and more accurate.
6. **Assuming "converged" means "minimum".** Check the Hessian, or at least nearby values.
7. **Not scaling features.** On raw CCPP, κ ≈ 4.5 × 10¹⁰: gradient descent crawls. Standardise first.

## Free references

- S. Boyd and L. Vandenberghe, *Convex Optimization*, Ch 2–3 (free PDF): https://web.stanford.edu/~boyd/cvxbook/
- Goodfellow, Bengio, Courville, *Deep Learning*, §4.3 "Gradient-Based Optimization" (Jacobian, Hessian, condition number): https://www.deeplearningbook.org/contents/numerical.html
- Gabriel Goh, "Why Momentum Really Works" (interactive; ill-conditioning): https://distill.pub/2017/momentum/
- Wikipedia, "Second partial derivative test": https://en.wikipedia.org/wiki/Second_partial_derivative_test
