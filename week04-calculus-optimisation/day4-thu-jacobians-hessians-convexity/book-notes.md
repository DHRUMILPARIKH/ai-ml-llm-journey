# Book notes · Week 4 · Thursday · Jacobians, Hessians, convexity, second-derivative test

You don't need to open the book. Each section is explained below in plain words, in the book's order. Every number and code listing was re-run in Python (NumPy 2.5, SciPy 1.18, scikit-learn 1.9, SymPy).

**Kneusel, *Math for Deep Learning*, Ch 8 "Matrix Calculus", from "Jacobians and Hessians" to the chapter summary: printed pp 205–220 (PDF viewer pp 233–248).** For this book, PDF page = printed page + 28. Wednesday stopped at the start of "Jacobians and Hessians" on p 205; today finishes the chapter. Chapter 9 (data flow in networks) starts on p 221.

**Checklists.** BITS course 1 (maths foundations) lists convexity: named here only. IITD Module 3 ("Mathematical Foundations for Machine Learning") lists "Convex and Non-Convex, Gradient and Hessian, Positive Definite and Semi-Definite, Second Derivative Test". The book covers the Hessian and the eigenvalue test; it does **not** define convexity or the condition number. Those are in README Ideas 4–5.

## Sections

### 1. Jacobians and Hessians: the big picture (p 205)

**The idea.** The book restates the Jacobian from Wednesday (Eq 8.14): the n × m table of ∂fᵢ/∂xⱼ for a function with m inputs and n outputs. Its one-sentence summary of the section: the Jacobian generalises the **first** derivative, the Hessian generalises the **second**.

**Analogy.** Speed and acceleration of a car: speed (1st derivative) says how position changes; acceleration (2nd) says how speed changes.

**Why it matters for ML.** These two matrices are the whole vocabulary of optimisation: gradients (and Jacobians) drive every training step; Hessians explain why the steps work or fail.

### 2. Concerning Jacobians, and Table 8-2 (pp 205–206)

**The idea.** Each row of the Jacobian is the transposed gradient of one output, so the Jacobian is a "stack of gradients". Table 8-2 shows the three levels: vector function of a vector → Jacobian matrix; scalar function of a vector → gradient (a row vector in numerator layout); scalar of a scalar → slope df/dx. All three answer "how does the output change near this point?"

**Example (ours).** **f**(x₀, x₁) = (x₀²x₁, 3x₀ + x₁²) at (2, 1): J = [[4, 4], [3, 2]]. Moving by (0.1, −0.1), J predicts (4, 7.1); the exact value is (3.969, 7.11).

**Analogy.** A recipe card that lists, for each dish, how much its taste changes per extra spoon of each ingredient.

**Why it matters for ML.** The book says it will reuse the Jacobian for backpropagation (Ch 10). Every layer is a vector function; backprop multiplies their Jacobians.

### 3. Autonomous differential equations (pp 206–208)

**The idea.** A differential equation links a function to its own rates of change. "Autonomous" means time does not appear explicitly on the right-hand side. The book's system: dx/dt = 4x − 2xy, dy/dt = 2y + xy − 2y². Think of x and y as two interacting populations. Written as one vector function **f**(**x**) (Eq 8.15), its **critical points** (where **f** = 0, nothing changes) are c₀ = (0, 0), c₁ = (0, 1), c₂ = (2, 2) (Eq 8.16). Its Jacobian (Eq 8.17) is J = [[4 − 2x₁, −2x₀], [x₁, 2 + x₀ − 4x₁]].

The **eigenvalues of J** at each critical point classify it:
- both real, same sign → a **node**: stable (a pit) if negative, unstable (a hilltop) if positive;
- real, opposite signs → a **saddle**;
- complex → a **spiral**, stable if the real part is negative.

**The book's numbers, checked.** J(c₀) = [[4, 0], [0, 2]] → eigenvalues 4, 2: unstable node ✓. J(c₁) = [[2, 0], [1, −2]] → 2, −2: saddle ✓. J(c₂) = [[0, −4], [2, −4]] → trace −4, det 8, so λ = −2 ± 2i: stable spiral ✓. We also checked that these are the only three critical points: 4x₀ − 2x₀x₁ = 0 forces x₀ = 0 or x₁ = 2, and each case gives the points above.

**Analogy.** A marble on a landscape: a pit (stable node), a hilltop (unstable node), a mountain pass (saddle), a whirlpool drain (stable spiral).

**Why it matters for ML.** The same eigenvalue logic tells you whether a training run near a point is pulled in or pushed away. The book mentions that some researchers think many "minima" found in deep-network training are really saddle points. The research behind this (Dauphin et al., 2014) argues that in high dimensions, saddle points are far more common than bad local minima and are the main thing that slows training.

### 4. Newton's method (pp 208–211)

**The idea.** A fast way to find where a function equals zero. Start with a guess, replace the curve by its tangent line, and jump to where the line hits zero: xₙ₊₁ = xₙ − f(xₙ)/f′(xₙ) (Eq 8.18). For a vector function the reciprocal 1/f′ becomes the inverse Jacobian: **x**ₙ₊₁ = **x**ₙ − J⁻¹**f**(**x**ₙ) (Eq 8.19).

**The book's example 1, checked (Listing 8-1).** √2 as the root of f(x) = 2 − x², from x = 1: 1.5, 1.41667, 1.4142157, 1.41421356237469, 1.4142135623730951. Five steps give all 16 digits. Re-run: identical output ✓.

**The book's example 2 (Listing 8-2): has bugs.** The book writes the correct 2 × 2 inverse on p 210, with determinant (4 − 2x₁)(2 + x₀ − 4x₁) + 2x₀x₁. But the code types `2-x0-4*x1` (a minus instead of a plus) in two places and `4-2*x0` instead of `4-2*x1`. So the code uses a wrong Jacobian. It still finds critical points, because a wrong-but-invertible matrix keeps the same fixed points, but slowly. That explains the ~17 iterations shown on p 211; real Newton converges much faster.
- With the **corrected** code, the starting point (−1, 2) reaches (2, 2) in **one** step, not (0, 0). (At (−1, 2), **f** = (0, −6) and J = [[0, 2], [2, −7]], so the step is exactly (−3, 0).)
- The starting point (1, 1) gives a **singular** Jacobian (det = 2·(−1) − (−2)·1 = 0), so true Newton cannot even start there.
- Corrected starting points that work: (0.3, 0.8) → (0, 1) in 5 steps; (−0.5, −0.5) → (0, 0) in 4; (1.6, 1.8) → (2, 2) in 5.

**Analogy.** Finding the bottom of a dip in the road by laying a ruler along the slope where you stand and walking to where the ruler meets the ground.

**Why it matters for ML.** The same update, applied to the **gradient** (whose root is a minimum), is Newton's optimisation method (section 7). Newton's root-finding is also how `scipy.optimize.fsolve`-style solvers and many statistics packages work.

### 5. Concerning Hessians (pp 211–212)

**The idea.** For a scalar function of a vector, the Hessian (Eq 8.20) is the square table of all second partials, Hᵢⱼ = ∂²f/∂xᵢ∂xⱼ. It is **symmetric** (true whenever the second partials are continuous, which covers every smooth loss). And it is the Jacobian of the gradient: H = J(∇f).

**The book's example, checked.** f(**x**) = 2x₀² + x₀x₂ + 3x₁x₂ − x₁². Gradient: (4x₀ + x₂, 3x₂ − 2x₁, x₀ + 3x₁). Hessian = [[4, 0, 1], [0, −2, 3], [1, 3, 0]], the same by both routes ✓ (SymPy). It is constant because f is quadratic.

**Analogy.** A cricket pitch report: the gradient says which way the pitch slopes; the Hessian says where it is hollow or humped.

**Why it matters for ML.** The least-squares loss is quadratic too, so its Hessian is a constant, 2XᵀX. That is today's hands-on.

### 6. Minima and maxima (p 213)

**The idea.** The multivariable second-derivative test. At a critical point: all Hessian eigenvalues positive → minimum; all negative → maximum; mixed signs → saddle. For the example, eigenvalues are 4.342, 1.862 and −4.204: mixed signs, so the critical point (the origin: the only solution of ∇f = H**x** = 0) is a **saddle** ✓.

The book adds that the Hessian of a **vector** function is a 3-D stack of matrices (an order-3 tensor), like the three colour channels of an RGB image, and leaves it there.

**What the book leaves out.** (a) If any eigenvalue is **zero**, the test is **inconclusive**: x⁴ + y⁴ and −x⁴ − y⁴ both have H = 0 at the origin, yet one is a minimum and the other a maximum. (b) The eigenvalues **classify** critical points; you **find** them by solving ∇f = 0. (c) The book's phrase that the min/max label is "the opposite of the sign" is confusing: the rule is simply positive curvature → minimum, the same as f″ > 0 on Monday.

**Analogy.** The fog test: step in every direction; all uphill → pit, all downhill → summit, mixed → mountain pass.

**Why it matters for ML.** It is how you prove a fitted model is at a true minimum, and the language (PD, PSD, indefinite) is how papers describe loss landscapes.

### 7. Optimization (pp 213–217)

**The idea.** Training is minimisation of a loss. **First-order** methods use only the gradient: **x**₁ = **x**₀ − η∇f(**x**₀). **Second-order** methods also use the Hessian. The book's physics analogy: position → velocity (1st derivative) → acceleration (2nd).

To get there, the book introduces the **Taylor series**: approximating a function near a point a from its derivatives, f(x) = Σ f⁽ᵏ⁾(a)(x − a)ᵏ/k!, with the cosine series as an example. The **linear** approximation uses f′; the **quadratic** one (Eq 8.21) adds ½f″(a)(x − a)². In many variables: f(**x**) ≈ f(**a**) + (**x** − **a**)ᵀ∇f(**a**) + ½(**x** − **a**)ᵀH(**a**)(**x** − **a**), and every term is a single number (the book walks through the shapes).

Minimising the local parabola (Eq 8.22) gives the step Δx = −f′(x)/f″(x) (Eq 8.23), iterated as xₙ₊₁ = xₙ − f′(xₙ)/f″(xₙ) (Eq 8.24), and in many variables **x**ₙ₊₁ = **x**ₙ − H⁻¹∇f(**x**ₙ). This is section 4's Newton applied to the gradient.

**Why not use it for neural networks?** The book gives two reasons. (1) Near saddles the Hessian is not positive definite, so the step can go the wrong way. (2) Cost: with k parameters, H has k² entries and solving with it costs O(k³). Doubling k makes it 8× slower, tripling it 27×. The book ends with a note that evolutionary and swarm methods have also trained deep models, and calls the success of first-order methods "a very happy accident".

**Checked numbers.** cos(x) series: with terms to x⁸ at x = 1, 0.5403025 vs cos 1 = 0.5403023 ✓. Scale: for a 7-billion-parameter model, H would have (7 × 10⁹)² = 4.9 × 10¹⁹ entries, about 196 exabytes in float32.

**One correction.** The book calls the network Hessian "symmetric and positive definite". It is symmetric, but positive definite only near a strict minimum. For neural networks it is usually indefinite, which is the book's own point (1). Also, in practice nobody inverts H: you solve H**d** = ∇f, using Cholesky when H is PD.

**Analogy.** A GPS that only knows "downhill is that way" (gradient descent) vs. one that also knows how the road curves (Newton). The second arrives in fewer turns, but the map it needs is too big to carry for a large model.

**Why it matters for ML.** It explains why we train with SGD/Adam, why scikit-learn uses L-BFGS (a cheap Hessian approximation) for logistic regression, and why curvature ideas reappear in Adam (Week 5) and in second-order research methods.

### 8. Some examples: derivative of element-wise operations (pp 217–218)

**The idea.** If **f** = **a** + **b** (element by element), output i depends only on aᵢ, so the Jacobian ∂**f**/∂**a** is the identity I (and ∂**f**/∂**b** = I). For **a** − **b**: ∂**f**/∂**b** = −I. For the element-wise product **f** = **a** ⊙ **b**: ∂**f**/∂**a** = diag(**b**) and ∂**f**/∂**b** = diag(**a**): diagonal matrices, because there is no cross-talk between positions.

**Check (ours).** **a** = (1, 2, 3), **b** = (4, 5, 6): finite differences give exactly diag(4, 5, 6) for ∂(**a** ⊙ **b**)/∂**a** ✓.

**Analogy.** Each billing counter in a shop handles only its own queue: a change at counter 2 never affects counter 5. All the off-diagonal entries are zero.

**Why it matters for ML.** Activations, dropout masks and gating (LSTMs, GLUs) are element-wise. Their Jacobians are diagonal, so backprop never builds the matrix; it multiplies element by element. That is a huge saving.

### 9. Derivative of the activation function (pp 218–220)

**The idea.** A single neuron: y = ReLU(**w**·**x** + b) (Eq 8.25). Using the chain rule with z = **w**·**x** + b: ∂z/∂**w** = **x**ᵀ (Eq 8.26), ∂z/∂b = 1, and ReLU′(z) = 0 if z ≤ 0, 1 if z > 0 (Eq 8.27). So ∂y/∂**w** = **x**ᵀ when z > 0, else **0**; ∂y/∂b = 1 when z > 0, else 0.

**Check (ours).** **w** = (0.5, −1), **x** = (2, 1), b = 0.5: z = 1 − 1 + 0.5 = 0.5 > 0, so ∂y/∂**w** = (2, 1) and ∂y/∂b = 1. With b = −0.5, z = −0.5 and both are zero ("dead" for this input).

**Note.** ReLU has no derivative at exactly z = 0. Choosing 0 there is a convention; PyTorch uses the same one.

**Analogy.** A shop's commission rule: you earn on sales above a threshold. Above it, each extra sale pays you; below it, extra effort pays nothing.

**Why it matters for ML.** This is one node of backpropagation (Week 5). It also explains "dead ReLUs": if z ≤ 0 for every input, the gradient is always zero and the neuron stops learning.

### 10. Summary (p 220)

The chapter covered derivatives involving vectors and matrices, the identities, the Jacobian and Hessian as the first and second derivatives, their use in optimisation, and the element-wise and activation derivatives that backprop needs. The general maths part of the book ends here; Chapter 9 starts on neural networks.

## Errata and outdated code

| Page (printed / PDF) | What the book says | What is correct now |
| --- | --- | --- |
| 210 / 238, Listing 8-2 | `d = (4-2*x1)*(2-x0-4*x1)+2*x0*x1` and `[[2-x0-4*x1, 2*x0], [-x1, 4-2*x0]]` | `(2+x0-4*x1)` in both places and `4-2*x1` in the bottom-right corner, matching the book's own formula on p 210. Better still: `np.linalg.solve(J, f)`. |
| 211 / 239 | Outputs: (−1, 2) → (0, 0) in about 17 steps; (1, 1) → (0, 1) | Those come from the buggy code. Corrected Newton: (−1, 2) → (2, 2) in **1** step; at (1, 1) the Jacobian is singular (det 0). Working starts: (0.3, 0.8) → (0, 1), (−0.5, −0.5) → (0, 0). |
| 207, 213 / 235, 241 | `np.linalg.eig(...)[0]` prints `array([4., 2.])` and `array([ 4.342, 1.862, -4.204])` | NumPy 2.x returns **complex** values: `array([4.+0.j, 2.+0.j])`. For a symmetric matrix (every Hessian) use `np.linalg.eigvalsh`: real, sorted ascending, `[-4.204, 1.862, 4.342]`. |
| 210 / 238 | `input("x0: ")` to read start values | Works in a terminal; in Colab, set the start values in a variable so the notebook runs top to bottom. |
| 212 / 240 | The Hessian "is a symmetric matrix" | Symmetric when the second partials are continuous (Schwarz's theorem). True for smooth losses; not guaranteed at kinks. |
| 213 / 241 | "use the Hessian to find critical points by considering its eigenvalues"; the label is "the opposite of the sign" | Eigenvalues **classify** critical points; you **find** them by solving ∇f = 0. Positive eigenvalues → minimum. With any zero eigenvalue the test is **inconclusive** (not mentioned in the book). |
| 217 / 245 | The network Hessian is "symmetric and positive definite" and is inverted by Cholesky | Symmetric, but PD only near a strict minimum; usually indefinite in neural nets. Solve H**d** = **g** rather than forming H⁻¹. |
| 218 / 246 | Element-wise product written **a** ⨂ **b** | Usual notation is **a** ⊙ **b** (Hadamard product); ⊗ normally means the Kronecker or outer product. |
| 208 / 236 | "most minima found when training deep neural networks are really saddle points" | Stronger than the research: Dauphin et al. (2014) argue saddle points far outnumber bad local minima in high dimensions and are the main cause of slow training. |

**What today's brief adds beyond the book:** convexity and its Hessian test (with the proof that least squares and logistic loss are convex), the zero-eigenvalue case, the condition number and its link to gradient-descent speed and feature scaling, and a working, corrected 2-D Newton.
