# Week 4 · Friday · Lagrange multipliers, KKT; log-sum-exp stability

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week04-calculus-optimisation/day5-fri-lagrange-kkt-logsumexp/exercise.ipynb)

**Reading:** no book pages today. This is a **GAP** topic (added beyond the books). The two Read entries are syllabus checklists, explained in [book-notes.md](book-notes.md): BITS course 3 (optimisation, named only) and IITD Module 3 "Mathematical Foundations for Machine Learning", whose optimisation list ends with "KKT".
**Hands-on:** economic load dispatch of three generators with `scipy.optimize` (equal marginal cost, then a capacity cap that makes KKT kick in), and stable vs naive softmax on the sklearn digits model: [exercise.ipynb](exercise.ipynb)
**Check:** [knowledge-check.md](knowledge-check.md)

---

## Start here: words you need today

Monday–Thursday gave you: derivative, gradient, critical point (∇f = 0), Hessian, convexity. New today:

| Term | Plain meaning |
| --- | --- |
| **Objective** f | The number you want to make as small (cost, loss) or as large (profit, area) as possible. |
| **Constraint** | A rule the answer must obey. **Equality**: h(**x**) = 0 ("total output must equal demand"). **Inequality**: g(**x**) ≤ 0 ("this unit cannot exceed 350 MW"). |
| **Feasible set** | All points that obey every constraint. You may only pick answers from here. |
| **Active / binding constraint** | An inequality that holds with equality at the answer (the unit is running exactly at its cap). **Inactive / slack**: it holds with room to spare. |
| **Lagrange multiplier** λ | A "price" attached to a constraint. It equals how much the best objective value changes if you loosen the constraint by one unit. |
| **Lagrangian** L | The objective plus multiplier × constraint: L(**x**, λ) = f(**x**) + λ·h(**x**). Setting its gradient to zero gives the constrained optimum. |
| **Shadow price** | Economists' name for the multiplier: the value of one more unit of a scarce resource. |
| **KKT conditions** | Karush–Kuhn–Tucker: the four checks a point must pass to be an optimum when there are **inequality** constraints. |
| **Complementary slackness** | For each inequality, either the constraint is tight or its multiplier is zero (or both): μ·g(**x**) = 0. |
| **Marginal cost** | The cost of producing one more unit: the derivative dC/dP. |
| **Overflow** | A number too large for the float type becomes `inf` (float64 above ≈ 1.8 × 10³⁰⁸; float32 above ≈ 3.4 × 10³⁸). |
| **Underflow** | A positive number too small becomes exactly 0. |
| **Logit** | A raw score from a model before softmax turns scores into probabilities. |
| **Softmax** | softmax(**z**)ᵢ = e^{zᵢ} / Σⱼ e^{zⱼ}: turns any scores into positive numbers that add to 1. |
| **Log-sum-exp (LSE)** | LSE(**z**) = log Σⱼ e^{zⱼ}, a "smooth maximum". It is the denominator of softmax, in log form. |

## The one-line summary

To optimise **with rules**, attach a price (multiplier) to each rule and look for a point where the objective's slope is exactly balanced by the priced rules. With "≤" rules, only the rules that actually bind get a non-zero price (KKT). And when you exponentiate big numbers (softmax), shift by the maximum first, or the computer returns `nan`.

---

## Idea 1 · Lagrange multipliers: optimise on a rule

**Real life.** You have 40 m of fencing to fence all four sides of a rectangular vegetable patch. What shape gives the most area? You can't just "make x and y huge": the fence length is the rule.

**The picture.** Walk along the rule (the line 2x + 2y = 40). At the best point, the area's contour lines just touch the rule line instead of crossing it. Touching means the two gradients point the same way:

```
∇f = λ ∇h       (f = objective, h = constraint written as h(x) = 0)
equivalently   ∇L = 0  with  L(x, λ) = f(x) − λ·h(x)
```

(The sign in front of λ is a convention; it only flips the sign of λ.)

**Worked example.** Maximise f = x·y subject to h = 2x + 2y − 40 = 0.

1. L = xy − λ(2x + 2y − 40).
2. ∂L/∂x = y − 2λ = 0 → y = 2λ.
3. ∂L/∂y = x − 2λ = 0 → x = 2λ.
4. ∂L/∂λ = 0 gives back the rule: 2x + 2y = 40 → 8λ = 40 → **λ = 5**.
5. So x = y = **10 m**, area **100 m²**: a square.

**What λ = 5 means.** One extra metre of fence buys about 5 m² more area. Check: 41 m → sides 10.25 → area 105.06 m², a gain of 5.06 ≈ λ. That "price of the rule" reading is the most useful thing about multipliers.

**Why use it.** Any "best X under a fixed budget": splitting an ad budget, a portfolio that must sum to 100%, maximum-entropy distributions (probabilities must sum to 1; Week 2), PCA (maximise variance subject to ‖**w**‖ = 1 gives the eigenvector equation of Week 3), and the SVM dual in Week 8.

**Not for.** Problems where the rule is an inequality that may not bind (use KKT, Idea 2), or rules that are not smooth (integer "on/off" decisions need integer programming).

---

## Idea 2 · KKT: when the rules are "at most" / "at least"

**Real life.** A cricket team's selector wants the best batting line-up, but there is a **cap** of at most 4 overseas players. If the best XI only has 3 overseas players, the cap doesn't matter (it is slack; its price is 0). If the best XI would have 6, the cap binds and costs you something (positive price).

**The four KKT conditions** for minimise f(**x**) subject to gᵢ(**x**) ≤ 0 and hⱼ(**x**) = 0:

```
1. Stationarity:            ∇f + Σ μᵢ ∇gᵢ + Σ λⱼ ∇hⱼ = 0
2. Primal feasibility:      gᵢ(x) ≤ 0,  hⱼ(x) = 0
3. Dual feasibility:        μᵢ ≥ 0
4. Complementary slackness: μᵢ · gᵢ(x) = 0   for every i
```

Equality multipliers λⱼ can have either sign; inequality multipliers μᵢ must be ≥ 0. With only equality constraints, conditions 3 and 4 disappear and KKT is just Lagrange.

**Worked example 1 (the rule binds).** Minimise f = (x − 3)² subject to x ≤ 2, i.e. g = x − 2 ≤ 0.

1. Unconstrained best is x = 3, which breaks the rule. So guess the rule binds: x = 2.
2. Stationarity: f′ + μ g′ = 2(x − 3) + μ·1 = 0 → 2(−1) + μ = 0 → **μ = 2**.
3. μ = 2 ≥ 0 ✓ and μ·g = 2·0 = 0 ✓. All four pass: **x = 2** is optimal.
4. Meaning: relaxing the cap to x ≤ 2.1 would cut f from 1 to 0.81, about μ × 0.1 = 0.2 less. (Exact drop 0.19; μ is the first-order rate.)

**Worked example 2 (the rule is slack).** Same f, rule x ≤ 5. The free optimum x = 3 obeys it, so g = 3 − 5 = −2 < 0, and complementary slackness forces **μ = 0**. The rule is irrelevant.

**Worked example 3 (2-D).** Minimise x² + y² (distance² from the origin) with x + y ≥ 2, i.e. g = 2 − x − y ≤ 0. By symmetry x = y; the rule binds: x = y = 1. Stationarity: (2x, 2y) + μ(−1, −1) = 0 → μ = 2 ≥ 0 ✓. Answer (1, 1), f = 2.

**Why use it.** Every solver for constrained problems (`scipy.optimize`, CVXPY, Gurobi, power-system dispatch software) is, inside, searching for a KKT point. In ML: SVMs (support vectors are exactly the points with μ > 0), ridge and lasso as "minimise loss subject to ‖**w**‖ ≤ t", constrained RL and fairness constraints.

**Not for.** Non-convex problems where KKT points may be local optima or saddles (KKT is necessary, not sufficient, unless the problem is convex), and problems where a constraint qualification fails (rare in practice; ignore for now).

---

## Idea 3 · Economic load dispatch (today's hands-on)

**Real life.** A grid operator has three generators and must meet a demand D every hour at the lowest fuel cost. Each unit's hourly cost is a quadratic in its output P (cost units per hour):

```
C₁(P₁) = 561 + 7.92 P₁ + 0.001562 P₁²    150 ≤ P₁ ≤ 600 MW
C₂(P₂) = 310 + 7.85 P₂ + 0.00194  P₂²    100 ≤ P₂ ≤ 400 MW
C₃(P₃) =  78 + 7.97 P₃ + 0.00482  P₃²     50 ≤ P₃ ≤ 200 MW
```

(This three-unit set-up is a classic example used in power-systems courses.)

**Lagrange gives the "equal marginal cost" rule.** Minimise ΣCᵢ subject to ΣPᵢ = D. Stationarity: dCᵢ/dPᵢ = bᵢ + 2cᵢPᵢ = λ for every unit. In words: **run every unit until one more MW costs the same everywhere**. If one unit were cheaper at the margin, you'd shift load to it.

Solve: Pᵢ = (λ − bᵢ)/(2cᵢ); add them and set equal to D:

```
λ = (D + Σ bᵢ/(2cᵢ)) / Σ 1/(2cᵢ)
```

**Worked numbers, D = 850 MW.**

1. 1/(2cᵢ): 320.10, 257.73, 103.73 → sum 681.57.
2. bᵢ/(2cᵢ): 2535.2, 2023.2, 826.8 → sum 5385.2.
3. λ = (850 + 5385.2)/681.57 = **9.148** per MWh.
4. P₁ = (9.148 − 7.92)/0.003124 = **393.2**, P₂ = (9.148 − 7.85)/0.00388 = **334.6**, P₃ = (9.148 − 7.97)/0.00964 = **122.2** MW. Sum 850 ✓, all inside limits ✓.
5. Total cost **8194.4** per hour. `scipy.optimize.minimize(method="SLSQP")` gives the same to 3 decimals.

**Now a capacity cap (KKT).** Unit 2 is derated for maintenance to **350 MW**.

- Unit 2 hits 350 MW when λ = 7.85 + 2(0.00194)(350) = 9.208. At that λ, the other units give 412.3 + 128.4, so the cap starts to bind for **D above ≈ 890.7 MW**.
- At **D = 950**: P₂ = 350 is fixed; units 1 and 3 share the remaining 600 MW at equal marginal cost: **λ = 9.348**, P₁ = **457.1**, P₃ = **142.9**, cost **9118.1** per hour.
- Unit 2's marginal cost at the cap is 9.208 < λ. The gap is its KKT multiplier: **μ₂ = 9.348 − 9.208 = 0.140**. It says each extra MW of capacity on unit 2 would save about 0.14 per hour (re-solving with a 351 MW cap saves 0.137).
- At D = 850 the cap is slack and μ₂ = 0: complementary slackness, live.

**Why use it.** This is literally how grids price electricity: λ is the system marginal price; μ on a line or unit limit is a congestion price. The same "equalise the marginal value" logic splits a compute budget across experiments or a marketing budget across channels.

**Not for.** Units that can be switched off (that's "unit commitment", an integer problem), or costs that aren't smooth/convex (valve-point effects): then you need a global or integer solver.

---

## Idea 4 · Log-sum-exp: computing softmax without blowing up

**Real life.** Your phone calculator shows "Error" for 10⁴⁰⁰. A computer's float has a ceiling too: **e^{709.78}** is the largest float64 exponential; float32 tops out at **e^{88.72}**. Language models produce logits in the tens to hundreds, and in float16/bfloat16 training the ceiling is far lower.

**The trick.** Softmax doesn't change if you subtract the same number from every score:

```
e^{zᵢ − m} / Σ e^{zⱼ − m}  =  (e^{zᵢ}/e^{m}) / (Σ e^{zⱼ}/e^{m})  =  softmax(z)ᵢ
```

Pick m = max(**z**). Now the largest exponent is e⁰ = 1 (no overflow), and at least one term in the sum is 1 (no 0/0).

```
LSE(z) = m + log Σ e^{zⱼ − m}
log softmax(z)ᵢ = zᵢ − LSE(z)
```

**Worked example, small numbers.** **z** = (3, 1, −2).
e³ = 20.086, e¹ = 2.718, e⁻² = 0.135 → sum 22.939.
softmax = (0.8756, 0.1185, 0.0059). LSE = ln 22.939 = **3.1328** (≈ max 3, plus a little: a "soft max").

**Worked example, big numbers.** **z** = (1000, 1001, 1002).
Naive: e¹⁰⁰⁰ = inf → inf/inf = **nan** for every entry.
Stable: subtract 1002 → (−2, −1, 0) → e^… = (0.1353, 0.3679, 1) → sum 1.5032 → softmax = **(0.0900, 0.2447, 0.6652)**; LSE = 1002 + ln 1.5032 = **1002.4076**.
Same story with (−1000, −1001, −1002): naive gives 0/0 = nan; stable gives the same probabilities.

**Cross-entropy.** Never compute −log(softmax(**z**)[y]) in two steps. If the true class's probability underflows to 0, log 0 = −inf and the loss becomes inf. Compute log_softmax directly: −(z_y − LSE(**z**)). This is why PyTorch's `nn.CrossEntropyLoss` takes **logits**, not probabilities.

**Why use it.** Every classifier's softmax output, every language model's next-token distribution, attention weights in transformers, log-likelihoods in HMMs and mixture models (Week 7 EM), and the "smooth max" in some RL methods.

**Not for.** Nothing to avoid: always use the stable form. Just remember the library already does it (`scipy.special.softmax`, `scipy.special.logsumexp`, `torch.logsumexp`, `torch.log_softmax`); write it yourself only to understand it.

---

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| Best value under a rule that must hold exactly? | Lagrange multipliers (∇f = λ∇h) | "Exactly 40 m of fence", "output = demand" |
| Rules of the form "at most / at least"? | KKT conditions; a solver like SLSQP or trust-constr | "Unit capped at 350 MW", "no more than 4 overseas players" |
| Worth paying to loosen a rule? | Read the multiplier (shadow price) | "What is 1 more MW of capacity worth?" |
| Exponentials of large or very negative scores? | Subtract the max (log-sum-exp) | Calculator "Error" on huge powers |
| Loss from probabilities? | log_softmax / cross-entropy on logits | Never take log of a number that might be 0 |

## Common mistakes

1. **Wrong inequality sign in SciPy.** In `scipy.optimize.minimize`, `{'type': 'ineq', 'fun': g}` means **g(x) ≥ 0**, the opposite of the textbook g ≤ 0. A cap P₂ ≤ 350 is `lambda P: 350 - P[1]`. Writing `P[1] - 350` forces P₂ ≥ 350.
2. **Forgetting that λ can be negative for equalities** but μ ≥ 0 for inequalities.
3. **Using only stationarity.** A stationary point that breaks a constraint, or has μ < 0, is not the answer. Check all four KKT conditions.
4. **Assuming KKT = global optimum.** Only for convex problems (convex f and gᵢ, linear hⱼ). Thursday's Hessian test tells you whether f is convex.
5. **Naive softmax.** `np.exp(z) / np.exp(z).sum()` gives nan for big logits, especially in float32.
6. **`np.log(softmax(z))`.** Use `scipy.special.log_softmax` or `torch.log_softmax`.
7. **Old imports.** `scipy.misc.logsumexp` no longer exists; use `scipy.special.logsumexp`.

## Free references

- Goodfellow, Bengio, Courville, *Deep Learning*, Ch 4: §4.1 "Overflow and Underflow" (softmax stabilisation) and §4.4 "Constrained Optimization" (KKT): https://www.deeplearningbook.org/contents/numerical.html
- S. Boyd and L. Vandenberghe, *Convex Optimization*, Ch 5 "Duality" (Lagrangian, KKT; free PDF): https://web.stanford.edu/~boyd/cvxbook/
- Wikipedia, "Lagrange multiplier": https://en.wikipedia.org/wiki/Lagrange_multiplier
- Wikipedia, "Karush–Kuhn–Tucker conditions": https://en.wikipedia.org/wiki/Karush%E2%80%93Kuhn%E2%80%93Tucker_conditions
- Wikipedia, "LogSumExp": https://en.wikipedia.org/wiki/LogSumExp
- SciPy docs, `scipy.optimize.minimize` (constraints, SLSQP, trust-constr): https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html
