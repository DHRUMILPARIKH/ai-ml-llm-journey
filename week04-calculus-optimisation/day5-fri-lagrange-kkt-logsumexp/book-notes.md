# Book notes · Week 4 · Friday · Lagrange multipliers, KKT; log-sum-exp

**No book pages today.** This row is a **GAP** topic: neither *Math for Deep Learning* (MDL) nor *Hands-On ML* (HOML) teaches it in the assigned chapters. MDL Ch 8 ended on Thursday; Saturday's lab (gradient descent) has no reading either. Everything you need is in [README.md](README.md).

The two "Read" entries are syllabus checklists, not textbooks:

- **BITS course 3 (optimisation):** named only. Its brochure is not in your Drive, so nothing more is claimed about its content.
- **IITD Module 3, "Mathematical Foundations for Machine Learning"** (brochure PDF page 6). Explained below.

## Sections

### 1. IITD Module 3, the "Optimisation" line (brochure PDF p 6)

**What it lists.** Under Optimisation the module names, in this order: constrained and unconstrained optimisation; maxima and minima; convex and non-convex; gradient and Hessian; positive definite and semi-definite; second derivative test; steepest descent; Adam, AdaGrad, RMSProp; and KKT. The learning outcomes on PDF page 7 add "gradient descent and convex optimisation".

**Where each item lands in this plan.**

| IITD item | Covered |
| --- | --- |
| Maxima and minima | Week 4 Mon |
| Gradient | Week 4 Tue–Wed |
| Hessian, PD/PSD, second derivative test, convex vs non-convex | Week 4 Thu |
| Constrained optimisation, KKT | **Today** (README Ideas 1–3) |
| Steepest descent (gradient descent) | Week 4 Sat lab |
| Adam, AdaGrad, RMSProp | Deep learning phase (optimisers) |

**The gap it leaves.** The brochure names KKT but never mentions **Lagrange multipliers**, and KKT is built on them: the stationarity condition is "gradient of the Lagrangian = 0". So today starts from Lagrange (Idea 1) and then adds the two extra KKT conditions for inequalities (Idea 2). It also doesn't mention softmax or numerical stability anywhere; log-sum-exp is a plan addition because every classifier and language model needs it.

**Real-life analogy.** A syllabus is a shopping list, not a recipe: "KKT" on the list tells you what to buy, not how to cook it.

**Why it matters for ML.** The KKT conditions are how you read an SVM (Week 8: support vectors are the points whose multipliers are non-zero), why lasso gives exact zeros, and what every constrained solver checks before it says "optimal".

### 2. IITD Module 3, unconstrained vs constrained (same page)

**The idea.** "Unconstrained" means any **x** is allowed; set ∇f = 0 (Monday–Thursday). "Constrained" means **x** must obey rules; set the gradient of the **Lagrangian** to zero and check the KKT conditions.

**Example re-explained (ours, the brochure has none).** Minimise (x − 3)². Unconstrained: x = 3. With x ≤ 2: x = 2 with multiplier μ = 2. With x ≤ 5: x = 3 with μ = 0, the rule is slack. All three checked by `scipy.optimize.minimize(method="SLSQP")`, which returns `multipliers` ≈ 2 for the first case.

**Analogy.** Driving to the nearest petrol pump (unconstrained) vs the nearest one **on your side of the highway** (constrained).

**Why it matters for ML.** Regularisation can be read both ways: ridge "minimise loss + α‖**w**‖²" is the Lagrangian of "minimise loss subject to ‖**w**‖² ≤ t". α plays the role of the multiplier.

## Errata and outdated code

No book was read today, so there are no page errata. These are the outdated or misleading points you will meet in older tutorials on today's topic, each checked by running code (SciPy 1.18, NumPy 2.5):

| Where you'll see it | What it says | What is correct now |
| --- | --- | --- |
| Older tutorials | `from scipy.misc import logsumexp` | Removed. Use `from scipy.special import logsumexp` (also `softmax`, `log_softmax`). `scipy.misc` is now empty and deprecated. |
| Textbooks vs SciPy | Inequalities written g(**x**) ≤ 0 | `scipy.optimize.minimize` reads `{'type': 'ineq', 'fun': g}` as **g(x) ≥ 0**. A cap P ≤ 350 must be `350 - P`. With the sign flipped, today's dispatch returns P₂ = 372.4 MW, breaking the 350 MW cap, and looks cheaper. |
| Older answers online | "SLSQP doesn't give you the multipliers" | Recent SciPy returns them as `res.multipliers` (today: λ ≈ 9.348, μ ≈ 0.140). On an older SciPy, use `method='trust-constr'` and read `res.v`. |
| Many blog posts | `np.exp(z) / np.sum(np.exp(z))` as "softmax" | Overflows to nan once a logit passes ≈ 709.8 (float64) or ≈ 88.7 (float32). Subtract the max first, or call `scipy.special.softmax`. |
| Many blog posts | Cross-entropy as `-np.log(p[y])` after softmax | Gives inf when p underflows to 0. Use `-scipy.special.log_softmax(z)[y]` or PyTorch `nn.CrossEntropyLoss` on logits. |

**What today's brief adds beyond the sources:** the brochures only name topics. Today adds Lagrange multipliers (which KKT needs), the meaning of a multiplier as a price, a worked dispatch problem with a binding cap, and the log-sum-exp trick with float32/float64 overflow limits.
