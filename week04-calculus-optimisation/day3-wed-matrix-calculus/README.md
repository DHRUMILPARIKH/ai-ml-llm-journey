# Week 4 · Wednesday · Matrix calculus: formulas and identities

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week04-calculus-optimisation/day3-wed-matrix-calculus/exercise.ipynb)

**Reading:** Kneusel, *Math for Deep Learning*, Ch 8, printed pp 194–205 (PDF viewer pp 222–233), explained in [book-notes.md](book-notes.md).
**Hands-on:** derive the gradients of ‖Xw − y‖² (CCPP) and of the logistic loss (breast cancer) in matrix form, then verify them: [exercise.ipynb](exercise.ipynb)
**Check:** [knowledge-check.md](knowledge-check.md)

---

## Start here: words you need today

Monday covered derivatives; Tuesday covered partial derivatives, the gradient and the chain rule with several routes. Week 3 covered vectors, matrices, transpose, dot products and the normal equations. New today:

| Term | Plain meaning |
| --- | --- |
| **Vector-valued function** **f**(**x**) | A machine that returns a list of numbers, not one. Example: a GPS that returns (latitude, longitude, height). |
| **Matrix calculus** | Bookkeeping that writes all the partial derivatives of such functions as vectors and matrices, so you can work with them using matrix algebra instead of one partial at a time. |
| **Layout** (numerator / denominator) | The convention for arranging those partials. Numerator layout: one row per output. Denominator layout: one row per input. Each is the transpose of the other. |
| **Tangent vector** | The derivative of a vector function of one number: the "velocity" of each output. |
| **Jacobian** J | The derivative of a vector function of a vector: a table with one row per output and one column per input. Entry (i, j) = ∂fᵢ/∂xⱼ. |
| **Gradient matrix** | The derivative of a single number with respect to a whole matrix: one partial per matrix entry. |
| **Quadratic form** **x**ᵀA**x** | A number built from a vector and a square matrix: Σᵢ Σⱼ Aᵢⱼ xᵢ xⱼ. Portfolio risk and the least-squares loss are both quadratic forms. |
| **Residual** **r** = X**w** − **y** | The vector of prediction errors, one per row of data. |
| **Logistic (log) loss** | The cross-entropy of Week 1, for 0/1 labels: −Σ [y log p + (1 − y) log(1 − p)], where p = σ(z) is the predicted probability. |
| **Shape check** | Writing the size of every factor (e.g. 1 × n times n × m) to confirm a formula can even be multiplied. Catches most matrix-calculus mistakes. |

## The one-line summary

Matrix calculus is Tuesday's chain rule, written with matrices so that all partials are computed at once. **Every result below can be checked by finite differences, and every formula must pass a shape check.**

## Idea 1 · What shape is the answer? (the layout rule)

**Real life.** A school report card: rows = students, columns = subjects. If you ask "how does each student's total change if a subject's marks are scaled?", the answer is another table, and you must decide whether it is students × subjects or subjects × students. Matrix calculus has the same choice.

**Rule (numerator layout, the book's).** If **f** has n outputs and **x** has m inputs, ∂**f**/∂**x** is **n × m**: one row per output.

| Function | Derivative | Shape (numerator) | Shape in PyTorch / NumPy code |
| --- | --- | --- | --- |
| scalar of scalar | f′(x) | 1 × 1 | scalar |
| vector of scalar | ∂**f**/∂x | n × 1 column | (n,) |
| scalar of vector | ∂f/∂**x** | 1 × m row; ∇f is its transpose | (m,), same as **x** |
| vector of vector | J = ∂**f**/∂**x** | n × m | (n, m) via `torch.autograd.functional.jacobian` |
| scalar of matrix | ∂f/∂**X** | m × n for an n × m **X** | (n, m), same as **X** |

**Worked calculation.** f(**x**) = x₀² + 3x₀x₁ at **x** = (2, 1):
1. ∂f/∂x₀ = 2x₀ + 3x₁ = 4 + 3 = 7.
2. ∂f/∂x₁ = 3x₀ = 6.
3. Numerator layout: [7 6] (a row). Gradient: ∇f = (7, 6)ᵀ (a column). In code: `array([7., 6.])`, same shape as x.

**Why use it.** Shapes are your free error-detector. If the shapes don't multiply, the formula is wrong.

**Not for.** Don't argue about layout when the answer is a single number; only the arrangement changes, never the values.

## Idea 2 · Linear functions: ∂(**a**ᵀ**x**)/∂**x** = **a**ᵀ and ∂(A**x**)/∂**x** = A

**Real life.** A shopping bill: prices **a** = (₹40, ₹25, ₹10) for rice (kg), oil (packet), soap (bar); quantities **x** = (2, 3, 5).

**Equation.** bill = **a**ᵀ**x** = Σ aᵢxᵢ. Each partial ∂bill/∂xᵢ = aᵢ, so the derivative is **a**ᵀ.

**Worked calculation.**
1. bill = 40·2 + 25·3 + 10·5 = 80 + 75 + 50 = ₹205.
2. One more kg of rice → ₹245: the change is 40 = a₀. Same for the others.
3. Derivative = (40, 25, 10): the prices. The quantities don't appear, because the bill is linear in them.

**Vector version.** A tea stall turns ingredients **x** = (milk, tea leaves, sugar) into outputs **f** = A**x** with A = [[2, 1, 0], [1, 0, 3]]. At **x** = (2, 3, 5): **f** = (2·2 + 1·3, 1·2 + 3·5) = (7, 17). The Jacobian is ∂**f**/∂**x** = A: row i says how output i responds to each input. Finite differences return A exactly.

**Why use it.** A linear model's prediction ŷ = **w**ᵀ**x** has derivative **x**ᵀ w.r.t. **w**; a dense layer **z** = W**x** has Jacobian W w.r.t. **x**. These two facts are half of backprop.

**Not for.** Anything with a nonlinearity (sigmoid, ReLU, squares). Then the derivative depends on where you are, and you need the chain rule (Idea 4).

## Idea 3 · Quadratic forms: ∂(**x**ᵀA**x**)/∂**x** = **x**ᵀ(A + Aᵀ)

**Real life.** Portfolio risk. You put x₀ = ₹1 lakh into fund A and x₁ = ₹2 lakh into fund B. With covariance matrix Σ = [[2, 1], [1, 3]] (variance units), the portfolio's variance is **x**ᵀΣ**x**. "If I add a little more to fund B, how much more risk?" That's this gradient.

**Equation.** f = **x**ᵀA**x** = Σᵢ Σⱼ Aᵢⱼxᵢxⱼ. Gradient ∇f = (A + Aᵀ)**x**, which is 2A**x** when A is symmetric (like every covariance matrix and like XᵀX).

**Worked calculation (symmetric).** A = [[2, 1], [1, 3]], **x** = (1, 2):
1. Expand: f = 2x₀² + 2x₀x₁ + 3x₁² (the two off-diagonal 1s give 2x₀x₁).
2. f = 2 + 4 + 12 = 18.
3. ∂f/∂x₀ = 4x₀ + 2x₁ = 8; ∂f/∂x₁ = 2x₀ + 6x₁ = 14.
4. Matrix formula: 2A**x** = 2·(2 + 2, 1 + 6) = 2·(4, 7) = (8, 14) ✓.

**Worked calculation (not symmetric).** B = [[1, 2], [0, 3]], same **x**: f = x₀² + 2x₀x₁ + 3x₁² = 1 + 4 + 12 = 17. Correct gradient (B + Bᵀ)**x** = [[2, 2], [2, 6]]·(1, 2) = (6, 14). The tempting 2B**x** = (10, 12) is **wrong**: finite differences give (6, 14).

**Why use it.** The least-squares loss, ridge penalty λ‖**w**‖² (= λ**w**ᵀI**w**, gradient 2λ**w**), Mahalanobis distance and portfolio risk are all quadratic forms. Thursday's Hessian of a quadratic form is A + Aᵀ.

**Not for.** Don't use 2A**x** unless you know A is symmetric.

## Idea 4 · The chain rule with matrices → the least-squares gradient

**Real life.** A delivery app predicts trip time from distance. Three trips: 1, 2, 3 km took 10, 20, 20 minutes. Measure time in tens of minutes: **y** = (1, 2, 2). Model: time ≈ w₀ + w₁·km, so X = [[1, 1], [1, 2], [1, 3]] (a column of ones for the intercept).

**Equation.** L(**w**) = ‖X**w** − **y**‖² = **r**ᵀ**r** with **r** = X**w** − **y**.
- ∂L/∂**r** = 2**r**ᵀ (Idea 3 with A = I), shape 1 × 3.
- ∂**r**/∂**w** = X (Idea 2), shape 3 × 2.
- Chain rule: ∂L/∂**w** = 2**r**ᵀX, shape (1 × 3)(3 × 2) = 1 × 2 ✓.
- Gradient (a column, as in code): **∇L = 2Xᵀ(X**w** − **y**)**. Divide by n for the MSE: (2/n)Xᵀ(X**w** − **y**), Tuesday's formula.

**Worked calculation** at **w** = (0, 1) ("time = 1 per km"):
1. Predictions X**w** = (1, 2, 3).
2. Residuals **r** = (1, 2, 3) − (1, 2, 2) = (0, 0, 1). L = 0 + 0 + 1 = 1.
3. Xᵀ**r** = (1·0 + 1·0 + 1·1, 1·0 + 2·0 + 3·1) = (1, 3). Gradient = 2·(1, 3) = (2, 6).
4. Both positive, so lower both weights. Finite differences give (2, 6) ✓.
5. Set ∇L = 0: XᵀX**w** = Xᵀ**y**, the normal equations from Week 3. XᵀX = [[3, 6], [6, 14]], Xᵀ**y** = (5, 11). Solving: **w*** = (2/3, 1/2), L* = 1/6. "About 6.7 minutes fixed + 5 minutes per km."

**Why use it.** This is the gradient that Saturday's gradient-descent lab runs thousands of times. It also proves the closed form: least squares is "gradient = 0".

**When to use it (linear regression).** A number to predict from features with a roughly straight-line relationship (power output from temperature, price from area). Simpler or different is better when the relationship is clearly curved or has thresholds (try a tree model) or when there are more features than rows (use ridge or lasso).

**Not for.** Losses that are not sums of squares (absolute error, log loss): the "2Xᵀr" shortcut only holds for squared error.

## Idea 5 · The logistic-loss gradient: ∇L = Xᵀ(σ(X**w**) − **y**)

**Real life.** A spam filter. Each email has features (a 1 for the intercept, number of "free"/"win" words). The model outputs p = σ(z), z = **x**ᵀ**w**, the probability of spam. The label y is 1 for spam, 0 for not spam.

**Equation.** L(**w**) = −Σᵢ [yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ)], **p** = σ(X**w**).
- Per email, with z = **x**ᵀ**w**: L = log(1 + eᶻ) − yz, so dL/dz = σ(z) − y = p − y. (The sigmoid's derivative σ(1 − σ) cancels neatly. This is why log loss and sigmoid are paired.)
- ∂**z**/∂**w** = X.
- Chain rule: **∇L = Xᵀ(**p** − **y**)**; for the mean loss divide by n.
- In words: "prediction error, weighted by each feature, summed". The same shape as least squares, without the 2.

**Worked calculation.** Two emails: X = [[1, 2], [1, −1]] (email 1 has 2 spammy words; email 2 has a feature value −1 after centring), **y** = (1, 0), **w** = (0, 0.5).
1. **z** = X**w** = (0 + 1, 0 − 0.5) = (1, −0.5).
2. **p** = σ(**z**) = (1/(1 + e⁻¹), 1/(1 + e^0.5)) = (0.7311, 0.3775).
3. **p** − **y** = (−0.2689, 0.3775): email 1 is under-predicted, email 2 over-predicted.
4. Loss = −log 0.7311 − log(1 − 0.3775) = 0.3133 + 0.4741 = 0.7873.
5. ∇L = Xᵀ(**p** − **y**) = (−0.2689 + 0.3775, 2·(−0.2689) + (−1)·0.3775) = (0.1086, −0.9154).
6. Reading it: the second weight's partial is negative, so **increase** w₁ (count spammy words more heavily). Finite differences agree to 1e−10.

**Why use it.** Logistic regression, and the last layer of every binary classifier network, uses exactly this gradient.

**When to use it (logistic regression).** A yes/no outcome where you want a calibrated probability and readable weights (default risk, churn, a medical test). A different tool is better when the boundary is strongly nonlinear (gradient-boosted trees) or when the classes are perfectly separable and you don't regularise (the weights grow without limit).

**Not for.** Labels that are not 0/1 (use softmax cross-entropy for several classes, MSE for numbers).

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| What shape should my derivative be? | Layout rule: rows = outputs, columns = inputs | Report card: students × subjects or the other way? |
| Derivative of a weighted sum **a**ᵀ**x**? | **a**ᵀ (the weights themselves) | Shopping bill: the change per item is its price |
| Derivative of a linear map A**x**? | Jacobian = A | Tea-stall recipe table |
| Derivative of **x**ᵀA**x**? | (A + Aᵀ)**x**; 2A**x** if A is symmetric | Portfolio risk |
| A function inside a function? | Chain rule: multiply Jacobians, check shapes | Factory line: materials → parts → goods |
| Squared-error loss on data? | 2Xᵀ(X**w** − **y**) | Delivery-time model |
| Log loss on 0/1 labels? | Xᵀ(σ(X**w**) − **y**) | Spam filter |
| Is my gradient right? | Central differences, relative error < 1e−6 | Weighing scale calibrated with a known weight |

## Common mistakes

1. **Mixing layouts.** Using a paper's row-vector gradient in code that expects w's shape. Fix: in code, `grad.shape == w.shape`, always.
2. **2A**x** for a non-symmetric A.** Use (A + Aᵀ)**x**.
3. **Forgetting the transpose.** `X @ r` instead of `X.T @ r`. With X of shape n × d this raises a shape error, which is good. With a square X (n = d) it runs silently and gives nonsense.
4. **Dropping the mean.** ∇ of the sum is n times ∇ of the mean. Mixing them changes your learning rate by a factor of n.
5. **Looping over rows.** A Python loop over examples gives the same gradient as Xᵀ(**p** − **y**) but is far slower on real data sizes.
6. **Wrong label meaning.** In scikit-learn's breast-cancer data, **1 = benign** and 0 = malignant. Read `target_names` before you interpret a sign.

## Free references

- T. Parr and J. Howard, *The Matrix Calculus You Need For Deep Learning*: https://explained.ai/matrix-calculus/
- Wikipedia, "Matrix calculus" (has a layout comparison table): https://en.wikipedia.org/wiki/Matrix_calculus
- K. B. Petersen and M. S. Pedersen, *The Matrix Cookbook* (identity look-up; check its layout before copying a result): https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf
