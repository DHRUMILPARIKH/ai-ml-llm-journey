# Book notes · Week 4 · Wednesday · Matrix calculus: formulas and identities

You don't need to open the book. Each section is explained below in plain words, in the book's order. Every derivative was re-checked with SymPy and every number in Python (NumPy 2.5, SciPy 1.18, scikit-learn 1.9, SymPy 1.14).

**Kneusel, *Math for Deep Learning*, Ch 8 "Matrix Calculus", printed pp 194–205 (PDF viewer pp 222–233).** For this book, PDF page = printed page + 28. The chapter opens on p 193 (a one-page overview: definitions → identities → Jacobian and Hessian → examples). Today stops at the first page of "Jacobians and Hessians"; Thursday picks up at Table 8-2 on p 206. There is no code in today's pages.

## Sections

### 1. The formulas: Table 8-1 and the two layouts (p 194)

**The idea.** Monday's derivative takes a number and gives a number. Matrix calculus asks the same question ("how does the output change when the input changes?") when the input or the output, or both, is a vector or a matrix. The book's Table 8-1 is a 3 × 3 grid: the **columns** are what the function returns (scalar f, vector **f**, matrix **F**), the **rows** are what you differentiate with respect to (scalar x, vector **x**, matrix **X**). Six cells are used:

| Differentiate w.r.t. ↓ / function returns → | scalar | vector | matrix |
| --- | --- | --- | --- |
| scalar x | ∂f/∂x (Monday) | ∂**f**/∂x, tangent vector | ∂**F**/∂x, tangent matrix |
| vector **x** | ∂f/∂**x**, gradient | ∂**f**/∂**x**, Jacobian | — |
| matrix **X** | ∂f/∂**X**, gradient matrix | — | — |

Bold letters mean vectors or matrices; plain letters mean single numbers. Keep that in mind, because the whole chapter depends on it.

The book then warns that there are **two conventions** for arranging the answer: **numerator layout** (the answer is laid out like the output, with the input transposed) and **denominator layout** (laid out like the input). They are transposes of each other. The book uses numerator layout throughout.

**Analogy.** Two shops write the same bill: one lists items in rows, the other in columns. Same numbers, different arrangement. You only get into trouble if you mix the two halfway through the sum.

**Why it matters for ML.** When you read a paper, the first thing to work out is which layout it uses. PyTorch, JAX and NumPy code always store a gradient **in the same shape as the thing it is a gradient of** (`w.grad.shape == w.shape`). That is the denominator layout for a scalar loss. So the book's row vectors become columns in code.

### 2. A vector function by a scalar argument (pp 194–196)

**The idea.** A function that takes one number and gives back a list of numbers: f: ℝ → ℝⁿ. The book's example is a spiral in 3-D, **f**(t) = (t cos t, t sin t, t). As t grows, the point traces a coil. Its derivative is just "differentiate each entry", stacked as a **column**. It is called the **tangent vector**: the velocity of the point along the curve.

**The book's example, checked.** **f**(x) = (2x² − 3x + 2, x³ − 3) → ∂**f**/∂x = (4x − 3, 3x²) ✓ (SymPy). For the spiral (not worked in the book): ∂**f**/∂t = (cos t − t sin t, sin t + t cos t, 1); at t = π this is (−1, −π, 1).

**Analogy.** A delivery drone's position (east, north, height) as a function of time. The tangent vector is its velocity in each direction.

**Why it matters for ML.** Less common in ML than the next two cells, but it appears when one number (a learning rate, a time step) drives a whole vector, for example a parameter path during training.

### 3. A scalar function by a vector argument (pp 196–197)

**The idea.** One number out, many numbers in: f: ℝᵐ → ℝ. This is Tuesday's gradient. In numerator layout the derivative ∂f/∂**x** is a **row** vector, so the book writes the gradient as its transpose: ∇f(**x**) = (∂f/∂**x**)ᵀ, a column.

**Example (ours).** f(**x**) = x₀² + 3x₀x₁ at (2, 1): ∂f/∂**x** = [2x₀ + 3x₁, 3x₀] = [7, 6] (a row); ∇f = (7, 6)ᵀ (a column).

**Analogy.** Your exam total depends on hours put into each of five subjects. The gradient says which subject's extra hour lifts the total most.

**Why it matters for ML.** Every loss is this kind of function: millions of weights in, one number out. Training is "follow −∇L".

### 4. A vector function by a vector (p 197)

**The idea.** Many in, many out: **f**: ℝᵐ → ℝⁿ. The derivative is an **n × m matrix**: one row per output, one column per input. Entry (i, j) is ∂fᵢ/∂xⱼ, "how much output i moves when input j moves". Each row is the transposed gradient of one output (the book's Eq 8.3). The book promises this matrix is special; on p 205 it is named the **Jacobian**.

**Example (ours).** **f**(**x**) = A**x** with A = [[2, 1, 0], [1, 0, 3]]. Its Jacobian is A itself. At **x** = (2, 3, 5), **f** = (7, 17); finite differences give back exactly A.

**Analogy.** A tea stall uses milk, tea leaves and sugar (inputs) to make chai and coffee (outputs). The Jacobian is the "recipe table": how much each drink's output changes per extra unit of each ingredient.

**Why it matters for ML.** Each layer of a neural network is a vector-to-vector function. Backpropagation (Week 5) is "multiply the layers' Jacobians together".

### 5. A matrix function by a scalar (p 198)

**The idea.** One number in, a whole table out: **F**: ℝ → ℝⁿˣᵐ. Differentiate each entry; the answer has the same shape as **F**. The book calls it the **tangent matrix**.

**Analogy.** A city's traffic table (from-zone × to-zone trip counts) as a function of the hour. The tangent matrix is how fast each cell of the table is changing at that hour.

**Why it matters for ML.** Rare in everyday ML; included for completeness.

### 6. A scalar function by a matrix (pp 198–199)

**The idea.** A whole matrix in, one number out: f: ℝⁿˣᵐ → ℝ. The derivative is one partial per entry, so it is again a matrix. In numerator layout it is arranged like **X**ᵀ (m × n), not like **X**. The book explains why: to stay consistent with the row-vector rule of Section 3. It calls this the **gradient matrix** (Eq 8.4).

**Analogy.** A shop's monthly profit depends on a whole price list (rows = products, columns = branches). The gradient matrix tells you, for each product in each branch, how profit reacts to a ₹1 change.

**Why it matters for ML.** A layer's weights are a matrix W, and the loss is a scalar. So ∂L/∂W is exactly this case. **In code, `W.grad` has W's shape**, which is the transpose of the book's arrangement (see Section 10 for a worked case where the two look different).

### 7. Identities: a scalar function by a vector (pp 199–201)

**The idea.** The rules from Monday carry over, with the outputs now row vectors:

- constant multiple (8.5): ∂(af)/∂**x** = a ∂f/∂**x**
- sum (8.6): ∂(f + g)/∂**x** = ∂f/∂**x** + ∂g/∂**x**
- product (8.7): ∂(fg)/∂**x** = f ∂g/∂**x** + g ∂f/∂**x**
- chain (8.8): if g(**x**) is a scalar and f(g) is a scalar function, ∂f/∂**x** = (df/dg) ∂g/∂**x**, a number times a row
- dot with a constant (8.9): ∂(**a**ᵀ**x**)/∂**x** = **a**ᵀ
- dot with a vector function (8.10): ∂(**a**ᵀ**f**)/∂**x** = **a**ᵀ ∂**f**/∂**x**, a (1 × n)(n × m) = 1 × m row
- dot of two vector functions (8.11): ∂(**f**ᵀ**g**)/∂**x** = **f**ᵀ ∂**g**/∂**x** + **g**ᵀ ∂**f**/∂**x**

**The book's example, checked.** **x** = (x₀, x₁, x₂), g = x₀ + x₁x₂, f = g². Chain rule: (2g)·[1, x₂, x₁] = [2x₀ + 2x₁x₂, 2x₀x₂ + 2x₁x₂², 2x₀x₁ + 2x₁²x₂]. Substituting first and differentiating directly gives the same ✓ (SymPy, difference 0). Numbers to make it concrete: at **x** = (1, 2, 3), g = 7, f = 49, ∂f/∂**x** = [14, 42, 28] (finite differences agree). Eq 8.10 and 8.11 were also checked symbolically on test functions ✓.

**Analogy for 8.9.** A shopping bill is **a**ᵀ**x**: prices **a** = (₹40, ₹25, ₹10) times quantities **x** = (2, 3, 5) = ₹205. "How does the bill change per extra item?" The prices themselves, (40, 25, 10). That is the whole identity.

**Why it matters for ML.** 8.9 is the derivative of a linear model's output w.r.t. its weights. 8.11 with **f** = **g** = **r** gives ∂(**r**ᵀ**r**) = 2**r**ᵀ ∂**r**/∂**x**, the heart of today's least-squares gradient.

### 8. Identities: a vector function by a scalar (p 202)

**The idea.** Same rules for tangent vectors: ∂(a**f**)/∂x = a ∂**f**/∂x; ∂(A**f**)/∂x = A ∂**f**/∂x (a matrix can multiply on the left because the derivative is a column); sum rule; chain rule (8.12): ∂**f**(**g**(x))/∂x = (∂**f**/∂**g**)(∂**g**/∂x), a Jacobian times a column = a column. Two more: the derivative of a dot product **f**ᵀ**g** of two vector functions of x is **f**ᵀ ∂**g**/∂x + **g**ᵀ ∂**f**/∂x. And when a scalar f depends on a vector **g**(x), df/dx = (∂f/∂**g**)(∂**g**/∂x), a row times a column = one number.

**Analogy.** Fuel cost per hour = (price per litre for each fuel type) · (litres per hour of each). If time drives both, the product rule gives two terms: prices changing and consumption changing.

**Why it matters for ML.** The "row × column" pattern is the chain rule you will write inside every backward pass.

### 9. Identities: a vector function by a vector (p 203)

**The idea.** For Jacobians: ∂(a**f**)/∂**x** = a ∂**f**/∂**x**; ∂(A**f**)/∂**x** = A ∂**f**/∂**x**; sum rule; and the **chain rule is a matrix product**: ∂**f**(**g**(**x**))/∂**x** = (∂**f**/∂**g**)(∂**g**/∂**x**).

**Example (ours).** **g**(**x**) = A**x** (Jacobian A, 2 × 3) and **f**(**g**) = (g₀², g₀g₁) (Jacobian [[2g₀, 0], [g₁, g₀]], 2 × 2). The chain rule gives a 2 × 2 times 2 × 3 = 2 × 3 matrix, one row per final output and one column per original input. The shapes "line up" exactly as matrix multiplication needs, which is a free sanity check.

**Analogy.** Factory line: raw materials → parts (Jacobian 1) → finished goods (Jacobian 2). Effect of raw materials on finished goods = Jacobian 2 × Jacobian 1.

**Why it matters for ML.** A network is layer after layer of vector-to-vector functions. This identity, applied right to left, is backpropagation.

### 10. Identities: a scalar function by a matrix (pp 203–204)

**The idea.** Sum and product rules as usual. The chain rule is given only for the simple case of a scalar g(**X**) inside a scalar f(g): ∂f/∂**X** = (df/dg) ∂g/∂**X**. (If the inside function returns a vector or matrix, the chain rule needs objects with more than two indices; the book doesn't go there, and you won't need it.)

**The book's example, checked.** **X** = [[x₀, x₁], [x₂, x₃]], g(**X**) = x₀x₃ + x₁x₂, f(g) = ½g². Then df/dg = g, and in numerator layout ∂g/∂**X** = [[∂g/∂x₀, ∂g/∂x₂], [∂g/∂x₁, ∂g/∂x₃]] = [[x₃, x₁], [x₂, x₀]]. So ∂f/∂**X** = g·[[x₃, x₁], [x₂, x₀]] ✓ (SymPy, difference 0). Direct substitution gives the same.

**With numbers (ours).** **X** = [[1, 2], [3, 4]]: g = 1·4 + 2·3 = 10, f = 50. Book's numerator layout: [[40, 20], [30, 10]]. The gradient **shaped like X** (what NumPy finite differences, or PyTorch's `X.grad`, would give): [[40, 30], [20, 10]], the transpose. Same eight numbers in total, different seats. The book doesn't show this side by side, and it is the single most common source of confusion.

**Analogy.** Two seating charts for the same wedding: one by table, one by family. Every guest is there; just don't hand the caterer the wrong chart.

**Why it matters for ML.** ∂L/∂W for a weight matrix W. When you write the gradient by hand and compare with an autograd library, transpose if needed so the shapes agree.

### 11. Jacobians and Hessians, first page (p 205)

**The idea.** The vector-by-vector derivative from Section 4 gets its name: the **Jacobian** J (Eq 8.14), sometimes written J_**x** to say which variable. Viewed row by row, it is a stack of transposed gradients, one per output. The chapter's key line: the Jacobian generalises the first derivative, and the **Hessian** (Thursday) generalises the second derivative. Like the gradient for one output, the Jacobian describes how the whole output vector responds to a small move of the input near a point.

**Analogy.** A car's dashboard for a small turn of the steering wheel and pedal: how speed, heading and fuel rate each change. One row per gauge, one column per control.

**Why it matters for ML.** Jacobians appear in backpropagation, in Newton's method for systems (Thursday) and in sensitivity analysis ("which input pixel moves this class score?").

## Errata and outdated points

There is no code in today's pages, so nothing to update for library versions. All formulas checked symbolically were correct. The points below are notation slips and places where the text can mislead a beginner.

| Page | What the book says | What is correct / clearer |
| --- | --- | --- |
| 195 | Introduces **f**: ℝ → ℝᵐ ("m is the number of elements"), then on p 196 writes the same column as f₀ … f_{n−1} "for **f** with n elements" | The same vector is given m elements and then n. Pick one; the book settles on n outputs and m inputs from p 197 onward (**f**: ℝᵐ → ℝⁿ). |
| 195 | The spiral is written with unit vectors x̂, ŷ, ẑ while the function argument is also called x (then t) | The x in x̂ is a direction, not the argument. Read Eq 8.1 as **f**(t) = (t cos t, t sin t, t). |
| 202 | "The second derivative concerns the composition of f(**g**) and **g**(x)…" | Means "the second of the two derivatives", **not** a second-order derivative. Also note the result is a scalar, even though it sits in the vector-by-scalar section. |
| 203 | "However, the chain rule is different" (for scalar-by-matrix) | The form is the same, (df/dg)(∂g/∂**X**). What differs is the restriction: the book only allows a *scalar* inner function g(**X**). |
| 194–199 | Uses numerator layout only | Correct as stated, but autograd libraries (PyTorch, JAX) store ∂L/∂W in W's own shape, i.e. the **transpose** of the book's ∂f/∂**X**, and store ∇L as a column. Example above: book [[40, 20], [30, 10]] vs `X.grad` [[40, 30], [20, 10]]. |
| 199–204 | Lists sum, product, chain and dot-product identities only | Missing the three you will use most: ∂(A**x**)/∂**x** = A; ∂(**x**ᵀA**x**)/∂**x** = **x**ᵀ(A + Aᵀ) (= 2**x**ᵀA if A is symmetric); ∂‖**x**‖²/∂**x** = 2**x**ᵀ. Today's README derives them. |
| 204 | g(**X**) = x₀x₃ + x₁x₂ | Not an error, but note it looks like the determinant x₀x₃ − x₁x₂ and isn't (plus sign). Don't reuse it as "derivative of det". |

**What today's brief adds beyond the book:** the three missing identities above, the two ML gradients the book doesn't derive (least squares 2Xᵀ(Xw − y) and logistic loss Xᵀ(σ(Xw) − y)) with numbers, the layout clash with PyTorch shown on the book's own example, and shape-checking as a habit.
