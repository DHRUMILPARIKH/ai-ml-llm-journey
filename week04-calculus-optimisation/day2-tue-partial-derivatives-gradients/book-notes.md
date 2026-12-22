# Book notes · Week 4 · Tuesday · Partial derivatives and gradients

You don't need to open the book. Each section is explained below in plain words, in the book's order. Every derivative was re-checked with SymPy, every number in Python, and the book's code was run on matplotlib 3.11 and NumPy 2.5.

**Kneusel, *Math for Deep Learning*, Ch 7 "Differential Calculus", printed pp 181–191 (PDF viewer pp 209–219).** For this book, PDF page = printed page + 28. The top of p 181 closes Monday's section on minima and maxima; "Partial Derivatives" starts halfway down the same page. Chapter 8 starts on p 193 (that is Wednesday).

## Sections

### 0. Bridge from Monday (top of p 181)

**The idea.** Sometimes you can't solve f′(x) = 0, because the function is too complicated or has no formula at all. A neural network is exactly that kind of function. You can still use the derivative as a signpost that tells you which way to walk. That is gradient descent, and the rest of the chapter builds the multi-input version of that signpost.

### 1. Partial derivatives (pp 181–183)

**The idea.** When a function has several inputs, f(x, y), you can ask how it changes when you move **one** input and freeze the others. That is the **partial derivative**, written with a curly ∂ instead of d. You treat every other variable as if it were a fixed number, then use Monday's rules as usual. This is why Monday's phrase "with respect to x" matters: now there is a choice.

**The book's examples, checked (SymPy).**

| Function | Partials | Check |
| --- | --- | --- |
| xy + x/y | ∂f/∂x = y + 1/y; ∂f/∂y = x − x/y² | ✓ |
| x² + y² + z² + 3xyz | 2x + 3yz; 2y + 3xz; 2z + 3xy | ✓ |
| xy/(zt) + y√z + √(xt) | ∂x: y/(zt) + √t / (2√x); ∂y: x/(zt) + √z; ∂z: −xy/(tz²) + y/(2√z); ∂t: −xy/(zt²) + √x / (2√t) | ✓ all four |
| e^(xy) cos x sin y | ∂x: e^(xy) sin y (y cos x − sin x); ∂y: e^(xy) cos x (x sin y + cos y) | ✓ (product rule each time) |

In the second line, when you take ∂/∂x, the y² and z² vanish (they are constants now) and 3xyz becomes 3yz (3yz is the "coefficient" of x).

**Analogy.** Your monthly phone bill depends on data used and minutes called. "If I use 1 GB more but call exactly as much as before, how much more do I pay?" is a partial derivative.

**Why it matters for ML.** A model's loss depends on thousands or billions of weights. Training asks, for each weight separately: "if I nudge only this one, does the loss go up or down, and how fast?"

### 2. Mixed partial derivatives (pp 183–184)

**The idea.** A partial derivative is still a function of all the variables, so you can take another partial of it, with respect to the same variable or a different one. ∂²f/∂x∂z means "first ∂/∂z, then ∂/∂x": read the bottom right to left. The book stresses that this is not a fraction; the notation just looks like one.

**The book's example, checked.** Start from ∂f/∂z = −xy/(tz²) + y/(2√z) for the four-variable function above:

| Second partial | Result | Check |
| --- | --- | --- |
| ∂²f/∂x∂z | −y/(tz²) | ✓ |
| ∂²f/∂y∂z | −x/(tz²) + 1/(2√z) | ✓ |
| ∂²f/∂t∂z | xy/(t²z²) | ✓ |
| ∂²f/∂z² | 2xy/(tz³) − y/(4z^(3/2)) | ✓ |

**Something the book leaves out.** For smooth functions like these, the order doesn't matter: ∂²f/∂x∂z = ∂²f/∂z∂x (Schwarz's or Clairaut's theorem). SymPy confirms it for this function. This is why Thursday's Hessian matrix is symmetric.

**Analogy.** How the effect of price on sales changes when you also run an advert. The "price × advert" interaction is a mixed partial.

**Why it matters for ML.** The table of all second partials is the Hessian (Thursday). It tells you the shape of the loss bowl: round, stretched, or a saddle.

### 3. The chain rule for partial derivatives (pp 184–185)

**The idea.** If f depends on x and y, and x and y both depend on r, then r affects f through **two routes**. Work out each route (multiply along it) and **add the routes**:

∂f/∂r = (∂f/∂x)(∂x/∂r) + (∂f/∂y)(∂y/∂r)

**The book's example, checked.** f = x³ + y³ with x = 3r + 2s and y = r² − 3s. The six pieces are 3x², 3y², 3, 2, 2r, −3. So ∂f/∂r = 9x² + 6y²r = 9(3r + 2s)² + 6(r² − 3s)²r ✓, and ∂f/∂s = 6x² − 9y² = 6(3r + 2s)² − 9(r² − 3s)² ✓ (SymPy: difference 0). A number to make it concrete: at r = s = 1, x = 5 and y = −2, so ∂f/∂r = 225 + 24 = 249 and ∂f/∂s = 150 − 36 = 114.

The book then adds one more layer, r(w) and s(w), which gives four routes from w to f (x via r, y via r, x via s, y via s), each a product of three factors.

**Analogy.** Petrol prices go up. Your monthly travel cost rises through two routes: the cab fare goes up, and the bus fare goes up. Total effect = (effect through cabs) + (effect through buses).

**Why it matters for ML.** In a network, one weight feeds many neurons, and each neuron feeds the loss. Backpropagation (Week 5) is exactly "multiply along each route, add the routes", done efficiently.

### 4. Gradients: calculating the gradient (pp 186–188)

**The idea.** Stack all the partial derivatives into one column vector: that is the **gradient**, ∇f (say "del f" or "grad f"). For f(x₀, …, xₙ) it has one entry per input (Eq 7.7).

**Two words the book introduces.** A **scalar field** is a function that takes a point (a vector) and returns one number. The book's example is the temperature at each point in a room. A **vector field** returns a vector at each point (like wind: a speed and a direction at each place). The gradient turns a scalar field into a vector field: at every point it gives an arrow.

**The book's example, checked.** f(x, y) = x² + xy + y² gives ∇f = (2x + y, 2y + x) (Eq 7.8) ✓. At (0.5, −0.4): f = 0.25 − 0.20 + 0.16 = **0.21** ✓, ∇f = (0.6, −0.3) ✓, length √(0.36 + 0.09) = √0.45 = **0.6708** ✓.

**Directional derivative.** In 2-D there's a slope in every direction, not just one. For a unit vector u, the slope in that direction is the dot product D_u f = u · ∇f = ‖∇f‖ cos θ (Week 3's dot product). It is largest when u points along ∇f (θ = 0), and then it equals ‖∇f‖. Checked at (0.5, −0.4): along the x-axis the slope is 0.6, along the y-axis −0.3, along the diagonal (1, 1)/√2 it is 0.212, and the maximum over 1,000 random directions is 0.6708. Along (1, 2)/√5 the slope is exactly 0: that direction runs along the contour line.

**Analogy.** You stand on a hillside. The gradient is an arrow pointing straight uphill, and its length is how steep that is. Walk sideways along the hill and you neither rise nor fall.

**Why it matters for ML.** The gradient of the loss is the single most important object in training. Gradient descent steps against it: w ← w − η∇L.

**One correction (see errata).** The book says the gradient is the direction of "maximum change". To be exact, it is the direction of steepest **increase**. Steepest **decrease** is −∇f, which is the way training walks.

### 5. Visualizing the gradient (pp 189–191)

**The idea.** Figure 7-4 shows the bowl x² + xy + y² as a 3-D scatter plot, and below it the gradient field as arrows (`ax.quiver`). The arrows point away from the bottom of the bowl at (0, 0) and get longer further out.

**The book's code, run today.** Both snippets still run on matplotlib 3.11 and NumPy 2.5 without warnings. Two imports are old style (see errata). The first snippet builds the 50 × 50 grid with a double Python loop "to clearly show what's happening"; the second uses `np.meshgrid(x, y, indexing='ij')`, which gives the same grid in one line. With `indexing='ij'`, `xv[i, j]` is x[i]; quiver doesn't mind because it receives full 2-D arrays for both coordinates.

**A detail worth seeing.** The book says the function changes fast near (−1, −1) and (1, 1) and slowly near (0, 0). True, but not the whole story: ‖∇f‖ is 4.24 at (1, 1) and only 1.41 at (1, −1), at the same distance from the centre. The bowl is stretched along the line y = −x, so it is shallow in that direction. You'll see the same stretched bowl on real power-plant data in the hands-on, and on Thursday you'll measure the stretch with the Hessian's eigenvalues.

**Analogy.** A weather map with wind arrows, but here the arrows show "uphill" for the function.

**Why it matters for ML.** Arrows point at right angles to the contour lines, **not** at the minimum. On a stretched bowl, plain gradient descent zig-zags. That is why scaling features (Week 3 lab) and optimisers like momentum and Adam (Week 5) exist.

### 6. Summary (p 191)

Slope → derivative → rules → minima and maxima → partial derivatives → gradient. The book's key sentence is that the gradient points in the direction of the largest change. Remember it as: **+∇f is steepest uphill, −∇f is steepest downhill, ‖∇f‖ is how steep.**

## Errata and outdated code

No wrong formulas or numbers in these pages: every derivative and every worked number checks out. The items below are imprecise statements and outdated code style.

| Page (printed / PDF) | What the book says | What is correct now |
| --- | --- | --- |
| 188 / 216, 191 / 219 | The gradient gives the direction of "maximum change" / where the function is "changing the most" | It is the direction of steepest **increase**. The steepest **decrease** is −∇f (what gradient descent uses). The rate is ‖∇f‖ both ways: +0.6708 along (0.6, −0.3), −0.6708 along (−0.6, 0.3) |
| 185 / 213 | ∂r/∂w, ∂s/∂w and ∂f/∂w when r and s depend on w alone | When there is only one input, write ordinary derivatives: dr/dw, ds/dw, df/dw (a "total derivative"). The formula itself is right |
| 190 / 218 | `import matplotlib.pylab as plt` | `import matplotlib.pyplot as plt`. Matplotlib's documentation discourages pylab. The old line still runs on matplotlib 3.11 (tested) |
| 190 / 218 | `from mpl_toolkits.mplot3d import Axes3D` | Not needed since matplotlib 3.2: `add_subplot(projection='3d')` works without it. Harmless but unused |
| 189–190 / 217–218 | 2,500-step double loop to build the grid | `X, Y = np.meshgrid(x, y); Z = X**2 + X*Y + Y**2`, as the book itself does on p 190. Style, not a bug |

**What today adds beyond the book:** that mixed partials don't depend on order (Schwarz); that −∇f is the downhill direction and gradients point across contours rather than at the minimum; the gradient of the mean squared error, (2/n) Xᵀ(Xw − y), derived and checked on real data; and **gradient checking** with finite differences, which is how you catch bugs in gradient code.
