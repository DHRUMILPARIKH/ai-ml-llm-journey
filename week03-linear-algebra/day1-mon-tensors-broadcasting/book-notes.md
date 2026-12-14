# Book notes · Week 3 · Monday · Scalars, vectors, matrices, tensors, broadcasting

**Kneusel, *Math for Deep Learning*, Ch 5 "Linear Algebra", the whole chapter, printed pp 103–126 (PDF viewer pp 131–154).** For this book, PDF page = printed page + 28.

You don't need to open the book. Each section is explained below in plain words, in the book's order, with every number re-checked in NumPy 2.

## 0. Chapter opening (p 103)

**The idea.** Strictly, linear algebra is the study of equations where no variable is raised above the power one (2x + 3y = 7, never x²). The book uses a narrower, practical meaning: grids of numbers (vectors, matrices, tensors) and the operations on them. That is what deep-learning code does all day.

**Analogy.** A spreadsheet. Each cell is a number, a column is a list of numbers, the sheet is a grid, and a workbook of identical sheets is a stack of grids. Linear algebra is the set of rules for adding, scaling and combining those cells in bulk.

**Why it matters for ML.** A neural network layer is "multiply the input by a matrix, add a vector". Most of the engineering in PyTorch and NumPy is making exactly those operations fast.

## 1. Scalars (p 104)

**The idea.** A scalar is one number: 7, 42, π. In code it is a plain variable.

**Analogy.** The score on a scoreboard: one number.

**Why it matters for ML.** The learning rate, a single loss value and a single prediction are scalars.

## 2. Vectors (pp 104–105)

**The idea.** A vector is a 1-D list of numbers. On paper it is either a **row** (written left to right) or a **column** (top to bottom); maths books assume column unless they say otherwise. In NumPy, `np.array([1,2,3])` is neither: it has shape `(3,)`. You make it a column with `.reshape((3,1))`.

Two ways to read a vector:

- **Geometric:** coordinates of a point or an arrow, like (x, y, z) in a room.
- **ML:** a **feature vector**: one number per measured property of a sample, e.g. (temperature, pressure, humidity) for one hour of plant data. The components need not have anything to do with each other geometrically.

The **feature space** is the set of all possible feature vectors. A dataset with n features lives in n-dimensional space, and each sample is a point in it. Models like k-nearest neighbours literally measure distances between those points.

**Book's example, checked.** `np.array([1,2,3]).reshape((3,1))` prints a 3-row, 1-column array. Correct.

**Analogy.** A cricketer's season card: (matches, runs, wickets, catches) is a 4-component feature vector. Two players with similar cards are "close" in feature space.

**Why it matters for ML.** Every input row you feed a model is a feature vector. The training set should cover the parts of feature space the model will meet in use.

## 3. Matrices (pp 105–106)

**The idea.** A matrix is a 2-D grid. A **3 × 4** matrix has 3 rows and 4 columns; "3 × 4" is called its *order* (or shape). Element a₁₂ is row 1, column 2, counted from 0, which is `A[1,2]` in Python. A matrix can be seen as a list of equal-length rows.

A vector is a matrix with one row (1 × n) or one column (n × 1). The book uses this later to explain inner and outer products as matrix multiplications.

**Book's example, checked.** `np.arange(12).reshape((3,4))` gives rows 0–3, 4–7, 8–11. Correct.

**Analogy.** A school timetable: rows are days, columns are periods.

**Why it matters for ML.** A dataset is a matrix: rows are samples, columns are features (CCPP is 9,568 × 5). A dense layer's weights are a matrix.

## 4. Tensors (pp 106–109)

**The idea.** Keep adding dimensions and you get a **tensor**. The number of dimensions is the tensor's **order** (NumPy calls it `ndim`; PyTorch says "dimensions" and sometimes "rank"): scalar = order 0, vector = 1, matrix = 2, a stack of matrices = 3. (Careful: "order of a matrix" meant its shape, "order of a tensor" means its number of dimensions. Same word, two meanings.)

`t = np.arange(36).reshape((3,3,4))` is a stack of three 3 × 4 "images". `t[0]` is the first image, `t[0,1]` its second row `[4 5 6 7]`, `t[0,1,2]` the single number 6. All three outputs check out.

**The bookcase.** For `w = np.zeros((9,9,9,9,9))`, read `w[4,1,2,0,1]` as shelf 4, book 1, page 2, line 0, word 1 (from 0). Every shelf must hold exactly 9 books, every book exactly 9 pages: NumPy arrays are rectangular and live in one contiguous block of memory. That is why finding an element is a quick arithmetic offset, and why arrays are much faster than Python lists of lists.

**Adding length-1 dimensions.** Any tensor can be treated as a higher-order tensor by adding axes of length 1. `np.array(42).reshape((1,1,1,1,1))` is a 5-D tensor holding one number; `t[np.newaxis,:,:]` turns a (2, 3) matrix into a (1, 2, 3) tensor. Both outputs check out. You will use this constantly: a single image (28, 28) becomes a batch of one, (1, 28, 28), before it goes into a model.

**The geometry table.** Order 0 ↔ point, 1 ↔ line, 2 ↔ plane, 3 ↔ volume. A loose memory aid, not a theorem.

**Analogy.** A school's marks register: students × subjects is a matrix; add a "term" axis and it is a 3-D tensor (term, student, subject).

**Why it matters for ML.** A batch of greyscale images is (N, H, W); colour adds channels, (N, C, H, W) in PyTorch: order 4. A batch of sentences for a transformer is (batch, tokens, embedding size): order 3.

## 5. Array operations and broadcasting (pp 109–111)

**The idea.** `+ − * / **` on two arrays of the same shape act **element by element**. Element-wise multiplication of two matrices has a name: the **Hadamard product** (written A ⊙ B).

**Book's example, checked.** With a = [[1,2,3],[4,5,6]] and b = [[7,8,9],[10,11,12]]: a + b = [[8,10,12],[14,16,18]], a * b = [[7,16,27],[40,55,72]], b ** a = [[7,64,729],[10000,161051,2985984]]. All correct (e.g. 11⁵ = 161,051 and 12⁶ = 2,985,984).

**Broadcasting** is NumPy's rule for combining arrays of *different* shapes. The book shows it by example; here is the full rule, which the book does not spell out:

1. Line the shapes up from the **right**.
2. Two sizes are compatible if they are **equal** or one of them is **1** (a missing size counts as 1).
3. The size-1 axis is "stretched" (without copying memory) to match.

- a (2, 3) + c (3,) → c is treated as (1, 3), stretched over 2 rows → [[11,102,1003],[14,105,1006]]. Correct.
- a (2, 3) + d (2,) → right-aligned, 3 vs 2: neither is 1 → `ValueError`. Correct.
- a (2, 3) + d.reshape(2,1) → (2, 1) stretched over 3 columns → [[11,12,13],[15,16,17]]. Correct.

**Analogy.** A shop applies 18 % GST to every item on a bill (a scalar broadcast over a vector). A chain gives a different discount to each of its 3 stores (a (3, 1) column) on a (3, 5) table of 5 products: each store's discount is stretched across its row.

**Why it matters for ML.** Adding a bias vector to every row of a batch, standardising columns `(X − mean) / std`, subtracting a mean image from every image: all broadcasting. Most silent shape bugs in ML code are broadcasting doing something you did not intend.

## 6. Vector operations (pp 111–120)

### 6a. Magnitude (p 112)

**The idea.** The length of a vector: ‖x‖ = √(x₀² + x₁² + … + xₙ₋₁²). It is Pythagoras extended to n dimensions.

**Analogy.** Walk 3 km east and 4 km north: you are √(9 + 16) = 5 km from home as the crow flies.

**Why it matters for ML.** Distances between samples (k-NN, clustering), the size of weights in regularisation (weight decay penalises ‖w‖²) and gradient clipping all use it. (Norms in general are tomorrow's topic.)

### 6b. Unit vectors (p 112)

**The idea.** Divide a vector by its length: v̂ = v / ‖v‖. Same direction, length 1.

**Book's example, checked.** v = (2, −4, 3): ‖v‖ = √(4 + 16 + 9) = √29 ≈ 5.385, so v̂ ≈ (0.3714, −0.7428, 0.5571). Correct.

**Analogy.** A compass bearing: direction without distance.

**Why it matters for ML.** Normalising embeddings to unit length is how cosine similarity becomes a plain dot product in search and retrieval systems.

### 6c. Vector transpose (pp 113–114)

**The idea.** Transpose (ᵀ) flips a row vector into a column and back; doing it twice gives the original. In NumPy, `.T` on a 1-D `(3,)` array **does nothing**, because there is only one axis to "flip". Reshape to (1, 3) first and `.T` gives (3, 1). The book's outputs check out.

**Why it matters for ML.** Half of all shape bugs come from mixing `(n,)`, `(1, n)` and `(n, 1)`. Know which one you have (`x.shape`).

### 6d. Inner (dot) product (pp 114–116)

**The idea.** Multiply matching components and add: a · b = Σ aₖbₖ. The result is one number. Geometrically a · b = ‖a‖‖b‖ cos θ, where θ is the angle between them, so a · a = ‖a‖², and a · b = 0 means the vectors are **orthogonal** (at 90°). It is commutative (a · b = b · a) and distributes over addition.

**Book's example, checked.** a = (1,2,3,4), b = (5,6,7,8): 5 + 12 + 21 + 32 = 70. The angle: ‖a‖ = √30, ‖b‖ = √174, cos θ = 70 / √5220 ≈ 0.9689, θ ≈ 14.34°. Correct. (1,0,0) · (0,1,0) = 0 → 90°. Correct.

**Analogy.** Your grocery bill: (quantities) · (prices) = total.

**Why it matters for ML.** A neuron computes w · x + b. Attention in transformers is dot products between query and key vectors.

### 6e. Projection (pp 116–117)

**The idea.** "How much of a points along b?" proj_b a = (a · b / ‖b‖²) b. It is not symmetric: projecting a onto b is different from b onto a. Projection onto an orthogonal vector is zero.

**Book's example, checked.** a = (1,1) onto b = (1,0) gives (1, 0); c = (−1,1) onto b gives (−1, −0). The "−0" is real: −1.0 × 0 in floating point is negative zero, which equals 0.

**Analogy.** Your shadow at noon is your projection onto the ground.

**Why it matters for ML.** PCA (Thursday) projects data onto a few chosen directions; least squares regression (Wednesday and Saturday) projects the target onto the space spanned by the features.

### 6f. Outer product (pp 117–119)

**The idea.** a ⊗ b = abᵀ: every component of a times every component of b, giving an m × n matrix (the vectors need not be the same length). It mirrors the **Cartesian product** of two sets (all pairs).

**Book's example, checked.** `np.outer([1,2,3,4],[5,6,7,8])` gives rows 5 6 7 8 / 10 12 14 16 / 15 18 21 24 / 20 24 28 32. Correct.

**Analogy.** A multiplication table, or a shop's price list: (sizes S, M, L multipliers) ⊗ (base prices of 4 shirts) = a 3 × 4 price grid.

**Why it matters for ML.** The book mentions recommenders and visual question answering mixing two embeddings. More basic: the gradient of a dense layer's weights for one sample is an outer product (error ⊗ input). You will derive this in Week 5.

### 6g. Cross product (pp 119–120)

**The idea.** Only in 3-D: a × b is a new vector perpendicular to both a and b, with length ‖a‖‖b‖ sin θ and direction set by the right-hand rule. It is zero for parallel vectors and largest for perpendicular ones.

**Book's example, checked.** (1,0,0) × (0,1,0) = (0,0,1) and (1,0,0) × (1,1,0) = (0,0,1). Both correct (|c| = √2 and sin 45° = 1/√2 cancel).

**Erratum.** Equation 5.6 has the middle component's sign flipped: it prints a₀b₂ − a₂b₀ but the correct component is **a₂b₀ − a₀b₂**. Check with a = (1,2,3), b = (4,5,6): the book's formula gives (−3, −6, −3), `np.cross` gives (−3, 6, −3). Only the second is perpendicular to a: 1(−3) + 2(6) + 3(−3) = 0. The book's own code is fine because it calls `np.cross`.

**Why it matters for ML.** Rarely used in ML (it only exists in 3-D); it appears in 3-D vision, robotics and graphics.

## 7. Matrix multiplication (pp 120–125)

### 7a. Properties (p 120)

Associative: (AB)C = A(BC). Distributive: A(B + C) = AB + AC and (A + B)C = AC + BC. **Not** commutative: AB ≠ BA in general. Order matters.

**Analogy.** "Put on socks, then shoes" ≠ "shoes, then socks".

### 7b. How to multiply (pp 121–122)

**The idea.** AB exists only if columns of A = rows of B: (n × m)(m × k) → n × k. Each output entry cᵢⱼ = Σₖ aᵢₖ bₖⱼ is the dot product of row i of A with column j of B.

**Book's example, checked.** [[1,2,3],[4,5,6],[7,8,9]] × [[11,22],[33,44],[55,66]] = [[242,308],[539,704],[836,1100]]. First entry: 11 + 66 + 165 = 242. All correct. BA is undefined ((3 × 2)(3 × 3)).

The book's triple-loop `matrixmul` shows the formula literally. It has a hidden trap (see errata): it stores the result in A's dtype.

**Analogy.** A bakery: matrix A = orders (rows: 3 shops, columns: 3 cakes); matrix B = recipe (rows: cakes, columns: kg of flour and sugar). AB = kg of flour and sugar each shop's order needs.

### 7c. Matrix notation for inner and outer products (pp 122–123)

aᵀb is (1 × n)(n × 1) = 1 × 1: the dot product. abᵀ is (n × 1)(1 × m) = n × m: the outer product. A square matrix has as many rows as columns.

### 7d. Matrix multiplication in NumPy (pp 123–125)

`np.dot`, `np.matmul` and the `@` operator agree for 1-D and 2-D arrays. 1-D arrays are treated flexibly (as a row on the left, a column on the right), so `a1 @ A` and `A @ a1` both work and return 1-D results, while explicit (1, 3) and (3, 1) arrays follow strict matrix rules. **Table 5-1 re-run in NumPy 2.5: every one of its 16 rows is correct** (e.g. A @ B = [[30,24,18],[84,69,54],[138,114,90]]; `ac @ br` is the outer product; `ar @ ar` fails).

Differences: `np.dot` accepts a scalar, `np.matmul` raises `ValueError`. For 3-D and up they differ a lot (see errata table): `@` treats leading axes as a batch, which is what you want for stacks of images.

## 8. Kronecker product and block matrices (pp 125–126)

**The idea.** A **block matrix** is a big matrix built from smaller ones, like tiles. The **Kronecker product** A ⊗ B replaces each entry aᵢⱼ by the whole block aᵢⱼB; a (3 × 3) ⊗ (3 × 2) gives 9 × 6. No size compatibility is needed.

**Book's example, checked.** Block matrix M = [[A, B, C], [B, C, A]] with A 3 × 3, B 3 × 2, C 3 × 1 is 6 × 6. The Kronecker product A ⊗ B (first row 11 22 22 44 33 66, last row 385 462 440 528 495 594) matches `np.kron` exactly.

**Analogy.** A tiled floor: a pattern of big tiles, each a scaled copy of the same small pattern.

**Why it matters for ML.** Kronecker structure shows up in some second-order optimisers (K-FAC, Shampoo) and in compact parameterisations of large weight matrices.

## 9. Summary (p 126)

Scalars, vectors and matrices are all tensors (order 0, 1, 2); the chapter covered element-wise maths, vector products and matrix products. Chapter 6 (the rest of this week) moves to square-matrix properties, eigenvectors, norms, PCA and SVD.

## Errata and outdated code

| Page | What the book says | What is correct now |
| --- | --- | --- |
| printed p 119 (PDF 147), Eq 5.6 | Middle component of a × b is a₀b₂ − a₂b₀ | **a₂b₀ − a₀b₂**. For (1,2,3) × (4,5,6) the book's formula gives (−3, −6, −3); the true answer (and `np.cross`) is (−3, 6, −3). Verified in NumPy. |
| printed pp 107–108, 115–116 (PDF 135–136, 143–144) | Prompt echoes like `70`, `0.0`, `42`, `14.335170291600924`, `90.0` | Since NumPy 2.0 the interactive echo of a NumPy scalar shows its type: `np.int64(70)`, `np.float64(14.3351702916009)`. The values are the same and `print()` output is unchanged. |
| printed p 122 (PDF 150), `matrixmul` | Output created with `dtype=A.dtype` | If A is integer and B is float, results are silently truncated: [[1,2],[3,4]] times 0.5·I gives [[0,1],[1,2]] instead of [[0.5,1],[1.5,2]]. Use `np.result_type(A, B)` and check `A.shape[1] == B.shape[0]`. Verified. |
| printed p 124 (PDF 152), `dot` helper | Bare `except:` | Catches everything, even Ctrl-C. Use `except ValueError:`. Style issue, results unaffected. |
| printed p 124 (PDF 152) | dot vs matmul differ above 2-D, "we won't work with those here" | True, and it matters for image batches: (4,2,3) @ (4,3,5) → (4,2,5) (batched), but `np.dot` gives (4,2,4,5) (every pair). Use `@` for batches. Clarification, not an error. |

**What this brief adds beyond the book:** the full three-step broadcasting rule, the uint8 overflow trap with image data, matrix multiplications that flip, rotate and shift an image, and the one-hot-matrix trick for per-class means, all on real MNIST data.
