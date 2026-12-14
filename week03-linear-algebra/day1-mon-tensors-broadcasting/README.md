# Week 3 · Monday · Scalars, vectors, matrices, tensors, broadcasting

**Phase 1 · Maths** · 90 min · Reading: Kneusel, *Math for Deep Learning*, Ch 5 "Linear Algebra", printed pp 103–126 (PDF viewer pp 131–154), explained in [book-notes.md](book-notes.md) · Hands-on: [exercise.ipynb](exercise.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week03-linear-algebra/day1-mon-tensors-broadcasting/exercise.ipynb) · Check: [knowledge-check.md](knowledge-check.md)

> "Mathematics is the art of giving the same name to different things." — Henri Poincaré (*Science and Method*, 1908)

Today's version of that: a number, a list, a table and a stack of images all get one name, *tensor*.

## Why this day matters

Weeks 1–2 worked with columns of data. From here on, everything (regression, PCA, neural networks, transformers) is written as operations on whole grids of numbers. If you can read a shape like `(64, 3, 224, 224)` and predict what `@` and broadcasting will do to it, you can read almost any ML code.

## Start here: words you need today

| Term | Plain meaning |
| --- | --- |
| Scalar | One number. Shape `()`. |
| Vector | A 1-D list of numbers. Shape `(n,)`. |
| Matrix | A 2-D grid: rows × columns. Shape `(m, n)`. |
| Tensor | Any grid with any number of axes. Scalars, vectors and matrices are tensors of order 0, 1, 2. |
| Axis / dimension | One direction you can index along. `X[i, j, k]` has three axes. |
| Order (ndim, "rank" in PyTorch talk) | How many axes a tensor has. Not the same as matrix rank (Wednesday). |
| Shape | The size along each axis, e.g. `(60000, 28, 28)`. |
| dtype | The number type stored: `uint8` (0–255), `int64`, `float32`, `float64`. |
| Element-wise | Do the operation to each pair of matching entries separately. |
| Broadcasting | NumPy's rule for combining arrays of different shapes by stretching size-1 axes. |
| Transpose (ᵀ) | Swap rows and columns. |
| Dot product | Multiply matching entries, then add: one number. |
| Matrix product | Many dot products at once: row of A · column of B. |

## 1. The four objects

| Object | Shape | Real-life example | ML example |
| --- | --- | --- | --- |
| Scalar | `()` | today's petrol price | learning rate, a loss value |
| Vector | `(5,)` | one cricketer's season: matches, runs, average, wickets, catches | one sample's features |
| Matrix | `(11, 5)` | the whole team's season cards | a dataset (rows = samples), a layer's weights |
| Tensor (order 3) | `(10, 11, 5)` | the same table for 10 seasons | a batch of greyscale images (N, H, W) |
| Tensor (order 4) | `(N, 3, H, W)` | — | a batch of colour images in PyTorch |

**Reading a shape.** Name each axis, left to right: `(60000, 28, 28)` = (image, row, column). `X[7]` is the 8th image; `X[7, 14]` its middle row; `X[7, 14, 14]` one pixel. This is the book's bookcase idea: shelf → book → page.

## 2. Element-wise operations and broadcasting

Same shapes: `+ − * / **` pair up entries. `A * B` for matrices is the **Hadamard product** (A ⊙ B), not matrix multiplication.

**Broadcasting rule (memorise it):**

1. Write the shapes right-aligned.
2. Each pair of sizes must be equal, or one of them must be 1 (missing counts as 1).
3. Size-1 axes are stretched to match (no data is copied).

Worked examples:

```
(60000, 28, 28) − (28, 28)       → (60000, 28, 28)   subtract the mean image from every image
(60000, 28, 28) / (60000, 1, 1)  → (60000, 28, 28)   divide each image by its own max
(60000, 28, 28) − (60000,)       → ERROR             28 vs 60000 on the last axis
(3, 5) * (3, 1)                  → (3, 5)            each shop's discount across its row
(3, 5) * (5,)                    → (3, 5)            each product's price down its column
```

Use `keepdims=True` in reductions (`X.mean(axis=(1, 2), keepdims=True)`) so the result broadcasts back cleanly.

**Common mistakes.**
- A (n,) vector meeting an (n, 1) column gives an (n, n) matrix, not an error: `y_true - y_pred` with shapes `(100,)` and `(100, 1)` makes a 100 × 100 table and a wrong loss.
- `uint8` arithmetic wraps around: 200 × 2 = 144. Convert images to `float32` first.

## 3. Vector operations

| Operation | Formula | Result | Real-life reading |
| --- | --- | --- | --- |
| Magnitude | ‖x‖ = √(Σ xᵢ²) | scalar | straight-line distance from home |
| Unit vector | x / ‖x‖ | vector, length 1 | compass direction |
| Dot product | a · b = Σ aᵢbᵢ = ‖a‖‖b‖cos θ | scalar | grocery bill = quantities · prices |
| Projection | (a·b / ‖b‖²) b | vector along b | your shadow on the ground |
| Outer product | abᵀ, entry (i, j) = aᵢbⱼ | m × n matrix | a multiplication table |
| Cross product | 3-D only, ⟂ to both | vector | torque, surface normals |

Worked: v = (2, −4, 3). ‖v‖ = √(4 + 16 + 9) = √29 ≈ 5.385. v̂ = v / 5.385 ≈ (0.371, −0.743, 0.557). Check: 0.371² + 0.743² + 0.557² ≈ 1.

Cross-product components (the book's Eq 5.6 has the middle sign wrong):

```
a × b = (a1·b2 − a2·b1,  a2·b0 − a0·b2,  a0·b1 − a1·b0)
```

## 4. Matrix multiplication

(n × m) @ (m × k) → (n × k). The inner sizes must match; they "cancel".

```
c_ij = Σ_k a_ik · b_kj        (row i of A) · (column j of B)
```

Worked: [[1,2],[3,4]] @ [[5,6],[7,8]] = [[1·5+2·7, 1·6+2·8], [3·5+4·7, 3·6+4·8]] = [[19,22],[43,50]]. Reverse order gives [[23,34],[31,46]]: **AB ≠ BA**.

Properties: associative, distributive, not commutative. (AB)ᵀ = BᵀAᵀ (you will use this on Wednesday).

**Images as matrix operations.** Let J be the 28 × 28 "exchange" matrix (ones on the anti-diagonal, `np.fliplr(np.eye(28))`):

| Operation | Matrix form | NumPy shortcut |
| --- | --- | --- |
| Mirror left–right | `img @ J` | `np.fliplr(img)` |
| Flip upside down | `J @ img` | `np.flipud(img)` |
| Rotate 90° anticlockwise | `J @ img.T` | `np.rot90(img)` |
| Shift right by 2 pixels | `img @ np.eye(28, k=2)` | slicing |
| Whole batch at once | `X @ J` with X (N, 28, 28) | `X[:, :, ::-1]` |

Multiplying on the **right** mixes columns; on the **left** mixes rows. That is the whole idea behind "a layer is a matrix": it mixes its inputs in a learned way.

**`np.dot` vs `@`.** Same for 1-D and 2-D. For 3-D and up, `@` treats leading axes as a batch: (4,2,3) @ (4,3,5) → (4,2,5). `np.dot` pairs everything: (4,2,4,5). Use `@`.

## 5. Per-class means with one matrix product

With one-hot labels `Y` (N × 10, a 1 in the column of each row's digit) and flattened images `Xf` (N × 784):

```
sums  = Y.T @ Xf                 (10 × 784)  row k = sum of all images of digit k
means = sums / Y.sum(0)[:, None] (10 × 784)  divide each row by its count
```

This "one-hot matrix as a selector" trick returns in Naive Bayes, in confusion matrices and in embedding lookups (an embedding layer is a one-hot vector times a matrix).

## 6. Kronecker product and block matrices

A ⊗ B replaces each aᵢⱼ by the block aᵢⱼB; (m × n) ⊗ (p × q) → (mp × nq). `np.kron`. Rare in beginner ML; appears in some optimisers and structured weight matrices.

## Which one do I pick?

| Question | Tool | Real-life cue |
| --- | --- | --- |
| Scale or shift every entry the same way? | scalar broadcast | 18 % GST on every item |
| Combine two same-shaped tables entry by entry? | Hadamard `A * B` | price × quantity per item, before totalling |
| Apply a per-row or per-column value? | broadcast a (m, 1) or (n,) array | each store's own discount |
| One number for "how aligned / how much in total"? | dot product `a @ b` | the bill total |
| Every pairing of two lists? | outer product `np.outer` | a size × price grid |
| Many weighted sums at once (layers, regression)? | matrix product `A @ B` | bakery orders × recipes |
| Same matrix op on a stack? | batched `@` | flip all 60,000 images in one go |
| A vector perpendicular to two 3-D vectors? | cross product `np.cross` | the axis a door swings around |

## Free references

- NumPy broadcasting guide: https://numpy.org/doc/stable/user/basics.broadcasting.html
- NumPy for absolute beginners: https://numpy.org/doc/stable/user/absolute_beginners.html
- 3Blue1Brown, *Essence of Linear Algebra* (videos 1–4 for today): https://www.3blue1brown.com/topics/linear-algebra
- PyTorch tensors tutorial: https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html
