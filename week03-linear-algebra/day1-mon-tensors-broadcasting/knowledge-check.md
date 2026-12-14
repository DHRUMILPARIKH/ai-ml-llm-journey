# Knowledge check · Week 3 · Monday · Scalars, vectors, matrices, tensors, broadcasting

Take it **after** the concept, book notes and hands-on. Part A is the quick check. Part B is the post-learning analysis quiz.

**Scoring (8 questions):** 7–8 → move on · 5–6 → re-read the weak section on Sunday · 0–4 → redo today's book notes + 30 min extra on Sunday.

## Part A — Quick check

1. A batch of 32 colour photos, each 64 × 64 pixels with 3 colour channels, stored the PyTorch way (batch, channels, height, width). Give the shape and the order of: (a) the whole batch, (b) one photo, (c) the 3 colour values of one pixel, (d) the batch's single average brightness.
2. A = [[1, 2], [3, 4]] and B = [[5, 6], [7, 8]]. Compute AB and BA by hand. What does the result tell you?
3. Predict the output:

   ```python
   import numpy as np
   a = np.arange(6).reshape(2, 3)
   c = np.array([10, 20, 30])
   d = np.array([1, 2])
   print((a + c).shape, (a * d[:, None])[1])
   print(a.T.shape, (a @ a.T)[0, 1])
   ```

## Part B — Post-learning analysis quiz

4. **Pick the method.** You have the prices of 5 products as a vector `p` (shape (5,)) and the units sold in 3 shops as a matrix `Q` (shape (3, 5)). You want the total revenue of each shop. Which works, and why not the others?
   (a) `Q @ p`  (b) `np.outer(Q, p)`  (c) `Q * p` and nothing else  (d) `np.cross(Q, p)`
5. **Real-life calculation.** An office canteen sells tea at ₹20, a samosa plate at ₹50 and a thali at ₹120. Monday: 30 teas, 12 samosa plates, 8 thalis. Tuesday: 25, 20, 10. Write the prices as a vector and the sales as a 2 × 3 matrix, compute each day's revenue as one matrix–vector product, then add 5 % GST by broadcasting a scalar.
6. **From the book.** Use the book's Equation 5.6 to compute (1, 2, 3) × (4, 5, 6). Then run `np.cross`. Which component differs, and how can you tell which answer is right without trusting either formula?
7. **From your hands-on.** You computed per-digit mean images with `M = (Y.T @ Xf) / counts[:, None]`, where `Y` is the (60000, 10) one-hot label matrix and `Xf` the (60000, 784) flattened images. (a) What is `M.shape`? (b) What does `counts[:, None]` do, and what would happen with plain `counts`? (c) Why does the mean "1" have the least total ink?
8. **What would go wrong if…** you brightened a raw MNIST image with `img * 2` while it is still `uint8`?

<details>
<summary><b>Answers (open only after you've tried all 8)</b></summary>

1. (a) (32, 3, 64, 64), order 4. (b) (3, 64, 64), order 3. (c) (3,), order 1. (d) shape (), order 0: a scalar. The order is just the number of axes, `x.ndim`.

2. AB = [[1·5 + 2·7, 1·6 + 2·8], [3·5 + 4·7, 3·6 + 4·8]] = **[[19, 22], [43, 50]]**. BA = [[5·1 + 6·3, 5·2 + 6·4], [7·1 + 8·3, 7·2 + 8·4]] = **[[23, 34], [31, 46]]**. AB ≠ BA: matrix multiplication is not commutative, so order matters (in a network, `W @ x` and `x @ W` are different things).

3. Output:
   ```
   (2, 3) [ 6  8 10]
   (3, 2) 14
   ```
   `a` is [[0,1,2],[3,4,5]]. `c` (3,) broadcasts over both rows, so the shape stays (2, 3). `d[:, None]` is (2, 1): row 0 is multiplied by 1 and row 1 by 2, so row 1 becomes [6, 8, 10]. `a.T` is (3, 2). `(a @ a.T)[0, 1]` is row 0 · row 1 = 0·3 + 1·4 + 2·5 = 14.

4. **(a)**. (3, 5) @ (5,) → (3,): each entry is one shop's quantities · prices, which is exactly revenue. (c) broadcasts to a (3, 5) table of revenue per product; you would still need `.sum(axis=1)` (then it gives the same answer). (b) flattens Q and makes a 15 × 5 table of every quantity times every price, which is meaningless. (d) is only defined for 3-component vectors.

5. p = [20, 50, 120], Q = [[30, 12, 8], [25, 20, 10]]. Q @ p: Monday 30·20 + 12·50 + 8·120 = 600 + 600 + 960 = **₹2,160**; Tuesday 25·20 + 20·50 + 10·120 = 500 + 1,000 + 1,200 = **₹2,700**. With GST: 1.05 × [2160, 2700] = **[₹2,268, ₹2,835]**. The 1.05 is a scalar broadcast over the vector.

6. Book formula: (2·6 − 3·5, **1·6 − 3·4**, 1·5 − 2·4) = (−3, **−6**, −3). `np.cross` gives (−3, **6**, −3). The middle component's sign differs. Test: the cross product must be perpendicular to both inputs, so its dot product with each must be 0. (−3, 6, −3) · (1, 2, 3) = −3 + 12 − 9 = 0 ✓, while (−3, −6, −3) · (1, 2, 3) = −24 ✗. The book's sign is wrong; the correct middle term is a₂b₀ − a₀b₂.

7. (a) (10, 784): `Y.T` is (10, 60000), times (60000, 784). Row k is the *sum* of all images of digit k, divided by how many there are. (b) `counts` is (10,); `counts[:, None]` is (10, 1), so each row is divided by its own digit's count. Plain `counts` would be right-aligned against the 784 columns: (10, 784) / (10,) fails with a broadcasting error. (If the matrix had been 10 × 10 it would *silently* divide each column instead: the classic broadcasting bug.) (c) A "1" is a single thin stroke, so fewer pixels are lit. On MNIST its mean pixel is roughly 0.08, against about 0.13 for all digits and about 0.17 for "0", the inkiest digit.

8. `uint8` holds 0–255 and wraps around modulo 256 instead of saturating. A pixel at 200 becomes 400 − 256 = **144**, darker than before, and 255 becomes 254, so the brightest strokes go dim and the image looks broken with no error message. Convert first: `img.astype(np.float32) / 255`, then scale and `np.clip(…, 0, 1)`.

</details>
