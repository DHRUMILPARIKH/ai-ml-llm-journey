# Week 1 · Monday · Environment setup; NumPy, pandas, Matplotlib refresh

**Phase 1 — Maths recap on real data** · Read: Kneusel, *Math for Deep Learning*, Ch 1 · 90 min

## Why this day matters

Every later week assumes you can move a whole column of data through an equation in one line. Today you build that habit: arrays, not loops.

## 1. Vectorisation

A Python `for` loop pays interpreter overhead on every element. A NumPy operation runs one compiled loop over a contiguous block of memory. On 10,000 rows the difference is often 50–100×.

Rule for the whole programme: **no Python loops over data rows.** If you write `for i in range(len(x))`, stop and find the array expression.

## 2. Axes

For a 2-D array `X` of shape `(n_rows, n_cols)`:

- `X.mean(axis=0)` → one value per **column** (collapse the rows)
- `X.mean(axis=1)` → one value per **row** (collapse the columns)

Mnemonic: the axis you name is the axis that disappears.

## 3. Mean, variance, standard deviation

For a column x with n values:

```
mean      μ  = (1/n) Σ xᵢ
variance  σ² = (1/n) Σ (xᵢ − μ)²          population  (NumPy default, ddof=0)
          s² = (1/(n−1)) Σ (xᵢ − μ)²      sample      (pandas default, ddof=1)
std       σ  = √σ²
```

**Common mistake:** `np.std(x)` and `pd.Series(x).std()` give different answers. NumPy divides by n, pandas by n − 1. Pass `ddof=1` to NumPy to match pandas.

## 4. Broadcasting

NumPy stretches a smaller array across a bigger one when trailing dimensions match or are 1.

```python
Z = (X - X.mean(axis=0)) / X.std(axis=0)   # (n, d) − (d,) → (n, d)
```

That one line standardises every column. You will use it before every gradient-descent model in this programme.

## 5. Correlation as matrix algebra

With the standardised matrix Z (using ddof=1), the correlation matrix is

```
R = Zᵀ Z / (n − 1)
```

This is your first link between statistics (Week 2) and linear algebra (Week 3).

## 6. The dataset: UCI Combined Cycle Power Plant (CCPP)

9,568 hourly averages from a gas-and-steam power plant.

| Column | Meaning | Unit |
| --- | --- | --- |
| AT | Ambient temperature | °C |
| V | Exhaust vacuum | cm Hg |
| AP | Ambient pressure | mbar |
| RH | Relative humidity | % |
| PE | Net electrical energy output (target) | MW |

Physical intuition before you compute anything: hotter air is less dense, so the turbine moves less mass and output should **fall** as AT rises. Check that your correlation matrix agrees.

## Common mistakes

- Mixing ddof=0 and ddof=1, then "finding a bug" that is only a definition.
- Using `axis=1` when you meant per-column statistics.
- Reaching for `.apply()` or loops in pandas when a column expression exists.

## Free references

- NumPy: [Absolute beginner's guide](https://numpy.org/doc/stable/user/absolute_beginners.html) and [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- pandas: [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html)
- Dataset: [UCI CCPP](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant)
