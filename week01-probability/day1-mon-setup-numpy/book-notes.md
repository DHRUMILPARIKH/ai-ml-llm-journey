# Book notes · Week 1 · Monday · Setting the stage

**Kneusel, *Math for Deep Learning*, Ch 1 “Setting the Stage”, printed pp 1–15 (PDF viewer pp 29–43)** · plus IIT Delhi PGC Modules 1–2

You don't need to open the book. Each part of the chapter is explained below in plain words, with the things that have changed since it was written.

## What the chapter is for

The book has no pen-and-paper exercises. Instead, you “play” with each idea in Python. Chapter 1 just makes sure you have the four tools and know the handful of NumPy moves the rest of the book uses.

## 1. Installing the toolkits (pp 1–4)

The book lists minimum versions: Python 3.8, NumPy 1.17, SciPy 1.4, Matplotlib 3.1, scikit-learn 0.23. They're old. Colab today ships NumPy 2.x, SciPy 1.1x and scikit-learn 1.x, and everything in this programme assumes those. You already did this step with `requirements.txt` or Colab.

**Real-life picture:** the book's advice is the same as setting up a workshop before a job: get the right tools and check each one turns on (`import numpy; numpy.__version__`).

## 2. NumPy (pp 4–10)

**Why NumPy exists:** Python lists are flexible but slow for maths. A NumPy array is a block of numbers of one type, stored together and processed in C. That makes it typically tens to hundreds of times faster for loops over numbers.

| Idea | What it means | Example |
| --- | --- | --- |
| `np.array([1,2,3,4])` | turn a list into an array | `.size` = 4, `.shape` = `(4,)` (a 1-D vector) |
| shape | how many items along each axis | `[[1,2,3,4],[5,6,7,8]]` has shape `(2, 4)`: 2 rows, 4 columns |
| dtype | the number type of every element | all ints → `int64`; one float in the list → `float64` |
| `np.zeros`, `np.ones` | make an array of a given shape | `11*np.ones((3,1))` → a column of 11.0s |
| indexing | counts from 0 | `d[1,2]` is row 2, column 3 |
| `a[1]` | a whole row of a 2-D array | `np.arange(12).reshape(3,4)[1]` → `[4 5 6 7]` |
| `:` and `...` | “everything along this axis” | `a[2,...]` = the whole third block |
| `np.save` / `np.load` | write and read arrays as `.npy` files | for caching a processed dataset |

**The data-type trap (p 6):** a `uint8` (unsigned 8-bit) can only hold 0–255. The book shows 333 silently becoming 77 (333 − 256) because only the lowest 8 bits are kept. **Changed since the book:** NumPy 2.x now raises an `OverflowError` for `np.array([333], dtype='uint8')`. The silent wrap still happens with `.astype('uint8')` and with arithmetic on uint8 arrays. Real-life example: image pixels are uint8, so adding 200 + 100 brightness on a uint8 image wraps to 44, not 300. Convert to float first.

## 3. SciPy (pp 11–12)

SciPy builds on NumPy. In this book you mainly use `scipy.stats` (distributions and statistical tests).

The book's demo is a **t-test**, which asks whether two groups have the same average. Real life: are the yields from line A and line B really different, or is it noise?

- The **p-value** is: *if* both groups came from the same process, how often would you see a gap in averages this large just by chance?
- A small p (below 0.05 by tradition) means the gap is unlikely to be chance.
- **Correction to the book:** it says a p-value near 1 means “a lot of confidence the two sets are from the same process.” That's a common misreading. A large p only means *the data didn't show a difference*. It isn't proof that there is none, since the sample might simply be too small. You'll do this properly in Week 2.
- **Small inconsistency:** the printed output shows p = 0.0218 for `a` vs `c`, but the text calls it 0.027. Random data changes every run, so both are plausible. Just know they don't match.

## 4. Matplotlib (pp 12–14)

Plotting. The book imports `matplotlib.pylab`. **Use `import matplotlib.pyplot as plt` instead.** `pylab` is the old, discouraged interface. The 3-D example still works. Today `fig.add_subplot(projection='3d')` works without importing `Axes3D`.

## 5. scikit-learn (pp 14–15)

The book trains a small neural network (`MLPClassifier`, one hidden layer of 128 neurons) on 1,797 handwritten 8×8 digits, keeps 200 for testing, and gets about 97 % accuracy. Random guessing would get 10 %.

**Why it's in a maths book:** to show the end goal early. Everything in the next chapters (probability, statistics, linear algebra, calculus) explains what happens inside that `clf.fit(...)` call.

**Two habits from this example worth keeping:**
1. Shuffle data and labels with the *same* index (`idx`), or every label ends up on the wrong image.
2. Results change from run to run (random split, random starting weights). Set a seed (`np.random.seed(0)` or `random_state=0`) when you need repeatable numbers.

## IIT Delhi PGC, Modules 1–2 (what Monday covered from the brochure)

- **Module 1, Fundamentals of Python for ML:** syntax, data types, loops and conditions, functions and classes, functional programming.
- **Module 2, Data Processing for ML:** NumPy for arrays and linear algebra, pandas for cleaning data, Matplotlib for plots, intro to scikit-learn.

Monday's CCPP notebook covered both: loading with pandas, vectorised NumPy statistics, a plot.

## Errata and changes at a glance

| Page | What the book says | What to do now |
| --- | --- | --- |
| 1–4 | old minimum versions | use the current versions in Colab / `requirements.txt` |
| 6 | 333 silently becomes 77 in uint8 | NumPy 2 raises an error; the wrap still happens with `.astype` |
| 12 | p near 1 = confident the groups are the same | a large p means no evidence of a difference, not proof of sameness |
| 12 | p “2.7 %” | printed output is 0.0218; random runs differ |
| 12–13 | `import matplotlib.pylab as plt` | `import matplotlib.pyplot as plt` |

## Knowledge check (post-learning, 5 questions)

1. `a = np.arange(12).reshape(3, 4)`. What are `a.shape` and `a[1]`?
2. What dtype does `np.array([1, 2, 3, 4.0])` get, and why?
3. What does `np.array([300]).astype('uint8')` print, and why?
4. A t-test comparing two production lines gives p = 0.02. Say in one plain sentence what that means.
5. `X` holds CCPP data with shape `(9568, 5)`. Which call gives the mean of each column, and what shape is the result?

<details>
<summary>Answers</summary>

1. `(3, 4)` and `[4 5 6 7]`: row index 1 is the second row.
2. `float64`: one element is a float, so NumPy picks a type that can hold all of them.
3. `[44]`: uint8 keeps only the lowest 8 bits, so 300 − 256 = 44.
4. If both lines really ran the same process, a gap in averages this big would show up only about 2 % of the time, so the difference is probably real.
5. `X.mean(axis=0)`, shape `(5,)`: `axis=0` collapses the rows, leaving one value per column.

</details>
