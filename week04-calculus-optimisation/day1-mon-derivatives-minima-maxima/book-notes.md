# Book notes · Week 4 · Monday · Derivatives, minima and maxima

You don't need to open the book. Each section is explained below in plain words, in the book's order. Every worked derivative was re-checked with SymPy, and every number in Python.

**Kneusel, *Math for Deep Learning*, Ch 7 "Differential Calculus", printed pp 164–181 (PDF viewer pp 192–209).** For this book, PDF page = printed page + 28. The chapter opens on printed p 163. Partial derivatives start halfway down p 181: that is Tuesday.

**BITS C1 maths** is listed for today as a course name only; the brochure itself was not available to read.

## Sections

### 1. Chapter opening (p 163)

**The idea.** Calculus has two halves. *Differential* calculus is about rates of change; *integral* calculus is about areas under curves. The book uses only the first half, because training a network means adjusting weights with gradient descent, and gradient descent runs on derivatives that backpropagation computes.

**Analogy.** Differential = reading the speedometer. Integral = adding up the speedometer readings to get the distance.

**Why it matters for ML.** This chapter supplies the tool that every training algorithm uses.

### 2. Slope (pp 164–165)

**The idea.** A line is y = mx + b: b is where it starts, m is the slope, (y₁ − y₀) / (x₁ − x₀). On a curve the slope changes from place to place. A **secant** line through two points gives an average slope; slide the points together and it becomes the **tangent** at one point. Where the tangent is horizontal, the curve has a **stationary point**.

**The book's example, checked.** Figure 7-1 shows a wavy curve. Coming towards the valley near x = 0.3 from the left, the slope is negative and fading; past it, positive and growing; at the bottom, zero. The hilltop works the same way in reverse. The text puts the hilltop near x = −0.8, but the plot shows it near −0.67 (see errata).

**Analogy.** An auto meter: b is the fixed starting charge, m is the rupees per km.

**Why it matters for ML.** "Find where the slope is zero" is how you find the best weight.

### 3. Derivatives: a formal definition (pp 165–167)

**The idea.** Write the second point as x₀ + h. The slope of the secant is (f(x₀ + h) − f(x₀)) / h (from Eq 7.1). Let h → 0 and you get the derivative (Eq 7.2). It is itself a function: feed it any x and it returns the slope there. So it has its own derivative, f″, and so on.

**Notation.** f′(x) is Lagrange's, dy/dx is Leibniz's, and a dot over f is Newton's, used for time. All mean the same thing.

**The book's example.** Position → velocity → acceleration: f, f′, f″. A speed of 30 miles per hour is a derivative said in words.

**Analogy.** Your bank balance, the money coming in per month, and the size of your raise.

**Why it matters for ML.** The book says it plainly: we want to know how changing one parameter changes the loss.

### 4. Basic rules: constant, power, sum (pp 167–169)

**The idea.** A constant never changes, so its derivative is 0. For a power, bring the exponent down and reduce it by one: (axⁿ)′ = n a xⁿ⁻¹. Sums are done term by term.

**The book's examples, checked.** (x³)′ = 3x² ✓. (√x)′ = 1 / (2√x) ✓. (0.1x^0.07)′ = 0.007 / x^0.93 ✓. (3x⁴ − 2x² + 3x + 4)′ = 12x³ − 4x + 3 ✓. (x⁵ − 7x² + 42)′ = 5x⁴ − 14x ✓.

**Analogy.** A bill with a delivery fee: the fee doesn't depend on how many items you buy, so it vanishes when you ask "how much does one more item cost?"

**Why it matters for ML.** MSE as a function of one weight is a polynomial of degree 2, so these three rules are enough for today's hands-on.

### 5. Product and quotient rules (pp 169–170)

**The idea.** For a product, let one factor change while the other waits, then swap, and add: f′g + fg′. For a quotient: (f′g − fg′) / g².

**The book's examples, checked.** ((x² − 4)(3x + 3))′ = 9x² + 6x − 12 ✓. ((x − 3)(4x + 5))′ = 8x − 7 ✓. ((2x + 2)(x² − x − 3))′ = 6x² − 8 ✓. ((5x − 3) / (2x + 1))′ = 11 / (2x + 1)² ✓.

**The last example is wrong.** For (x² + 2x − 3) / (x³ − 9) the book's first line is right, but the simplified line has lost a minus sign. The top is (2x + 2)(x³ − 9) − (x² + 2x − 3)(3x²) = −x⁴ − 4x³ + 9x² − 18x − 18, so the answer is **−**(x⁴ + 4x³ − 9x² + 18x + 18) / (x³ − 9)². Test at x = 1: the book's version gives 32 / 64 = +0.5, but the function falls there (0 at x = 1, −0.053 at x = 1.1). The true slope is −0.5. You will catch this yourself in Step 2 of the hands-on.

**Analogy.** Shop income = price × customers. If both change, income changes for two reasons, and you add the two.

**Why it matters for ML.** Attention scores and gates multiply two things that both depend on the weights.

### 6. The chain rule (pp 170–172)

**The idea.** When one function sits inside another, multiply the outer slope (taken at the inner value) by the inner slope: f′(g(x)) · g′(x).

**The book's examples, checked.** ((x² + 2x + 3)²)′ = 4(x + 1)(x² + 2x + 3) ✓. (2(4x − 5)² + 3)′ = 16(4x − 5) ✓; the book expands the square and gets the same answer. (1 / (3x²))′ = −2 / (3x³) ✓, by both the quotient rule and the chain rule. Two routes to one answer is the best check on paper.

**Analogy.** Gears: if the pedal gear turns the middle gear 3 times per turn, and that turns the wheel twice, one pedal turn gives 3 × 2 = 6 wheel turns.

**Why it matters for ML.** A network is a function inside a function inside a function. Backpropagation is the chain rule with good bookkeeping.

### 7. Trigonometric functions (pp 172–175)

**The idea.** (sin x)′ = cos x; (cos x)′ = −sin x; (tan x)′ = sec² x, where sec x = 1 / cos x. The rest of the section applies the chain rule twice in a row.

**The book's examples, checked.** (sin(x³ − 3x))′ = 3(x² − 1) cos(x³ − 3x) ✓. (sin²(x³ − 3x))′ = 6(x² − 1) sin(x³ − 3x) cos(x³ − 3x) ✓: three layers, so three factors. (sin³x / cos x)′ = 2 sin²x + tan²x ✓.

**Analogy.** A child on a swing: position is a sine. Speed is greatest at the bottom and zero at the top of each swing: that is the cosine.

**Why it matters for ML.** Sines and cosines appear in positional encodings for transformers and in daily or yearly cycles as features. For now, take the double chain rule from this section; you don't need to memorise the rest.

### 8. Exponentials and logarithms (pp 175–177)

**The idea.** eˣ is its own derivative. For another base, aˣ = e^(x ln a), so (aˣ)′ = aˣ ln a. For logs, (ln x)′ = 1 / x and (log_b x)′ = 1 / (x ln b). With an inner function, multiply by g′(x). Table 7-1 (p 177) collects all the rules.

**Numbers to make it concrete.** Slope of 2ˣ at x = 3: 8 × ln 2 = 5.545 (measured with h = 0.001: 5.547 ✓). Slope of log₁₀x at x = 100: 1 / (100 × 2.3026) = 0.00434.

**Analogy.** eˣ is money growing with continuous interest: the more you have, the faster it grows. ln x is learning a language: the first 100 words help a lot, the next 100 less.

**Why it matters for ML.** Sigmoid and softmax use eˣ; cross-entropy uses ln. Their derivatives come from this page.

### 9. Minima and maxima (pp 177–181)

**The idea.** At a minimum the slope goes − → 0 → +. At a maximum it goes + → 0 → −. If the sign is the same on both sides, it is neither: x³ at 0 is the example (Figure 7-2). Shortcut: f″ > 0 means minimum, f″ < 0 means maximum, f″ = 0 means "check the neighbours".

**Example 1, checked.** f = x³ − 2x + 4. f′ = 3x² − 2 = 0 → x = ±√6 / 3 = ±0.8165. f″ = 6x: at −0.8165 it is −4.90 → maximum (f = 5.089); at +0.8165 it is +4.90 → minimum (f = 2.911) ✓.

**Example 2, checked.** f = x⁵ − 2x³ + x + 2. f′ = 5x⁴ − 6x² + 1. Put u = x²: 5u² − 6u + 1 = 0 → u = 1 or 1/5 → x = ±1, ±0.4472.

| x | f(x) | f″(x) = 20x³ − 12x | Type |
| --- | --- | --- | --- |
| −1 | 2 | −8 | maximum |
| −0.4472 | 1.714 | +3.578 | minimum |
| 0.4472 | 2.286 | −3.578 | maximum |
| 1 | 2 | +8 | minimum |

**The closing point (p 181).** Often you can't solve f′ = 0 at all; a neural network's loss is one such case. You can still use the slope as a pointer and move step by step towards the low point. That is gradient descent.

**Analogy.** Walking in fog: you can't see the valley, but your feet can tell which way is down.

**Why it matters for ML.** This is training in one sentence.

## Errata and outdated code

These pages contain no program code, so there are no outdated library calls today.

| Page (printed / PDF) | What the book says | What is correct |
| --- | --- | --- |
| **170 / 198** | Derivative of (x² + 2x − 3) / (x³ − 9) simplifies to (x⁴ + 4x³ − 9x² + 18x + 18) / (x³ − 9)² | **Minus sign missing:** −(x⁴ + 4x³ − 9x² + 18x + 18) / (x³ − 9)². At x = 1 the true slope is −0.5, not +0.5 (SymPy and finite differences agree) |
| 163 / 191 | "Issac Newton" | **Isaac** Newton |
| 164 / 192 | Going from x₁ to x₀ changes y by m(x₁ − x₀) | That is the change going from x₀ **to** x₁. The other way it is m(x₀ − x₁) |
| 165, 178 / 193, 206 | The maximum in Figure 7-1 is near x = −0.8 | The printed plot peaks near **−0.67** (read off the axis). The minimum near 0.3 is right |
| 167 / 195 | "Many functions" end up with a constant derivative if you keep differentiating | True for **polynomials**. eˣ, sin x, ln x and the sigmoid never do |
| 175 / 203 | A step reads sin²( 1 / cos²(x) ) | An (x) is missing: sin²**(x)** · 1 / cos²(x). The final answer is right |
| 175 / 203 | The rule for aˣ holds for a real number a | It needs **a > 0** (ln a must exist). Likewise ln x needs x > 0, and a log base needs b > 0, b ≠ 1 |
| 178 / 206 | The global minimum is the lowest of all the minima | Only if one exists. The book's own x³ − 2x + 4 has a local minimum of 2.911 but no global one: f(−3) = −17, and it keeps falling |
| 178 / 206 | Stationary points that are neither are inflection points | An inflection point is where the **bend** f″ changes sign; the slope there needn't be zero. x³ − 2x + 4 has one at x = 0, where the slope is −2 |

**What today adds beyond the book:** numerical derivatives (forward and central differences, and how to choose h), checking the edges of the allowed range, points where no derivative exists, and all of it applied to a real loss curve on power-plant data.
