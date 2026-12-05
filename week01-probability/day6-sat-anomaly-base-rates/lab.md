# Week 1 · Saturday lab · Anomaly base rates

**Phase 1 — Maths recap on real data** · 3 hours · Dataset: UCI Combined Cycle Power Plant (CCPP), 9,568 hourly rows · Starter notebook: [lab.ipynb](lab.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DHRUMILPARIKH/ai-ml-llm-journey/blob/main/week01-probability/day6-sat-anomaly-base-rates/lab.ipynb)

## Goal

Answer one practical question with everything from this week:

> "The control room says it's a hot hour (ambient temperature above 30 °C). How worried should we be that this is a **low-output hour** (net power below 430 MW)?"

You will define the abnormal event, estimate its **prior** (base rate) and the **conditionals** (how often the evidence shows up with and without the event), run a **Bayes update**, check it two independent ways (direct counting and **Monte Carlo** simulation), and then find where the simple maths breaks: adding a second, correlated piece of evidence.

## Why this lab matters

Every alarm, anomaly detector and classifier you will build later faces the same trap: if the abnormal event is rare, even a good signal is wrong most of the time it fires. A plant engineer who sees "hot hour" and assumes "output will be low" is confusing P(hot | low) with P(low | hot). This lab makes you measure both on real data, so the difference is something you have seen, not something you were told.

## Words used today (all taught Mon–Fri)

| Word | Meaning here |
| --- | --- |
| Event L | "low-output hour": PE < 430 MW |
| Event N | "normal hour": not L |
| Evidence H | "hot hour": AT > 30 °C |
| Evidence V | "high exhaust vacuum": V > 70 cm Hg |
| Prior P(L) | the share of all hours that are low-output, before looking at anything |
| Likelihood P(H \| L) | how often low-output hours are hot |
| Posterior P(L \| H) | how likely low output is, given that it's hot |
| Monte Carlo | estimate a probability by simulating many random draws and counting |
| Bootstrap | resample the rows with replacement many times to see how much an estimate wobbles |

## Steps

Rule for every step: **derive on paper → code in NumPy → check** (by counting, by simulation or with a library).

### Step 1 — Load and sanity-check the data (15 min)

Load CCPP. Confirm the shape is (9568, 5) with columns AT, V, AP, RH, PE and no missing values. Count exact duplicate rows (there are 41; keep them, but mention them in your README).

*Why:* like a shopkeeper counting the till before doing the accounts. A wrong row count breaks every probability after it.

### Step 2 — Define the abnormal event (15 min)

Make a boolean array `L = PE < 430`. Also try 435 and 440 MW and note the share of hours each gives (≈ 3.5 %, 13.3 %, 25.6 %).

*Why:* you can't count "delayed trains" until you decide what "delayed" means. The threshold sets the base rate, and the base rate drives everything else.

Done when: you can say in one sentence why 430 MW is a reasonable "rare but not vanishing" choice (about 1 hour in 28).

### Step 3 — Prior (10 min)

P(L) = (number of L hours) / 9,568. Expected: **336 / 9,568 = 0.0351**.

*Why:* the prior is the "how common is this at all?" number that people forget.

### Step 4 — Conditionals (20 min)

Make `H = AT > 30`. Compute P(H | L) and P(H | N) from counts.

Expected: P(H | L) = 180 / 336 = **0.536**; P(H | N) = 553 / 9,232 = **0.0599**.

Also compute the evidence P(H) with the law of total probability and check it equals the direct share of hot hours (733 / 9,568 = 0.0766).

*Why:* these are what a sensor datasheet would give you: "how often does the signal appear when the fault is there, and when it isn't?"

### Step 5 — Bayes update (25 min)

On paper first:

```
P(L | H) = P(H | L) · P(L) / [ P(H | L) · P(L) + P(H | N) · P(N) ]
         = 0.536 × 0.0351 / (0.536 × 0.0351 + 0.0599 × 0.9649)
         = 0.01881 / 0.07661 = 0.2456
```

Then in NumPy, then check by direct counting: among the 733 hot hours, 180 are low-output, and 180 / 733 = **0.2456**. They must agree exactly, because Bayes is just counting done in a different order.

Also do the odds form: likelihood ratio = 0.536 / 0.0599 = **8.94**; prior odds = 0.0351 / 0.9649 = 0.0364; posterior odds = 8.94 × 0.0364 = **0.325**, which turns back into 0.325 / 1.325 = 0.2456.

*Why:* "hot" makes low output about 7 times more likely than before (3.5 % → 24.6 %), yet three out of four hot hours are still fine. That's the base-rate lesson in one line.

### Step 6 — Confirm with Monte Carlo (30 min)

Simulate 1,000,000 hours from your model: draw L with probability P(L); then draw H with probability P(H | L) or P(H | N) depending on L. Count the share of simulated hot hours that are low-output.

Expected: about **0.244–0.247** (with seed 42 you get 0.2439). The standard error is about √(0.2456 × 0.7544 / 76,600) ≈ 0.0016, so anything within ±0.003 of 0.2456 is a match.

Then **bootstrap** the real data: resample the 9,568 rows with replacement 2,000 times and recompute P(L | H) each time. Expected 95 % interval ≈ **[0.215, 0.278]**.

*Why:* the simulation checks your algebra (does the model give back what Bayes said?). The bootstrap checks your data (with only 733 hot hours, how sure are you of 24.6 %?). Two different kinds of doubt, two different checks.

### Step 7 — Add a second piece of evidence, and watch it break (35 min)

Make `V = V > 70` (high exhaust vacuum). Compute P(V | L) = **0.458** and P(V | N) = **0.134**.

Update again, assuming the two signals are independent within each class (the "naive" chain from Friday):

```
P(L | H, V) = P(H|L) P(V|L) P(L) / [ P(H|L) P(V|L) P(L) + P(H|N) P(V|N) P(N) ]  ≈ 0.527
```

Now count directly: of the 387 hours that are both hot and high-vacuum, only 63 are low-output → **0.163**.

The naive answer is more than three times too high, and it even moves in the wrong direction (0.163 is *lower* than the hot-only 0.246). Find the reason: check conditional independence, P(H, V | L) vs P(H | L) · P(V | L) (0.1875 vs 0.2455) and the same for N (0.0351 vs 0.0080). Then compute the correlation between AT and V (**0.84**).

*Why:* two cricket commentators who both read the same scoreboard aren't two independent witnesses. Hot weather and high vacuum largely report the same thing, so multiplying them double-counts the evidence. This is the exact weakness of Naive Bayes.

### Step 8 — Base-rate sensitivity (15 min)

Keep the likelihoods fixed and vary the prior: 1 %, 3.5 %, 10 %, 30 %. Plot P(L | H) against the prior.

Expected: 0.083, 0.245, 0.498, 0.793.

*Why:* the same sensor in a different plant (or a different season) gives a very different posterior. Likelihoods travel between settings; priors don't.

### Step 9 (optional, 20 min) — Your own sensor data

If you have anonymised sensor data of your own, repeat Steps 2–6 with your own abnormal event and one signal. Never commit that data to this repo.

### Step 10 — Write the one-page README (25 min)

Use the template below in `solutions/README.md` (or your own folder).

## README template

```markdown
# Anomaly base rates on CCPP

## Problem
How likely is a low-output hour (PE < 430 MW) when it is hot (AT > 30 °C)?

## Data
UCI CCPP, 9,568 hourly rows, 5 columns; 41 duplicate rows kept. Threshold choices: ...

## Method
Prior from counts → conditionals → Bayes (and odds form) → checked by direct counting,
Monte Carlo (1M draws) and bootstrap (2,000 resamples). Second signal: V > 70.

## Results
| Quantity | Value |
| --- | --- |
| P(L) | |
| P(H | L), P(H | N) | |
| P(L | H) Bayes / direct / Monte Carlo | |
| 95 % bootstrap interval | |
| P(L | H, V) naive / direct | |

## What failed and why
(the naive two-signal update; conditional-independence check; correlation)

## What I'd do next
```

## Success criteria

- [ ] P(L), P(H | L), P(H | N) match the expected values to 3 decimals.
- [ ] Bayes, direct counting and Monte Carlo agree for P(L | H) (Monte Carlo within ±0.003).
- [ ] You report a bootstrap 95 % interval and say in words what it means.
- [ ] You show the naive two-signal update is wrong and explain why with numbers (conditional-independence check and correlation).
- [ ] Base-rate plot done, with one sentence on what it shows.
- [ ] One-page README written: problem, method, metric, result, what failed.
- [ ] Knowledge check taken: [knowledge-check.md](knowledge-check.md).

## Free references

- UCI CCPP dataset page: https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant
- Seeing Theory (Brown University), "Bayesian inference" chapter: https://seeing-theory.brown.edu/
- 3Blue1Brown, "Bayes theorem, the geometry of changing beliefs": https://www.youtube.com/watch?v=HZGCoVF3YvM
