# AI/ML → LLM Engineering: a 26-week specialised programme

A self-directed, postgraduate-level programme, benchmarked against the **BITS Pilani WILP PG in AI & ML** and the **IIT Delhi PGC in ML & DL** syllabi. It runs from the maths of learning to production LLM systems, agents and MCP.

- **Runs:** Mon 30 Nov 2026 → Sun 30 May 2027 (26 weeks, about 11 h/week), then a 4–6 week capstone
- **Brochure:** [brochure/brochure.pdf](brochure/brochure.pdf) (2 pages, A4) · [HTML source](brochure/brochure.html)
- **Full curriculum:** [CURRICULUM.md](CURRICULUM.md), day by day
- **Daily brief:** emailed at 6:07 AM IST; the same run commits that day's folder here

## How each day works

| Day | Time | Format |
| --- | --- | --- |
| Mon–Fri | 90 min | 10 min pre-test · 20 min concept · 45 min hands-on · 15 min notes + post-test |
| Saturday | 3 h | Lab: a mini-project on a real dataset, ending in a one-page README |
| Sunday | 30 min | Review, redo one missed question, take next week's 10-question pre-test |

Pre-test score decides the day: **3/3** fast-track (hands-on only) · **2/3** as planned · **0–1/3** as planned + 30 min extra reading on Sunday.

Every idea gets three passes: **derive on paper → code it in NumPy → check against scikit-learn / PyTorch.**

## Repository layout

```
weekNN-<slug>/
  dayN-<weekday>-<slug>/
    README.md        theory notes for the day
    pretest.md       3 questions, answers collapsed
    exercise.ipynb   starter notebook: TODO cells, no solutions
  day6-sat-<slug>/   lab.md + lab.ipynb
  day7-sun-review/   weekly-pretest.md for next week
QUOTES.md            one quote per day
brochure/            programme brochure (PDF + HTML)
CURRICULUM.md        full 26-week plan
```

Your solutions go in the notebooks' TODO cells or a `solutions/` folder. The daily run only adds new files and updates this README and `QUOTES.md`; it never overwrites your work.

## Setup (Day 1)

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
jupyter lab
```

## 26-week index

Tick a week when its Saturday lab README is committed.

**Days committed:** Week 1 · [x] Mon · [x] Tue · [x] Wed · [x] Thu · [x] Fri · [x] Sat · [x] Sun  
**Days committed:** Week 2 · [x] Mon · [x] Tue · [x] Wed · [x] Thu · [x] Fri · [x] Sat · [x] Sun  
**Days committed:** Week 3 · [x] Mon · [x] Tue · [x] Wed · [x] Thu · [x] Fri · [x] Sat · [x] Sun  
**Days committed:** Week 4 · [x] Mon · [x] Tue · [x] Wed · [ ] Thu · [ ] Fri · [ ] Sat · [ ] Sun

| Done | Wk | Dates | Phase | Topic | Gate |
| --- | --- | --- | --- | --- | --- |
| [x] | 1 | 30 Nov – 06 Dec 2026 | 1 · Maths | Tooling and probability |  |
| [x] | 2 | 07 Dec – 13 Dec 2026 | 1 · Maths | Statistics and information theory |  |
| [x] | 3 | 14 Dec – 20 Dec 2026 | 1 · Maths | Linear algebra |  |
| [ ] | 4 | 21 Dec – 27 Dec 2026 | 1 · Maths | Calculus and optimisation |  |
| [ ] | 5 | 28 Dec – 03 Jan 2027 | 1 · Maths | The maths of neural networks | Checkpoint 1 |
| [ ] | 6 | 04 Jan – 10 Jan 2027 | 2 · Classical ML | End-to-end ML and regression |  |
| [ ] | 7 | 11 Jan – 17 Jan 2027 | 2 · Classical ML | Regularisation and classification |  |
| [ ] | 8 | 18 Jan – 24 Jan 2027 | 2 · Classical ML | SVMs, trees and ensembles |  |
| [ ] | 9 | 25 Jan – 31 Jan 2027 | 2 · Classical ML | Features, dimensionality reduction, clustering |  |
| [ ] | 10 | 01 Feb – 07 Feb 2027 | 2 · Classical ML | Probabilistic models and time series |  |
| [ ] | 11 | 08 Feb – 14 Feb 2027 | 2 · Classical ML | Text mining, recommenders, reproducibility | Checkpoint 2 |
| [ ] | 12 | 15 Feb – 21 Feb 2027 | 3 · Deep learning | PyTorch and neural network training |  |
| [ ] | 13 | 22 Feb – 28 Feb 2027 | 3 · Deep learning | Convolutional networks and computer vision |  |
| [ ] | 14 | 01 Mar – 07 Mar 2027 | 3 · Deep learning | Sequence models |  |
| [ ] | 15 | 08 Mar – 14 Mar 2027 | 3 · Deep learning | Generative models and model compression |  |
| [ ] | 16 | 15 Mar – 21 Mar 2027 | 3 · Deep learning | Attention, transformers, RL, multimodal | Checkpoint 3 |
| [ ] | 17 | 22 Mar – 28 Mar 2027 | 4 · LLM internals | LLM internals |  |
| [ ] | 18 | 29 Mar – 04 Apr 2027 | 5 · LLM engineering | LLM system design and data |  |
| [ ] | 19 | 05 Apr – 11 Apr 2027 | 5 · LLM engineering | RAG feature pipeline |  |
| [ ] | 20 | 12 Apr – 18 Apr 2027 | 5 · LLM engineering | Supervised fine-tuning |  |
| [ ] | 21 | 19 Apr – 25 Apr 2027 | 5 · LLM engineering | Preference alignment and reasoning |  |
| [ ] | 22 | 26 Apr – 02 May 2027 | 5 · LLM engineering | Evaluation and inference optimisation |  |
| [ ] | 23 | 03 May – 09 May 2027 | 5 · LLM engineering | RAG inference and deployment |  |
| [ ] | 24 | 10 May – 16 May 2027 | 5 · LLM engineering | LLMOps and structured outputs | Checkpoint 4 |
| [ ] | 25 | 17 May – 23 May 2027 | 6 · Agents & safety | Agents and MCP |  |
| [ ] | 26 | 24 May – 30 May 2027 | 6 · Agents & safety | Evals, safety, compliance | Checkpoint 5 |

## Checkpoints

| # | Week | Pass criteria |
| --- | --- | --- |
| 1 | 5 | NumPy-only MNIST MLP ≥ 97%; maths quiz ≥ 80% |
| 2 | 11 | Recommender tracked in MLflow; classical-ML quiz ≥ 80% |
| 3 | 16 | CLIP image search working; DL quiz ≥ 80% |
| 4 | 24 | CI job blocks a PR on eval regression |
| 5 | 26 | Agent passes its golden set and red-team test; capstone brief written |

Fail a checkpoint → take a buffer week on the weak topics before moving on.

## Core texts

- Kneusel, *Math for Deep Learning* — Phase 1
- Géron, *Hands-On Machine Learning* (1st ed. in hand: concepts only, code in PyTorch) — Phase 2–3
- Iusztin & Labonne, *LLM Engineer's Handbook* — Phase 4–6
- Algorithm checklist: [InfraOne ML algorithms list](https://www.infraone.ai/blog/machine-learning-algorithms-list), mapped in CURRICULUM.md → *Algorithm coverage check*
