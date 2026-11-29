# AI/ML → LLM Engineering: 26-Week Daily Curriculum

Created 27 Nov 2026 · Dhrumil Parikh · Live version: [Claude Docs](https://claude.ai/artifact/NUzCURoLQH4Q9ExEYFBtra)

## How this plan works

It's 26 weeks at about 11 hours a week: Maths first (weeks 1–5), then classical ML, deep learning, LLMs and LLM engineering, and agents last. The capstone is left open for when you ask.

**Time budget (assumed for a full-time job; adjust if you have more time):**

| Day | Time | Format |
| --- | --- | --- |
| Mon–Fri | 90 min | 10 min pre-test · 20 min concept · 45 min hands-on in a notebook · 15 min notes + post-test |
| Saturday | 3 h | Weekly lab: a mini-project on a real dataset that uses everything from the week |
| Sunday | 30 min | Review notes, redo one failed quiz question, push the notebook to GitHub |

**Source codes used in the daily tables:**

| Code | Source | Role in the plan |
| --- | --- | --- |
| **MDL** | Kneusel, *Math for Deep Learning* (Ch 1–11) | Spine of the Maths phase; Ch 9–11 come back in Deep Learning |
| **HOML** | Géron, *Hands-On ML with Scikit-Learn & TensorFlow* (your copy is the **1st ed., TF 1.x**) | Spine of classical ML (Ch 1–8, still excellent). For DL read the concepts only and write the code in **PyTorch**. Skip the TF-1 code in Ch 9 and 12 |
| **LEH** | Iusztin & Labonne, *LLM Engineer's Handbook* (Ch 1–11) | Spine of LLM engineering: RAG, SFT, DPO, evals, inference, LLMOps |
| **BITS** | BITS Pilani WILP PG in AI & ML brochure (Courses 1–6) | Topic checklist: maths foundations, SVM duality, EM, HMM, Apriori, text mining, recommenders |
| **IITD** | IIT Delhi CEP PGC in ML & DL brochure (Modules 1–10) | Topic checklist: optimisers (Adam/RMSProp/KKT), VAE/GAN/diffusion, transformers, distillation, CV/speech/NLP |
| **GAP** | Topics added after research (next sections) | Agents, MCP, evals, safety, modern tooling |

**Rules for every session:**

1. Derive it on paper, then code it in NumPy from scratch, then check it against the library (scikit-learn / PyTorch). That's three passes per idea.
2. Use real data only, no toy arrays after week 1. Where you can, use anonymised plant or sensor data from your own work alongside the public datasets.
3. Each Saturday lab ends with a one-page README covering the problem, method, metric, result and what failed.
4. Stack: Python 3.12, uv, Jupyter/VS Code, NumPy, pandas, SciPy, scikit-learn, PyTorch, Hugging Face, MLflow, Docker, Git. Use free Colab/Kaggle GPUs for the deep learning and LLM weeks.

## Knowledge check before every topic

Every topic starts with a test of what you already know. That way the time goes to your gaps, not to things you've already mastered. The same questions come back after the topic, and the difference between the two scores shows what you actually learned.

| Level | When | Format | Time | How to get it |
| --- | --- | --- | --- | --- |
| Phase diagnostic | Monday before a phase starts (Wk 1, 6, 12, 17, 18, 25) | 20 questions: 10 concept, 5 derive on paper, 5 write or read code | 45 min | Ask Claude: "pre-test Phase N" |
| Weekly pre-test | Sunday before the week | 10 questions, 2 per weekday topic | 15 min | Ask Claude: "pre-test Week N" |
| Daily warm-up | First 10 min of each session | 3 questions: 1 concept, 1 calculation, 1 predict-the-output | 10 min | Ask Claude: "warm-up Week N Day" |

**What the score decides:**

| Pre-test score | Means | What you do that day |
| --- | --- | --- |
| 80% or more | You already know it | Fast-track: skip the reading, do only the hands-on task, and give the saved time to your weakest topic |
| 50–79% | Partly known | Run the session as planned |
| Under 50% | A real gap | Run the session as planned, add 30 min of foundation reading on Sunday, and retake the pre-test after the week |

A fast-tracked topic still needs its hands-on task and its Saturday lab. Knowing the theory isn't the same as being able to build it.

**Score log** (fill in as you go; Phase 1 rows shown, add rows per week):

| Week | Pre-test % | Post-test % | Days fast-tracked | Weakest topic |
| --- | --- | --- | --- | --- |
| Phase 1 diagnostic |  |  | — |  |
| 1 |  |  |  |  |
| 2 |  |  |  |  |
| 3 |  |  |  |  |
| 4 |  |  |  |  |
| 5 |  |  |  |  |

## Roadmap at a glance

See the roadmap table in [README.md](README.md#26-week-index) or the live doc.

You only move to the next phase after passing its checkpoint. Phase 1 is the Maths recap you asked to do first, and every later phase reuses its notebooks.

## Gap analysis: what the 5 sources miss

The five sources cover the 2017–2024 core well: maths, classical ML, CNN/RNN/transformers, RAG, fine-tuning and LLMOps. They are thin on what 2026 hiring checks most: **agents and tool use, MCP, evals as a discipline, LLM security, and modern PyTorch tooling**. Current 2026 roadmaps point the same way. DeepLearning.AI's skills map lists building and deploying AI apps, software engineering fundamentals and coding agents as core skills ([source](https://www.deeplearning.ai/the-batch/the-ai-engineering-skills-map)). MCP is now under the Linux Foundation's Agentic AI Foundation and is the default way agents connect to tools ([source](https://www.secondtalent.com/occupations/mcp-engineer/)). Your HOML copy is also two editions old: Géron published a **Scikit-Learn and PyTorch** edition in Oct 2025 ([source](https://oreilly.com/library/view/hands-on-machine-learning/9798341607972/)).

| # | Missing or weak topic | Why it matters | Covered by | Added in |
| --- | --- | --- | --- | --- |
| 1 | Information theory: entropy, cross-entropy, KL, mutual information | Every loss function and LLM metric (perplexity) is built on it. MDL skips it, BITS only touches KL for EM | none fully | Wk 2 |
| 2 | MLE vs MAP, Bayesian view of regularisation | Explains why L2 = Gaussian prior and why cross-entropy is the right loss | IITD (names only) | Wk 3 |
| 3 | Numerical stability: log-sum-exp, float16/bf16, conditioning | Underlies softmax NaNs, mixed precision and quantisation | none | Wk 4, Wk 22 |
| 4 | Constrained optimisation: Lagrange, KKT, convexity | Needed for SVM duality and RLHF/DPO constraints | BITS, IITD (no book) | Wk 4 |
| 5 | Automatic differentiation: building a mini-autograd | Turns backprop from a formula into code you own | HOML App. D (theory) | Wk 5 |
| 6 | Modern gradient boosting: LightGBM, CatBoost | Still the best choice for tabular and plant data | BITS (XGBoost only) | Wk 8 |
| 7 | Explainability: SHAP, permutation importance, PDP | Needed in regulated and industrial settings | none | Wk 8 |
| 8 | Time-series forecasting and anomaly detection (lags, ARIMA basics, Isolation Forest, backtesting) | Matches your plant/process data work; sources only offer HMM | BITS (HMM) | Wk 10 |
| 9 | Experiment tracking and reproducibility (MLflow, DVC, seeds) | Hiring assumes it; LEH uses Comet/ZenML | LEH (partly) | Wk 11 |
| 10 | PyTorch as the main framework (HOML 1st ed. uses TF 1.x) | PyTorch is in the top skills on 2026 AI engineer job posts | IITD (demos) | Wk 12 on |
| 11 | Transformer internals: tokenisation (BPE), positional encodings/RoPE, KV cache, building a mini-GPT | You cannot debug LLMs without these | IITD (overview) | Wk 17 |
| 12 | Parameter-efficient fine-tuning at depth: LoRA/QLoRA maths, Unsloth/TRL | LEH covers the practice; the low-rank maths ties back to SVD | LEH | Wk 20 |
| 13 | Structured outputs, function calling, prompt and context engineering | Every production LLM feature depends on them | none | Wk 24 |
| 14 | Agents: ReAct, planning, memory, multi-agent, LangGraph | Agents are now real products, not just demos | none | Wk 25 |
| 15 | Model Context Protocol (MCP): servers, clients, tools/resources/prompts, security | The standard integration layer for agents in 2026 | none | Wk 25 |
| 16 | Evals as a discipline: golden sets, LLM-as-judge, regression evals, tracing (Langfuse/Phoenix) | Teams decide whether to ship based on evals | LEH Ch 7 (partly) | Wk 22, 26 |
| 17 | LLM security and safety: prompt injection, guardrails, PII, OWASP LLM Top-10 | Hiring checklists list access control, guardrails and auditability | none | Wk 26 |
| 18 | Reasoning models and RL for LLMs (GRPO, RLVR basics) | Explains how current frontier models are trained | HOML Ch 16 (classic RL only) | Wk 21 |
| 19 | Multimodal: CLIP, vision-language models, Whisper | Covers IITD's CV and speech modules in modern form | IITD (overview) | Wk 16 |
| 20 | Data-privacy compliance in ML (India DPDP Act) | Needed for client-facing AI in India | none | Wk 26 |

This plan drops HMM-based POS tagging and RCNN-era detection to one session each. The industry has moved on, but both still appear in the BITS exams.

## Algorithm coverage check

Of the 29 algorithm groups in InfraOne's list, the plan covers 27 ([source](https://www.infraone.ai/blog/machine-learning-algorithms-list), checked 29 Nov 2026). The 6 that were only partly covered (SVR, FP-growth, exponential smoothing and naive baselines, SARSA, actor-critic, PPO for control) are now steps in the Week 8, 10 and 16 hands-on. Two low-priority groups are left out.

| Algorithm (InfraOne list) | Where in this plan |
| --- | --- |
| Linear and polynomial regression | Wk 3 (closed form), Wk 6 Fri |
| Ridge, Lasso | Wk 7 Mon |
| Logistic regression | Wk 7 Thu |
| kNN, Naive Bayes | Wk 7 Fri |
| SVM | Wk 8 Mon–Tue |
| Support vector regression (SVR) | Wk 8 Tue (added) |
| Decision trees | Wk 8 Wed |
| Random forest, gradient boosting, XGBoost/LightGBM/CatBoost | Wk 8 Thu–Fri |
| PCA, t-SNE, UMAP | Wk 9 Wed |
| K-means | Wk 9 Thu |
| Hierarchical clustering, DBSCAN | Wk 9 Fri |
| Gaussian mixture models | Wk 10 Mon |
| Apriori | Wk 10 Tue |
| FP-growth | Wk 10 Tue (added) |
| ARIMA | Wk 10 Thu |
| Exponential smoothing, naive forecast baseline | Wk 10 Thu (added) |
| Isolation Forest, anomaly detection | Wk 10 Fri |
| Collaborative filtering, matrix factorisation | Wk 11 Thu |
| Neural networks | Wk 12 on |
| CNNs | Wk 13, 1-D CNN Wk 14 |
| Autoencoders | Wk 15 |
| Q-learning, SARSA | Wk 16 Wed (SARSA added) |
| Policy gradients, actor-critic | Wk 16 Wed–Thu (actor-critic added) |
| Deep Q-networks | Wk 16 Thu |
| PPO | Wk 16 Thu for control (added), Wk 21 for RLHF |
| Transformers for text classification | Wk 17 on |
| Self-supervised learning (next-token prediction) | Wk 17 mini-GPT |
| Content-based filtering, learning-to-rank, neural recommenders | Not in plan (low priority) |
| Semi-supervised learning (pseudo-labelling) | Not in plan (low priority) |

## Phase 1 — Maths recap on real data (Weeks 1–5)

Goal: by week 5 you can derive and code, in NumPy only, every equation that trains a neural network, all on real datasets. The main dataset is the **UCI Combined Cycle Power Plant (CCPP)**: 9,568 hourly rows with temperature, pressure, humidity, vacuum and power output. It is close to the process data you work with. Swap in your own anonymised plant data whenever you can.

### Week 1 — Tooling and probability

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Environment setup; NumPy, pandas, Matplotlib refresh | MDL Ch 1; IITD M1–M2 | Load CCPP; vectorised mean/std; no Python loops allowed |
| Tue | Sample spaces, sum and product rules | MDL Ch 2 (pp 46–60) | Titanic: P(survive), P(survive \| class); check the rules from counts |
| Wed | Joint and marginal probability, independence | MDL Ch 2 (pp 60–67) | Titanic crosstab → joint table → marginals; test P(A,B) vs P(A)·P(B) |
| Thu | Distributions: Bernoulli, binomial, Poisson, normal | MDL Ch 3 (pp 69–87) | Fit a normal to CCPP temperature (QQ plot); fit a Poisson to hourly event counts |
| Fri | Bayes' theorem | MDL Ch 3 (pp 87–93); BITS C3 probability | Breast-cancer Wisconsin: P(malignant \| feature bin) by hand |
| Sat | **Lab:** anomaly base rates | — | Define an "abnormal" event on CCPP/plant data; estimate priors and conditionals; Bayes update; confirm with Monte Carlo |

### Week 2 — Statistics and information theory

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Data types, summary statistics, quantiles, box plots | MDL Ch 4 (pp 96–111) | CCPP: robust stats (median, IQR), outlier flags |
| Tue | Missing data, covariance, Pearson vs Spearman correlation | MDL Ch 4 (pp 111–120); BITS C2 statistics | Inject 10% gaps; compare mean/median/KNN imputation; covariance matrix by hand |
| Wed | Hypothesis tests, t-test, p-values, confidence intervals | MDL Ch 4 (pp 120–130); BITS C1 statistics | Public A/B marketing dataset: t-test vs bootstrap CI |
| Thu | Sampling, CLT, bootstrap, chi-square | BITS C1 | Simulate the CLT from skewed real data; chi-square test on Titanic |
| Fri | **GAP:** entropy, cross-entropy, KL, mutual information | Free: Bishop *PRML* §1.6 or Cover & Thomas Ch 2 | Mutual information of Titanic features vs target; KL between two months of CCPP (drift check) |
| Sat | **Lab:** statistical EDA report | — | Full EDA + tests + drift on CCPP or the UCI household-power dataset; 1-page README |

### Week 3 — Linear algebra

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Scalars, vectors, matrices, tensors, broadcasting | MDL Ch 5 | MNIST as an (N, 28, 28) tensor; image ops as matrix ops |
| Tue | Dot product, norms, distance metrics, cosine similarity | MDL Ch 6 (pp 172–181) | TF-IDF vectors of 20 Newsgroups, cosine nearest neighbours; L2 vs Mahalanobis on CCPP |
| Wed | Determinant, inverse, rank, solving Ax = b | MDL Ch 6 (pp 156–169); BITS C1 maths | CCPP regression via normal equations with `np.linalg.solve`; condition number |
| Thu | Eigenvalues/eigenvectors and PCA | MDL Ch 6 (pp 169–185); BITS C2 PCA | PCA from scratch on the Wine or plant multi-sensor data; check against sklearn |
| Fri | SVD, pseudoinverse, low-rank approximation | MDL Ch 6 (pp 185–189); IITD M3 | SVD image compression at ranks 5/20/50; note: low-rank = the idea behind LoRA |
| Sat | **Lab:** linear algebra regression + **GAP** MLE/MAP | — | Predict CCPP power by pinv; derive least squares = Gaussian MLE and ridge = MAP with a Gaussian prior; confirm numerically |

### Week 4 — Calculus and optimisation

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Derivatives, minima and maxima | MDL Ch 7 (pp 192–209); BITS C1 maths | Plot MSE vs one weight on CCPP; numerical derivative at each point |
| Tue | Partial derivatives and gradients | MDL Ch 7 (pp 209–219) | Analytic gradient of multivariate MSE; check with finite differences |
| Wed | Matrix calculus: formulas and identities | MDL Ch 8 (pp 222–233) | Derive the gradients of ‖Xw − y‖² and logistic loss in matrix form; verify |
| Thu | Jacobians, Hessians, convexity, second-derivative test | MDL Ch 8 (pp 233–248); BITS convexity; IITD Hessian/PD | Hessian = 2XᵀX on CCPP; eigenvalues show convexity; condition number shows why scaling matters |
| Fri | **GAP:** Lagrange multipliers, KKT; log-sum-exp stability | BITS C3 optimisation; IITD M3 KKT | `scipy.optimize` load dispatch with a capacity constraint; stable softmax vs naive (watch the overflow) |
| Sat | **Lab:** gradient descent from scratch | BITS C1 GD/SGD | Batch, mini-batch and SGD on CCPP (linear) and breast cancer (logistic); match closed form; learning-rate sweep plots |

### Week 5 — The maths of neural networks

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Data flow in dense and convolutional networks | MDL Ch 9 | NumPy forward pass of a 2-layer MLP on MNIST; a hand-written 2-D convolution |
| Tue | Backpropagation by hand, chain rule | MDL Ch 10 (pp 272–282) | Hand-compute gradients of a 2-2-1 network; gradient check |
| Wed | Backprop for dense nets, computational graphs | MDL Ch 10 (pp 282–297); HOML App. D | **GAP:** build a \~100-line mini-autograd (scalar `Value` class) |
| Thu | SGD, momentum, Nesterov | MDL Ch 11 (pp 300–325) | NumPy MLP on MNIST: SGD vs momentum loss curves |
| Fri | AdaGrad, RMSProp, Adam | MDL Ch 11 (pp 325–331); IITD M3 | Implement Adam; compare with `torch.optim.Adam` on the same task |
| Sat | **Lab + checkpoint 1** | — | NumPy-only MNIST MLP, ≥ 97% test accuracy; 20-question maths quiz (pass mark 80%) |

## Phase 2 — Classical ML (Weeks 6–11)

Goal: take any tabular, text or transaction dataset end to end, from framing the problem to a tracked, explained model. HOML Part I is the spine; BITS Courses 1–5 set the topic list.

### Week 6 — End-to-end ML and regression

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | The ML landscape: types, main challenges, testing | HOML Ch 1; IITD M4 | Write a problem-framing sheet for 3 use cases from your work |
| Tue | End-to-end project: framing, stratified train/test split | HOML Ch 2 (pp 55–75) | California housing: stratified split by income band |
| Wed | Data prep: pipelines, ColumnTransformer, scaling, encoding | HOML Ch 2 (pp 75–95); BITS C2 preprocessing | A reusable sklearn `Pipeline` with custom transformers |
| Thu | Cross-validation, grid and random search | HOML Ch 2 (pp 95–103) | 5-fold CV and RandomizedSearchCV on housing |
| Fri | Linear and polynomial regression, bias-variance | HOML Ch 4 (pp 129–150); BITS C1 model accuracy | Learning curves; choose the polynomial degree by CV |
| Sat | **Lab:** CCPP power prediction | — | Full pipeline + CV + RMSE/MAE, compared with your week-3 closed form |

### Week 7 — Regularisation and classification

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Ridge, Lasso, Elastic Net, early stopping | HOML Ch 4 (pp 150–160); BITS C1 overfitting | Ridge vs Lasso vs no regularisation case study on housing |
| Tue | Interpreting regression: coefficients, p-values | BITS C1 interpretability | `statsmodels` OLS summary on CCPP; read every line |
| Wed | Classification metrics: confusion matrix, precision/recall, ROC/AUC | HOML Ch 3; BITS C3 kNN metrics | MNIST binary "5 vs not-5"; PR and ROC curves |
| Thu | Logistic and softmax regression, cross-entropy | HOML Ch 4 (pp 160–168); BITS C3 logistic | Derive the gradient again (week 4) and code it; check against sklearn |
| Fri | kNN, Naive Bayes, Bayesian decision theory | BITS C3; IITD M5 | Spam (UCI SMS) with Naive Bayes; find the best k for kNN |
| Sat | **Lab:** credit default | — | UCI Default of Credit Card Clients: pick the threshold with a cost matrix |

### Week 8 — SVMs, trees and ensembles

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Linear and soft-margin SVM | HOML Ch 5 (pp 169–180) | Breast cancer: effect of C and scaling |
| Tue | Kernels, SVM dual, KKT | HOML Ch 5 (pp 180–190), App. C; BITS C3 SVM | RBF vs polynomial kernels; tie the dual back to week 4 KKT; SVR on CCPP |
| Wed | Decision trees: entropy, Gini, pruning | HOML Ch 6; BITS C3 trees | Write ID3 from scratch on a small dataset; compare with sklearn |
| Thu | Bagging, Random Forest, AdaBoost, gradient boosting | HOML Ch 7 | Out-of-bag score; feature importance on housing |
| Fri | **GAP:** XGBoost, LightGBM, CatBoost; SHAP explanations | Library docs; SHAP docs | Tune LightGBM with Optuna; SHAP summary and dependence plots |
| Sat | **Lab:** imbalanced fraud detection | BITS C3 class imbalance | Kaggle credit-card fraud: class weights vs SMOTE; PR-AUC; SHAP report |

### Week 9 — Features, dimensionality reduction, clustering

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Feature creation, binning, encoding, web scraping | BITS C2 | Scrape a public table with `requests` + BeautifulSoup; build features from it |
| Tue | Feature selection: filter, wrapper, embedded | BITS C2 | Mutual information vs RFE vs L1 on credit default |
| Wed | PCA, kernel PCA, LLE; t-SNE/UMAP visualisation | HOML Ch 8; BITS C2 visualisation | MNIST in 2-D with PCA vs t-SNE vs UMAP |
| Thu | K-means, mini-batch K-means, initialisation, silhouette | BITS C4 | Image colour quantisation with K-means |
| Fri | Hierarchical clustering, DBSCAN, cluster validity | BITS C4 | DBSCAN for outliers on CCPP; dendrogram |
| Sat | **Lab:** customer segmentation | — | UCI Online Retail II: RFM features → clusters → business summary of each segment |

### Week 10 — Probabilistic models and time series

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Gaussian mixtures and the EM algorithm (Jensen, KL) | BITS C4 EM | Code EM for a 2-component GMM; compare with sklearn |
| Tue | Association rules: Apriori, support, confidence, lift | BITS C4 | Market-basket rules on Online Retail II; Apriori vs FP-growth runtime |
| Wed | Markov chains, HMM, forward-backward, Viterbi | BITS C4 HMM | Viterbi from scratch on a machine-state sequence |
| Thu | **GAP:** forecasting: stationarity, lag features, ARIMA basics, backtesting | Hyndman, *Forecasting: Principles and Practice* (free online) Ch 1–9 | UCI household power: naive baseline, exponential smoothing, ARIMA vs LightGBM on lags, with walk-forward backtest |
| Fri | **GAP:** anomaly detection: Isolation Forest, one-class SVM, residual alarms | sklearn docs | Numenta Anomaly Benchmark (NAB) or your plant data |
| Sat | **Lab:** forecast + alarm system | — | Forecast a sensor and raise alarms when residuals pass 3σ; precision of the alarms |

### Week 11 — Text mining, recommenders, reproducibility

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | IR pipeline, inverted index, TF-IDF, cosine ranking | BITS C5 | Build a mini search engine over 20 Newsgroups |
| Tue | POS tagging (one session), classical sentiment analysis | BITS C5 | IMDB sentiment with TF-IDF + logistic regression |
| Wed | Topic modelling with LDA (Dirichlet, multinomial) | BITS C5 | LDA on news articles; label the topics |
| Thu | Recommenders: user/item CF, matrix factorisation via SVD | BITS C5; MDL Ch 6 SVD | MovieLens 100k: item-CF vs SVD; RMSE and precision@k |
| Fri | **GAP:** MLflow tracking, DVC, seeds, model cards | HOML App. B checklist; MLflow docs | Put every experiment from this week into MLflow |
| Sat | **Lab + checkpoint 2** | — | MovieLens recommender, fully tracked in MLflow; classical-ML quiz (pass mark 80%) |

## Phase 3 — Deep learning in PyTorch (Weeks 12–16)

Goal: train, debug and compare dense, convolutional, sequence, generative and attention models, and know when a neural net beats gradient boosting and when it does not. Read HOML Part II for the concepts and write all code in PyTorch. IITD Module 7 sets the topic list.

### Week 12 — PyTorch and neural network training

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | **GAP:** PyTorch tensors, autograd, `nn.Module` | PyTorch "Learn the Basics" tutorial | Rebuild your week-5 MLP in PyTorch; compare gradients with your mini-autograd |
| Tue | Perceptron, MLP, activations, loss functions | HOML Ch 10; IITD M6; BITS C6 ANN | Fashion-MNIST MLP |
| Wed | Training loop, DataLoader, GPU, checkpoints | PyTorch docs | A reusable `train()` that logs to MLflow |
| Thu | Xavier/He initialisation, vanishing gradients, batch norm | HOML Ch 11 (pp 299–320) | Plot activation histograms per layer with and without BN |
| Fri | Dropout, weight decay, early stopping, LR schedules | HOML Ch 11 (pp 320–338); BITS C6 regularisation | One-cycle LR vs constant LR |
| Sat | **Lab:** MLP vs LightGBM on CCPP | — | An honest comparison on tabular data; write down why boosting usually wins here |

### Week 13 — Convolutional networks and computer vision

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Convolution, pooling, receptive field | HOML Ch 13 (pp 379–392); MDL Ch 9 again | Visualise the learned filters of a small CNN |
| Tue | LeNet → AlexNet → VGG → ResNet | HOML Ch 13 (pp 392–404); IITD M7 | Implement a ResNet block |
| Wed | Data augmentation and the full training recipe | torchvision docs | CIFAR-10 ResNet-18, ≥ 90% accuracy |
| Thu | Transfer learning and fine-tuning | IITD special topics | Dogs vs cats with a pretrained backbone: freeze, then unfreeze |
| Fri | Detection (R-CNN → Faster R-CNN → YOLO) and segmentation | BITS C6; IITD M8 | Fine-tune YOLO on a small public dataset, e.g. PPE helmet detection |
| Sat | **Lab:** GTSRB traffic signs (IITD project) | — | MLP → CNN → transfer learning; test on images from the internet |

### Week 14 — Sequence models

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | RNNs, unrolling, backprop through time | HOML Ch 14; BITS C6 | Character-level RNN on a text corpus |
| Tue | LSTM and GRU | HOML Ch 14; BITS C6 LSTM | LSTM vs GRU on IMDB sentiment |
| Wed | Seq2seq, encoder-decoder, Bahdanau attention | IITD M7 | Date-format translation toy → a small English–Hindi pair set |
| Thu | 1-D CNN and LSTM for time series | IITD M7 (stock demo) | Multi-step sensor forecast on your week-10 data |
| Fri | Speech basics: spectrograms, MFCC | IITD M9 | Speech Commands keyword spotting with a small CNN |
| Sat | **Lab:** LSTM vs LightGBM forecasting | — | Same backtest as week 10; choose a winner on MAE and on cost |

### Week 15 — Generative models and model compression

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Autoencoders: undercomplete, denoising, convolutional | HOML Ch 15; IITD AE | Denoising AE on MNIST |
| Tue | VAE: ELBO, reparameterisation trick | IITD VAE; week-2 KL notes | Interpolate in VAE latent space |
| Wed | GANs and their training problems | IITD GAN | DCGAN on Fashion-MNIST |
| Thu | Diffusion: forward noise, reverse denoising, schedules | IITD diffusion | Tiny DDPM on MNIST |
| Fri | Knowledge distillation, pruning, quantisation basics | IITD special topics | Distil your week-13 ResNet into a small CNN; compare size and accuracy |
| Sat | **Lab:** autoencoder anomaly detection | — | Reconstruction-error alarms on sensor data vs week-10 Isolation Forest |

### Week 16 — Attention, transformers, RL, multimodal

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Self-attention, multi-head attention, positional encoding | IITD attention; Vaswani et al. 2017 | Write scaled dot-product attention by hand; check shapes |
| Tue | Transformer encoder-decoder and its training | IITD transformer | Small translation transformer (IITD demo) |
| Wed | RL basics: MDP, Q-learning vs SARSA, policy gradients | HOML Ch 16 | Tabular Q-learning on FrozenLake (Gymnasium); Q-learning vs SARSA on CliffWalking |
| Thu | Deep RL: DQN; actor-critic and PPO for control | HOML Ch 16 (port the code to PyTorch) | DQN on CartPole; compare with Stable-Baselines3 PPO |
| Fri | **GAP:** multimodal: ViT, CLIP, Whisper | Hugging Face model cards | CLIP zero-shot on your own photos; Whisper on a meeting recording |
| Sat | **Lab + checkpoint 3** | — | Image search over your photo folder with CLIP embeddings; deep-learning quiz (pass mark 80%) |

## Phases 4–5 — From NLP to LLM engineering (Weeks 17–24)

Goal: build, fine-tune, align, evaluate, optimise and deploy an LLM system from raw data to a monitored endpoint. LEH chapters 1–11 are the spine, and you run them on your own data, not the book's. The book deploys on AWS SageMaker; map each step to Azure ML, which you already use.

### Week 17 — LLM internals (Phase 4)

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | **GAP:** tokenisation: BPE, WordPiece, SentencePiece | Karpathy "Let's build the GPT Tokenizer" | Write a BPE tokenizer; compare token counts for English vs Gujarati text |
| Tue | Embeddings: word2vec, GloVe, sentence embeddings | IITD M10 | Semantic search with `sentence-transformers` vs week-11 TF-IDF |
| Wed | Hugging Face: transformers, datasets, pipelines; BERT fine-tuning | HF NLP course Ch 1–3 | Fine-tune DistilBERT on IMDB; beat your week-11 baseline |
| Thu | Decoder-only LMs: causal mask, next-token loss, perplexity | Week-2 cross-entropy notes | Compute the perplexity of GPT-2 on your own documents |
| Fri | **GAP:** RoPE, KV cache, sampling (temperature, top-k, top-p) | Llama paper; HF generation docs | Sweep sampling settings and read the outputs side by side |
| Sat | **Lab:** mini-GPT | Karpathy nanoGPT | Train a character/BPE mini-GPT on Tiny Shakespeare or a Hindi/Gujarati corpus |

### Week 18 — LLM system design and data (Phase 5)

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | The LLM-twin idea and MVP planning | LEH Ch 1 (pp 30–37) | Write a 1-page MVP brief for your own twin |
| Tue | Feature / training / inference (FTI) pipelines; system architecture | LEH Ch 1 (pp 37–52) | Draw the FTI architecture for your plant-data use case |
| Wed | Tooling: uv/Poetry, ZenML, HF Hub, Comet/Opik, MongoDB, Qdrant | LEH Ch 2 | Bring up MongoDB + Qdrant in Docker Compose |
| Thu | Data collection pipeline: crawlers and ETL | LEH Ch 3 (pp 85–118) | Crawlers for your GitHub repos, blog posts, Medium/LinkedIn articles |
| Fri | Raw data into the warehouse; cleaning and deduplication | LEH Ch 3 (pp 118–125) | MinHash near-duplicate removal |
| Sat | **Lab:** a ZenML data pipeline | — | Scheduled crawl → clean → MongoDB, with run metadata |

### Week 19 — RAG feature pipeline

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Why RAG; embeddings for retrieval | LEH Ch 4 (pp 129–146) | Compare 3 embedding models on 30 hand-written queries |
| Tue | **GAP:** vector DB internals: HNSW, IVF, hybrid BM25 + dense | Qdrant docs | Measure recall@10 vs latency as HNSW `ef` changes |
| Wed | Advanced RAG: pre-retrieval, retrieval, post-retrieval | LEH Ch 4 (pp 146–156) | Query rewriting vs none: retrieval hit rate |
| Thu | Feature pipeline architecture: chunking, batch vs streaming | LEH Ch 4 (pp 156–168) | Chunk size and overlap grid search |
| Fri | Implementing the RAG feature pipeline | LEH Ch 4 (pp 168–202) | Clean → chunk → embed → Qdrant, in ZenML |
| Sat | **Lab:** RAG over technical documents | — | Index public PLC/hydrogen-station manuals or your own docs; 50-question hit-rate report |

### Week 20 — Supervised fine-tuning

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Instruction datasets: quality, filtering, decontamination | LEH Ch 5 (pp 207–225) | Audit a public instruction set for duplicates and leakage |
| Tue | Building your own instruction dataset with an LLM | LEH Ch 5 (pp 225–235) | Generate 1,000 Q&A pairs from your week-18 data |
| Wed | SFT methods: full fine-tuning, LoRA, QLoRA; **GAP:** the low-rank maths | LEH Ch 5 (pp 235–248); LoRA paper | Count LoRA parameters by hand; tie it to week-3 SVD |
| Thu | Chat templates, learning rate, epochs, packing | LEH Ch 5 (pp 235–248) | Apply chat templates and check the tokenised output |
| Fri | Fine-tuning in practice with Unsloth/TRL | LEH Ch 5 (pp 248–255) | QLoRA on a 1–8B model on a free Colab/Kaggle GPU |
| Sat | **Lab:** before/after comparison | — | Base vs fine-tuned on 50 held-out prompts; blind side-by-side scoring |

### Week 21 — Preference alignment and reasoning

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Preference datasets | LEH Ch 6 (pp 259–266) | Explore a public preference set (e.g. UltraFeedback) |
| Tue | Creating your own preference dataset | LEH Ch 6 (pp 266–274) | Chosen/rejected pairs from your week-20 outputs |
| Wed | RLHF, PPO and DPO; the KL penalty | LEH Ch 6 (pp 274–279); week-2 KL notes | Derive the DPO loss from the RLHF objective |
| Thu | Implementing DPO | LEH Ch 6 (pp 279–286) | DPO on your SFT model with TRL |
| Fri | **GAP:** reasoning models: chain-of-thought, GRPO, RL with verifiable rewards | DeepSeek-R1 paper; TRL `GRPOTrainer` docs | Small GRPO run on a GSM8K subset with a tiny model |
| Sat | **Lab:** SFT → DPO comparison | — | Win rate of DPO vs SFT on 50 prompts; note any regressions |

### Week 22 — Evaluation and inference optimisation

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Model evaluation: general, domain and task benchmarks | LEH Ch 7 (pp 290–300) | Run `lm-evaluation-harness` on your model |
| Tue | RAG evaluation: Ragas, ARES | LEH Ch 7 (pp 300–304) | Ragas faithfulness and context precision on your week-19 RAG |
| Wed | Evaluating your own model; LLM-as-judge | LEH Ch 7 (pp 304–315) | Check judge agreement against 30 of your own labels |
| Thu | KV cache, continuous batching, speculative decoding; model parallelism | LEH Ch 8 (pp 319–332) | Serve with vLLM; tokens/s at batch sizes 1, 8 and 32 |
| Fri | Quantisation: GGUF, GPTQ, AWQ, bf16/int8; **GAP:** numeric formats | LEH Ch 8 (pp 332–343) | Quality vs speed vs memory for fp16 vs 4-bit |
| Sat | **Lab:** cost/latency/quality table | — | One table for 3 serving configs; pick one and justify it |

### Week 23 — RAG inference and deployment

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | RAG inference pipeline architecture | LEH Ch 9 (pp 347–350) | Sequence diagram of the request path |
| Tue | Query expansion, self-query, filtered vector search, reranking | LEH Ch 9 (pp 350–367) | Add a cross-encoder reranker; measure the gain |
| Wed | Implementing the RAG inference pipeline | LEH Ch 9 (pp 367–380) | End-to-end retrieve → rerank → generate |
| Thu | Deployment types: online, async, batch; monolith vs microservices | LEH Ch 10 (pp 385–397) | Choose a type for 3 of your work use cases, with reasons |
| Fri | Deploying the service; autoscaling | LEH Ch 10 (pp 397–428) | FastAPI + Docker → Azure ML managed endpoint (in place of SageMaker) |
| Sat | **Lab:** load test | — | Locust at 10/50/100 users; p50/p95 latency; autoscale rule |

### Week 24 — LLMOps and structured outputs

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | DevOps → MLOps → LLMOps | LEH Ch 11 (pp 431–444) | Map each stage to your Azure DevOps setup |
| Tue | Deploying pipelines to the cloud; CI/CD | LEH Ch 11 (pp 444–463) | Azure DevOps YAML: test → build image → deploy |
| Wed | Prompt monitoring, tracing, alerting | LEH Ch 11 (pp 463–487) | Trace every call with Opik or Langfuse |
| Thu | MLOps principles: automation, versioning, testing, monitoring, reproducibility | LEH Appendix (pp 490–502) | Data and prediction drift monitor (reuse week-2 KL) |
| Fri | **GAP:** structured outputs (JSON Schema, Pydantic), function calling, prompt and context engineering | Provider docs (Anthropic/OpenAI); Instructor library | Extract fields from plant/maintenance reports into validated JSON |
| Sat | **Lab + checkpoint 4** | — | A CI job that runs your eval set on every PR and blocks on regression |

## Phase 6 — Agents, MCP, evals and safety (Weeks 25–26) + capstone slot

Goal: build an agent that calls real tools through MCP, prove it works with evals, and make it safe enough to put in front of users. None of the five sources covers this phase. It is all **GAP** material, from the free primary sources listed in each row.

### Week 25 — Agents and MCP

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Agent basics: the ReAct tool loop, planning, stop conditions | Anthropic "Building effective agents"; ReAct paper | A 60-line agent loop with 2 tools, no framework |
| Tue | Workflows vs agents: routing, orchestrator-workers, evaluator-optimizer; LangGraph | LangGraph docs | Rebuild Monday's agent as a LangGraph state graph |
| Wed | Memory and state: short-term, long-term, checkpointing, human-in-the-loop | LangGraph persistence docs | Add memory + an approval step before any "write" tool |
| Thu | **MCP:** hosts, clients, servers; tools, resources, prompts; stdio vs HTTP transports | modelcontextprotocol.io; Hugging Face MCP course | Connect an existing MCP server to Claude Desktop or VS Code and inspect the messages |
| Fri | Building an MCP server (Python SDK) | MCP Python SDK docs | An MCP server that exposes read-only queries over CCPP/plant sensor data |
| Sat | **Lab:** plant-ops assistant | — | Agent = MCP sensor tool + week-19 RAG over manuals; traced in Langfuse |

### Week 26 — Evals, safety, compliance

| Day | Topic | Read | Hands-on (real data) |
| --- | --- | --- | --- |
| Mon | Evals as a discipline: golden sets, error analysis, judge calibration | Hamel Husain's evals guides | A 100-case golden set for the week-25 agent, with failure categories |
| Tue | Agent evals: task success, tool-call accuracy, trajectory checks | Inspect AI or promptfoo docs | Automated agent eval in CI (reuse week 24) |
| Wed | LLM security: OWASP Top 10 for LLM apps, prompt injection, MCP security | OWASP GenAI project; MCP security best practices | Red-team your agent with 20 injection attempts; patch and re-test |
| Thu | Guardrails, PII redaction, least-privilege tools, audit logs; cost budgets | Guardrails/NeMo docs; Presidio | Add PII masking + per-request token budget + audit log |
| Fri | India DPDP Act basics for ML data; model cards; responsible AI | MeitY DPDP Act text | Write a model card + data-processing note for your agent |
| Sat | **Checkpoint 5 + capstone brief** | — | Final quiz; a 1-page capstone design brief (problem, data, architecture, evals) |

### Capstone slot (Week 27 onwards)

Kept open on purpose. When you ask, the capstone gets its own plan that reuses the week-25 agent, the week-19 RAG pipeline and the week-24 CI. Plan for 4–6 weeks at the same 11 h/week.

## Datasets, checkpoints and tracking

All datasets below are free (UCI, Kaggle, Hugging Face, torchvision). Download them in week 1 so a missing dataset never blocks a session.

| Dataset | Source | Used in weeks |
| --- | --- | --- |
| Combined Cycle Power Plant (CCPP) | UCI | 1–4, 6, 9, 12, 25 |
| Your anonymised plant/sensor data | Linde work data (with approval) | 1, 10, 14, 15, 25 |
| Titanic | Kaggle | 1, 2 |
| Breast Cancer Wisconsin | UCI / sklearn | 1, 4, 8 |
| MNIST, Fashion-MNIST | torchvision | 3, 5, 7, 9, 12, 15 |
| California Housing | sklearn | 6–8 |
| Default of Credit Card Clients; Credit-card fraud | UCI; Kaggle | 7–9 |
| Online Retail II | UCI | 9, 10 |
| Individual Household Electric Power; NAB | UCI; Numenta | 10, 14 |
| 20 Newsgroups, IMDB, SMS Spam | sklearn; HF; UCI | 3, 7, 11, 14, 17 |
| MovieLens 100k | GroupLens | 11 |
| CIFAR-10, GTSRB, Speech Commands | torchvision | 13, 14 |
| Tiny Shakespeare, GSM8K, UltraFeedback | HF | 17, 21 |
| Your own docs, repos and posts | Crawled in week 18 | 18–26 |

**Checkpoints.** Each one gates the next phase. If you fail one, take a buffer week to redo the weak topics before moving on.

| # | Week | Pass criteria | Status |
| --- | --- | --- | --- |
| 1 | 5 | NumPy-only MNIST MLP ≥ 97%; maths quiz ≥ 80% | Not started |
| 2 | 11 | Recommender tracked in MLflow; classical-ML quiz ≥ 80% | Not started |
| 3 | 16 | CLIP image search working; DL quiz ≥ 80% | Not started |
| 4 | 24 | CI job blocks a PR on eval regression | Not started |
| 5 | 26 | Agent passes its golden set and the red-team test; capstone brief written | Not started |

**Habits that keep a 26-week plan alive:**

- One GitHub repo, one folder per week (`w01-probability/` …), and a README per Saturday lab.
- If you miss a day, skip it and keep the weekly lab. The lab covers the week's ideas.
- Every 4th Sunday, explain one hard topic to a colleague in 10 minutes. If you can't, it goes back on the list.
- Keep two buffer weeks for travel and work peaks. The plan runs about 28 calendar weeks in practice.
