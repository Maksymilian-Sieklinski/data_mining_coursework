# Lecture notes: the techniques we may use

Written so that nobody has to reread the PDFs in `presentations_data/`.

- `(L3 p18)` means lecture 3, **PDF page** 18. `0d` is the statistics lecture. In L3, L8 and 0d the
  number printed on the slide can be lower.
- **Our note** marks something that is *not* in the slides: a consequence for this dataset, a warning
  about a library, or background knowledge. Everything else comes from the slides.
- These notes explain methods. They deliberately do **not** suggest what to try or predict what will
  work here: that is for each session to decide from the data. Keep it that way when editing.
- Nothing here is a result. Statements about our data that need testing belong in an experiment.

Symbols: `n` rows, `m` input features, `x` one row, `y` its label, `w` weights, `X` all rows as a
matrix, `λ` penalty strength, `‖w‖₂² = Σ wⱼ²`, `‖w‖₁ = Σ |wⱼ|`.

## 1. What is allowed

The brief allows only methods taught in class, alone or combined.

| Status | Methods |
|---|---|
| **Taught: use freely** | OLS linear regression, polynomial features and other feature maps, ridge, LASSO, elastic net, logistic regression (binary and multinomial), categorical and Gaussian naive Bayes, kernel ridge regression (polynomial, RBF, cosine kernels), k-means, Gaussian mixture model (GMM), PCA, probabilistic PCA (PPCA), kernel PCA, multilayer perceptron (MLP) |
| **Taught: supporting techniques** | gradient descent (batch, stochastic), feature scaling, loss matrices and class cut-offs, additive smoothing, validation set, cross-validation, stratification, weight decay, early stopping, bottleneck layers, learning-rate decay, random restarts |
| **Mentioned, not taught: do not use unless the user says so** | SVM, perceptron as a classifier, LDA, probit regression (L3 p21); Isomap, LLE, autoencoder (L8 p61); spectral and agglomerative clustering (L7 p13); CNN, RNN (L9 p12) |
| **Not taught: do not use** | decision trees, random forests, boosting, k-nearest neighbours, and anything else not listed above |

**Our note:** class weights and oversampling are not named in the slides. They can be justified by the
loss matrix (L3 p18): both make mistakes on a rare class cost more. Say so in the entry.

## 2. Linear regression (L1)

**Idea.** Predict a number: `f(x) = w·x`. OLS chooses `w` to minimise `½ Σ (y − w·x)²` (p17).

**Solving it.**
- Normal equations: `w = (XᵀX)⁻¹Xᵀy`, only if `XᵀX` is invertible (p35). Inverting costs `O(m³)` (p47).
- Batch gradient descent: `w ← w − α∇L`, scanning all rows for each step (p50, p55).
- Stochastic gradient descent (SGD): one row per step. Noisier, but usually faster for large `n` (p57).
- Learning rate `α` too small is slow; too large diverges (p52).
- **Unscaled features make gradient descent slow** (p54).

**Assumptions behind it.** Output = linear function + independent noise. Then OLS is the best linear
unbiased estimator (p20). If the noise is also Gaussian, OLS is the maximum likelihood solution (p22).

**Strengths.** Smooth and convex, so any optimum found is global (p44).

**Weaknesses.**
- Only linear relationships.
- If `XᵀX` is not invertible there are infinitely many solutions (p36).
- Sensitive to outliers. Absolute error `Σ|y − w·x|` is more robust (p25).

**Our notes.**
- Our target is a class, not a number. L3 p29 says not to use linear regression for class
  probabilities, because its output is not limited to 0–1.
- It can still serve as a comparison: give each class a 0/1 target, fit one regression per class and
  pick the largest output. These outputs are scores, not probabilities.
- One-hot columns that include every category always add up to 1, which duplicates the bias term
  and makes `XᵀX` non-invertible. Drop one category or use a ridge penalty.

## 3. Polynomial features and penalties (L2)

### Polynomial features
**Idea.** Add powers and products of features, then use the same linear machinery. The model is still
linear in `w` (p9). This is one example of a **feature map** `φ(x)`; others are allowed (p15–16).

**Use when** the model underfits: it is too simple for the real relationship (p6).

**Weakness.** The number of columns grows fast. With 2 inputs and degree `k` it is `(k+1)(k+2)/2` (p14).
A high enough degree can fit the training data perfectly and still predict badly (p21).

**Our notes.**
- Squaring a 0/1 column changes nothing. For one-hot data the useful part is the **products**
  (interactions).
- With `m` inputs, degree 2 gives `(m+1)(m+2)/2` columns: 100 inputs become 5,151. Choose which
  columns to expand, and say why.

### Bias and variance (p43–46)
- **High bias = underfitting:** too simple, poor even on training data. Causes: high `λ`, low degree.
- **High variance = overfitting:** good on training data, poor on new data. Causes: low `λ`, high degree.
- Compare training and validation scores to tell which one is happening. As complexity rises, training
  error keeps falling, while validation error falls and then rises (p25, p46).

### Penalties
| | Adds to the loss | Effect on weights | Solution |
|---|---|---|---|
| **Ridge (L2)** | `(λ/2)‖w‖₂²` | Shrinks all; rarely exactly 0 (p47) | `(XᵀX + λI)⁻¹Xᵀy`, always unique (p38–39) |
| **LASSO (L1)** | `(λ/2)‖w‖₁` | Sets some exactly to 0, so it selects features (p52–54) | Numerical only; may not be unique (p51, p55) |
| **Elastic net** | `(λ/2)(α‖w‖₂² + (1−α)‖w‖₁)` | Sets some to 0, but keeps correlated features together (p57) | Numerical; unique |

**LASSO problems (p55).** From a group of highly correlated features it tends to keep one and ignore
the rest. With fewer rows than features it selects at most `n`.

**Why penalties work.** They add some bias but reduce variance (p45). They can also be derived from a
Bayesian prior on `w`; the choice of prior gives ridge or LASSO (p59).

**Choose with validation:** `λ`, the polynomial degree, `α`.

**Our notes.**
- **Scale features first.** A penalty compares weight sizes, which depend on the units.
- Which correlated feature LASSO keeps can change between folds. Check the 5 folds before calling a
  feature "unimportant".
- Elastic net needs `α > 0` to guarantee a unique solution.
- Library names differ: scikit-learn's `C` is the *inverse* of penalty strength, and its `l1_ratio`
  is the share of **L1**, whereas `α` above is the share of **L2**.

## 4. Classification and logistic regression (L3)

### From probabilities to a decision
- To make the fewest mistakes, choose the most probable class (p17; for several classes p69).
- **If mistakes have different costs, use a loss matrix, and the cut-off moves away from 0.5** (p18).
  The slide's example is cancer: missing a case costs 1,000, a false alarm costs 1.
- With a probabilistic model, a new loss matrix only changes the final step. A method that learns
  the boundary directly must be retrained, and does not handle class imbalance well (p24).

**Our notes.**
- This is the lecture's justification for our view that missing a `<30` patient is worse.
- For two classes, if a miss costs `c` and a false alarm costs 1, predict the class when
  `p ≥ 1/(1+c)`. For three classes, choose the class with the lowest expected cost.
- F2 counts one miss like four false alarms, but this does **not** make 1/(1+4) = 0.2 the best
  cut-off for F2. Choose cut-offs using inner validation.

### Two routes to a probabilistic classifier (p22–23)
- **Generative:** learn how each class's data looks, `p(x|y)`, and how common the class is, `p(y)`; combine with
  Bayes' theorem. More to learn. Also gives `p(x)`, useful for spotting unusual rows.
- **Discriminative:** learn `p(y|x)` directly. Less to learn.

### Logistic regression
**Idea.** Push a linear score through the sigmoid: `p(y=1|x) = 1/(1+e^(−w·x))` (p31). For several classes use
the softmax: `p(y=j|x) = e^(wⱼ·x) / Σₖ e^(wₖ·x)` (p70).

**Trained by** minimising cross-entropy, i.e. maximum likelihood (p35–37). No formula gives the answer, so
gradient descent or similar is needed (p52).

**Assumption.** `w·x` equals the log-odds, `ln(p/(1−p))` (p32), so the boundary between classes is linear (p33).

**Strengths.** Convex (p63). Gives probabilities. Works well as a classifier in practice.

**Weaknesses.**
- Linear boundary.
- Its probabilities are not always right (p50).
- If the classes can be separated perfectly, the weights grow without limit. An L2 penalty fixes this
  and guarantees one solution (p66–68).

**Choose with validation:** penalty type and strength, cut-offs.

**Our notes.**
- `e^(wⱼ)` says how the odds multiply when feature `j` rises by one unit (one standard deviation if
  scaled), with the others fixed. Useful in the Explanation field; it is association, not cause.
- A category seen in only one class can cause the same runaway weight. Diagnosis codes have many rare
  values, so this is a real risk without a penalty.

## 5. Naive Bayes (L4)

**Idea.** Generative: choose the class with the largest `p(y) · Πᵢ p(xᵢ|y)` (p17).

**Main assumption.** Features are **independent of each other within a class** (p15). Often untrue, but it
often classifies well anyway (p16). It reduces the parameters from exponential in `m` to about `2m`
for yes/no features.

**Categorical version.** `p(xᵢ=j | y=k) = nᵢⱼₖ / nₖ`: simply count (p25).
- A value never seen in training gets probability 0 and breaks the calculation (p27).
- **Additive smoothing** fixes it: `(nᵢⱼₖ + α)/(nₖ + αJ)`, with `J` possible values (p28). It is a form of
  regularisation (p29).

**Gaussian version.** Each numeric feature follows a normal distribution within each class; use the class
mean and variance (p31–33).

**Compared with logistic regression (p39–42).**
- Gaussian naive Bayes with equal variances in all classes also has a linear boundary, but
  different weights.
- Logistic regression assumes less, so it is more robust.
- If its assumptions are good, naive Bayes needs less data.

**Choose with validation:** `α`.

**Our notes.**
- Training is one pass of counting, so it is fast.
- Correlated columns are counted as separate evidence, which makes probabilities too extreme.
- The Gaussian version assumes a normal shape within each class. Check it before relying on it.
- Class imbalance enters through `p(y)`.
- A categorical and a Gaussian model can be combined by multiplying their `p(xᵢ|y)` terms, but count
  `p(y)` only once.

## 6. Model selection and assessment (L5)

- **Hyperparameter:** a value chosen before training, such as `λ`, degree, `k` (p5).
- **Never choose using the test set** (p7) **or the training score** (p8).
- **Validation set:** needs plenty of data. The slide's split is 60/20/20 (p11).
- **k-fold cross-validation:** average the score over `k` rotations (p28). `k` = 5 or 10 is almost standard;
  leave-one-out is expensive (p30).
- **Trying many models makes the best validation score too optimistic** (p24). With probability `1−δ`, for
  all models tried: `true error ≤ validation error + √( ln(number of models/δ) / (2 · validation rows) )` (p23).
- **Stratification:** keep the proportions the same in every split (p25).
- **Similar neighbouring points must stay together,** otherwise validation looks too good. The slide
  says this about time series (p31).
- **PAC bounds** choose models using training error plus a complexity penalty. Usually too loose;
  cross-validation tends to do better (p46, p49).
- **The metric may differ from the training loss.** Using our own metric during cross-validation can be
  effective, but is a "heuristic halfway house" (p50–51).

**Our notes.**
- p31 supports our rule of keeping all visits of a patient in one fold.
- p51 supports choosing models by urgency score although they train on another loss. The gap between
  the two is a possible explanation when a model disappoints.
- The bound is for error rate and independent rows, so it does not apply exactly to us. As a rough
  guide, with 18,300 validation rows and `δ` = 0.05, it is 0.009 for 1 model and 0.014 for 50. Do not
  build a story on tiny differences.

## 7. Kernel methods (L6)

**Idea.** Get the effect of a huge feature map without computing it, by replacing every inner product
`x·x'` with a kernel `κ(x, x') = φ(x)·φ(x')` (p14, p19). Points that cannot be separated by a line may be
separable in more dimensions (p7–12).

**Kernel ridge regression (p38).** `α = (K + λI)⁻¹y`, where `Kᵢⱼ = κ(xᵢ, xⱼ)`. Prediction:
`f(z) = Σᵢ αᵢ κ(xᵢ, z)`. (This `α` is a set of row weights, unrelated to elastic net or smoothing.)

| Kernel | Formula | Note |
|---|---|---|
| Polynomial (p25) | `(1 + x·x')^p` | All terms up to degree `p` |
| RBF (p26) | `exp(−‖x−x'‖² / 2σ²)` | Infinite-dimensional; `σ²` sets how far similarity reaches |
| Cosine (p27) | `x·x' / (‖x‖‖x'‖)` | For counts, such as words in a document |

**When it applies.** The kernel must be positive semidefinite (Mercer, p22–23), and the penalty must be a
non-decreasing function of `‖w‖₂²` (representer theorem, p31). **So it does not work with an L1 penalty** (p33).

**Weakness: cost depends on rows.** Training `O(n³)`, prediction `O(n)` per row. Worth it when there are
far more features than rows (p39).

**Choose with validation:** kernel, `λ`, `σ²` or `p`.

**Our notes.**
- We are in the unfavourable case: many rows, few features. `K` for about 73,000 training rows would
  need about 43 GB; for 20,000 rows, 3.2 GB. So train on a sample and state it in the name.
- For a fair comparison, also run the linear model on the **same sample**. Otherwise "kernel" and "fewer
  rows" change together.
- For moderate degrees, explicit polynomial features on all rows may be cheaper than the kernel.
- It is a regression method. Use one 0/1 target per class, as in section 2. Outputs are scores, not
  probabilities, but ROC-AUC and cut-offs still work.
- RBF relies on distance, so scaling and one-hot encoding strongly affect it.
- Small `σ²` tends to overfit; large `σ²` tends to underfit.

## 8. Clustering (L7)

**Purpose.** Find groups without using labels. There is no correct answer to check against, so judge
clusters by whether they help the task (p11, p15). The slides list data exploration and preprocessing
as uses (p15).

### k-means
**Idea.** Choose `k` centres that minimise the squared distance from each row to its nearest centre (p22).
Repeat: assign rows to the nearest centre, then move each centre to the mean of its rows (p24–26).

**Weaknesses (p28, p39).** `k` must be chosen beforehand. Finds only a local optimum. Assumes round clusters;
poor when sizes differ. Sensitive to scaling. Hard assignments can flip after small data changes.

### Gaussian mixture model (GMM)
**Idea.** The data comes from `k` normal distributions: `p(x) = Σⱼ πⱼ N(x; μⱼ, Σⱼ)` (p48). Each row gets a **soft**
membership, its *responsibility*, for every cluster (p58).

**Trained by EM (p60).** E-step: compute responsibilities. M-step: update `μ`, `Σ`, `π`. The likelihood never
gets worse, but may stop at a local optimum (p69).

**Compared with k-means (p84–86).** Allows ellipses and different sizes; more robust; `k` can be chosen by
likelihood on validation data. k-means is the limit of round clusters shrinking to zero width.
Still poor for clusters with non-convex shapes.

**Our notes.**
- Clusters are not the three classes. Nothing makes them line up with readmission.
- Both rely on numeric distances. 0/1 columns fit badly, and a GMM can break on them because the
  variance may reach zero.
- Use several random starts and a fixed seed. Check that clusters are similar across folds.

## 9. Dimensionality reduction (L8)

**Why.** The more dimensions, the more rows are needed to fill the space (p5). Uses: visualisation,
compression, removing noise (p6).

### PCA
**Idea.** Find the directions along which the data varies most, and keep the first `d` (p11). The same as
minimising the reconstruction error (p16).

**Solution.** The eigenvectors of the covariance matrix with the largest eigenvalues (p24). Each eigenvalue is the
variance kept by that direction. Globally optimal although non-convex (p26).

**Assumption and weakness.** The data lies near a flat (linear) subspace. It fails on curved shapes (p58).

### Probabilistic PCA
**Idea.** `x = Wz + μ + noise`, with hidden `z ~ N(0, I)` (p37). Closed-form solution (p45). As the noise goes to
zero it becomes PCA (p55).

**Advantage.** It gives a likelihood, so `d` can be chosen on validation data (p57).

**Choose with validation:** `d`.

### Kernel PCA
Allowed by the user's decision. The slides name it as a non-linear method (L8 p61) and list PCA among the
algorithms that can use kernels (L6 p6), but do not work through it.

**Our notes on how it works.** PCA after an implicit feature map, so it can follow curved shapes. It takes the
leading eigenvectors of the centred kernel matrix `K`. A new row is placed using its kernel values with
the training rows, so it works inside our folds.
- Same cost problem as section 7: `K` has one row and column per training row, so use a sample.
- It has more to tune: kernel, its settings, and `d`. It also ignores the label.
- Compare it with ordinary PCA on the same sample, to test whether the non-linearity matters.

**Our notes.**
- **PCA ignores the label.** A direction with little variance may still predict readmission, so PCA
  can remove useful signal. Test this rather than assuming.
- Scale first, otherwise columns with large units dominate.
- Components mix all columns, so they are harder to explain medically.

## 10. Neural networks (L9)

**Idea.** A multilayer perceptron (MLP) stacks layers: `z = φ(W·z_previous + b)`, with a non-linear `φ` (p17). It learns
its own features (p19–20).

**Expressive power.** One hidden layer with a non-linear activation can approximate any function (p23), though it
may need very many units; deeper, narrower networks can be more compact (p24). It can learn
interactions such as XOR, which a single linear unit cannot (p28–30).

**For our three classes.** Softmax output with cross-entropy (p37).

**Trained by** backpropagation with SGD (p50, p53).

**Training problems and remedies.**
| Problem | Remedy |
|---|---|
| Non-convex, many local optima (p55) | Several random starts, keep the best on validation (p56) |
| All-zero start makes units identical (p57) | Random initialisation |
| Learning rate too small or large (p58) | Tune it |
| Noisy steps near the optimum (p59) | Learning-rate decay `α₀e^(−t/τ)` |
| Units stop learning (p60) | Careful initialisation; ReLU or leaky ReLU (p61–62) |
| Different feature scales (p63–64) | Scale the inputs |

**Against overfitting.** L2 penalty, called weight decay (p68–69); fewer layers or units; a bottleneck layer (p70);
early stopping, i.e. stop when the validation loss starts rising (p74).

**Weaknesses.** Prone to overfitting (p67). Hard to interpret (p76).

**Choose with validation:** layers, units, learning rate, weight decay, when to stop.

**Our notes.**
- An MLP with no hidden layer and a softmax output **is** multinomial logistic regression. That makes logistic regression
  the natural comparison: any gain comes from the hidden layers.
- Early stopping needs validation rows. Take them from the training folds, never from the scoring fold,
  and keep each patient on one side. Library options that split at random do not do this.
- Results depend on the seed. Before claiming a small gain, check that it survives other seeds.

## 11. Estimation basics (maths lectures)

- **Maximum likelihood (0d p17):** choose the parameters that make the observed data most probable.
- **Bayesian estimation and MAP (0d p37, p47):** combine the data with a prior belief. With more data the prior
  matters less (0d p49).
- **Hoeffding's inequality (0d p25–27):** an average becomes reliable quickly as rows are added.

## 12. Mistakes in the slides

Do not copy these into the report:

- **L3 p35:** the expression called cross-entropy loss is the log-likelihood. The loss is its negative.
- **L6 p27:** the cosine kernel divides by squared norms. It should be `‖x‖‖x'‖`, as in section 7.
- **L9 p37:** the cross-entropy uses the outputs before the softmax. It should use those after it.
- **L9 p46:** the softmax has minus signs in the exponents. They should be plus, as on p37.
