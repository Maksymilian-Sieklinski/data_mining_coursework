# What the papers did and found

Summaries of the 9 papers in `papers/`. This is context only: nothing here says what we should do
or whether a method is allowed for us.

- All 9 use the UCI "Diabetes 130-US hospitals, 1999-2008" data: 101,766 visits, about 71,500
  patients, of which 11% are `<30`, 35% `>30` and 54% `NO`.
- Numbers are the papers' own, not ours. `(p5)` is the PDF page.
- **Calculated** marks numbers worked out here from a paper's published table.
- **Note** marks something needed to read a number correctly: a missing detail, or two parts of the
  paper that disagree.
- "Binary" means `<30` against everything else (`>30` and `NO` merged).

## 1. Overview

| File in `papers/` | Task | Main methods | Best reported result | Rows it was scored on |
|---|---|---|---|---|
| `2018_hammoudeh_convolutional_network` | Binary | CNN | AUC ~0.95, accuracy ~92% | 20% held out; unclear if before or after SMOTE |
| `2020_sarthak_categorical_embeddings` | Binary | Embeddings + neural network | AUC 0.974, accuracy 95.2% | 6-fold; numbers match balanced classes |
| `2020_hu_three_class_comparison` | **Three classes** | 6 models | Accuracy 64.8% (gradient boosting) | Data balanced to equal classes |
| `2022_raza_fairness_reweighting` | Binary | Logistic regression + reweighting | 84.3% before, 80.2% after removing bias | Test split, details not given |
| `2023_ram_guided_neural_network` | Binary and **three classes** | Small neural network, guided optimiser | 3 classes: accuracy 56-57%, AUC ~0.60 | Original class sizes |
| `2024_liu_eleven_model_comparison` | Binary | 11 models, feature selection | AUC 0.64 (XGBoost) | 5-fold by patient, original class sizes |
| `2025_albahli_readmission_and_length_of_stay` | Binary, and length of stay | 8 models | AUC 0.96, accuracy 96% (random forest) | Numbers match balanced classes |
| `2026_afridi_leakage_resistant_cnn_lstm` | Binary | 5 models, CNN-LSTM | AUC 0.861, recall 0.77 | Held-out patients, original class sizes |
| `2026_patro_structured_data_and_synthetic_notes` | Binary | XGBoost + text features | AUC 0.648, recall 0.67 | Held-out patients, original class sizes |

The papers that score on original class sizes report AUC 0.48-0.66, except Afridi (0.69-0.86). The
papers with AUC of 0.95 or more score on balanced data, or do not say.

## 2. Papers that predict three classes

### Hu and Sokolova, 2020: Explainable Multi-class Classification of Medical Data

**Question.** Which of six standard models best separates `NO`, `>30` and `<30`, and do the 23
diabetes drug columns other than insulin help?

**Data preparation (p3-6)**
- Dropped `weight`, `payer_code`, `medical_specialty`, both IDs, and every row with a missing value.
- Admission type became emergency / other. Discharge became home / transfer / other. Admission
  source became emergency room / transfer / other.
- Diagnosis codes became 9 groups: diabetes, circulatory, respiratory, digestive, genitourinary,
  injury, musculoskeletal, neoplasms, other.
- Age became the middle of its range. A1C and glucose became numbers (none 0, normal 5 or 100, then
  the boundary value). Drugs: up 1, down -1, steady 0, not taken -2. Insulin was yes/no columns.
- Classes were made equal: `NO` randomly cut to 34,649, `<30` raised by SMOTE from 11,066.

**Results: 80/20 split, default settings (p7)**

| Model | Accuracy with 23 drug columns | Without them | Accuracy after tuning (p13) |
|---|---|---|---|
| Gradient boosting | 64.2% | 64.3% | 64.8% |
| Random forest | 61.5% | 61.7% | 64.4% |
| Decision tree | 60.2% | 59.6% | 60.3% |
| SVM | 53.5% | 54.3% | 62.0% (C = 100, the largest tried) |
| Logistic regression | 45.5% | 45.3% | 45.3% |
| Gaussian naive Bayes | 39.1% | 46.4% | not tuned |

**Per class, calculated from the confusion matrices (p18-21)**

| Model | Recall `<30` | Recall `>30` | Recall `NO` | Precision `<30` |
|---|---|---|---|---|
| Gradient boosting | 0.69 | 0.61 | 0.62 | 0.97 |
| Random forest | 0.67 | 0.51 | 0.68 | 0.94 |
| Decision tree | 0.61 | 0.58 | 0.61 | 0.94 |
| SVM | 0.69 | 0.38 | 0.54 | 0.60 |
| Logistic regression | 0.45 | 0.31 | 0.60 | 0.47 |
| Naive Bayes | 0.59 | 0.30 | 0.49 | 0.48 |

**What the authors conclude**
- Gradient boosting and random forest are best, with no significant difference between them (sign test).
- The main difficulty is telling `NO` from `>30` (p16).
- Tuning mattered for the SVM and random forest, and hardly at all for logistic regression.

**Notes**
- The test classes are equal in size (6,983 / 6,915 / 6,892), so the test set contains SMOTE rows.
  Guessing would score 33%.
- The text says the 23 drug columns improved recall for five of six models. Its own tables show an
  improvement only for the decision tree and logistic regression.
- Splitting by patient is not mentioned.

### Ram et al., 2023: A Guided Neural Network Approach

**Question.** Does training a neural network improve if "inconsistent" data is held back?

**Method (p3-5)**
- Guided gradient descent: train normally for 20 mini-batches, note which batches behaved
  consistently with the average error, then update again using only those.
- Network: hidden layers of 30 and 5 units, batch normalisation, sigmoid. Settings chosen by
  Bayesian search. Each version was run 30 times.
- Patients who died were removed, leaving 86,555 rows. SMOTE was applied to the training rows only.
- Compared the plain and guided versions of several optimisers, plus random forest and a linear SVM.

**Results (p9-10)**

| 3 classes | Accuracy | AUC | Macro-F1 |
|---|---|---|---|
| Guided neural network | 56.7% | 0.559 | 0.364 |
| Linear SVM | 56.3% | 0.536 | 0.354 |
| Random forest | 55.3% | 0.541 | 0.376 |

| 3 classes, RMSProp optimiser | F1 `NO` | F1 `>30` | F1 `<30` | Recall `<30` | Mean AUC |
|---|---|---|---|---|---|
| Guided | 0.697 | 0.333 | 0.009 | 0.005 | 0.603 |
| Plain | 0.693 | 0.298 | 0.023 | 0.013 | 0.609 |

- Mean accuracy over 30 runs, RMSProp: guided 56.25%, plain 55.65%.
- Binary: accuracy about 89%, AUC 0.50-0.61. Always predicting "not `<30`" gives 89%.
- The guided version usually varied less between runs and converged faster.

**What the authors conclude.** Guided training adds up to 1.5 percentage points of accuracy. The
classes are "quite indistinguishable" (p9). All models do well on `NO`, moderately on `>30` and
badly on `<30`.

**Note.** The confusion matrix (Table 6) and the class report (Table 7) disagree on `<30` recall for
the guided network: about 0.047 (calculated) against 0.005.

## 3. Binary papers, scored on original class sizes

### Liu, Sue and Wu, 2024: Comparison of machine learning models

**Question.** Do ten standard models with automatic feature selection match a deep model (LSTM)?

**Method (p5-6)**
- Grey Wolf Optimizer, a search inspired by wolf packs, chose 43 of 55 features.
- New columns: `service_utilization` (outpatient + emergency + inpatient visits), number of
  medications, number of medication changes, and two levels of diagnosis grouping. Age became the
  middle of its range, and admission types and sources were merged.
- One-hot encoding, scaling, SMOTE on training folds only, 5 folds split by patient.
- Mostly default settings.

**Results (p10)**

| Model | AUC | Accuracy | F1 |
|---|---|---|---|
| XGBoost | 0.64 | 0.88 | 0.84 |
| Random forest | 0.63 | 0.88 | 0.83 |
| Logistic regression | 0.63 | 0.64 | 0.70 |
| AdaBoost | 0.62 | 0.86 | 0.84 |
| LSTM | 0.61 | 0.77 | 0.79 |
| Neural network (MLP) | 0.58 | 0.77 | 0.79 |
| k-nearest neighbours | 0.55 | 0.63 | 0.69 |
| Decision tree | 0.52 | 0.79 | 0.80 |
| Naive Bayes | 0.50 | 0.12 | 0.03 |
| SVM, linear | 0.49 | 0.63 | 0.70 |
| SVM, RBF | 0.48 | 0.69 | 0.74 |

- Most important in the random forest (p11): discharge disposition, service utilisation, inpatient
  visits, time in hospital, age, main diagnosis group.
- Higher A1C and glucose went with more predicted readmission.

**What the authors conclude.** Random forest and XGBoost are best and beat the LSTM. They suggest
hospitals adjust the cut-off to their own balance of missed patients and false alarms (p14).

**Notes**
- Recall equals accuracy for every model, which happens when scores are averaged over both classes
  by size. So F1 of 0.84 is not the F1 for `<30`. No separate `<30` scores are given.
- Patient number and visit number appear among the model's features in the importance figure.
- One passage says duplicate patients were removed; others describe keeping a patient's visits in
  one fold, with 96,446 visits remaining.

### Afridi et al., 2026: A Robust and Explainable Framework

**Question.** How well can `<30` be predicted when information leaks are carefully prevented?

**Method (p6-14)**
- Removed deaths, hospice, and about 24,256 visits with missing or inconsistent required fields.
  75,081 visits remained.
- Patients split into development (60,065 visits) and test (15,016 visits), then 5 folds by patient.
- Scaling, encoding, feature selection and resampling were learned from training folds only.
- Recursive feature elimination, using a random forest, cut about 44 features to 18: the visit,
  procedure, medication and diagnosis counts, admission and discharge codes, age, gender, time in
  hospital, A1C, glucose, insulin, `diabetesMed` and `change`.
- SMOTENC was used instead of SMOTE, because SMOTE creates impossible in-between categories.
- PCA was used for a 2D picture only. The classes overlapped and were not clearly separated.
- The CNN-LSTM reads the columns in a fixed order, grouped by clinical meaning.

**Results on held-out patients (p16)**

| Model | AUC | Recall `<30` | Precision `<30` | F1 `<30` | Accuracy |
|---|---|---|---|---|---|
| Logistic regression, L2 | 0.690 | 0.620 | 0.181 | 0.280 | 0.640 |
| Random forest | 0.720 | 0.650 | 0.202 | 0.308 | 0.670 |
| Neural network (128, 64, 32) | 0.740 | 0.680 | 0.213 | 0.324 | 0.680 |
| XGBoost | 0.760 | 0.710 | 0.231 | 0.349 | 0.700 |
| CNN-LSTM | 0.861 | 0.772 | 0.335 | 0.467 | 0.801 |

**What changed when one part was changed (CNN-LSTM, validation folds, p18-20)**

| Version | AUC | Recall `<30` |
|---|---|---|
| Complete, with SMOTENC | 0.861 | 0.772 |
| Focal loss instead (concentrates on hard cases) | 0.842 | 0.734 |
| Ordinary SMOTE instead | 0.833 | 0.731 |
| Class weights instead | 0.824 | 0.708 |
| No balancing | 0.791 | 0.612 |
| No feature selection | 0.821 | 0.711 |
| Columns in random order (30 orders) | 0.845 | not given |

- Largest influences (SHAP): inpatient visits, number of diagnoses, emergency visits, time in
  hospital, number of medications.

**What the authors conclude.** Balancing contributed a large part of the performance. They warn that
the network learned nothing about time, and that dropping 26% of visits may bias the sample.

**Note.** The CNN-LSTM's five scores are identical, to every digit shown, on the validation folds
(Table 7) and on the held-out test set (Table 5).

### Patro et al., 2026: A Neurosymbolic Multimodal Framework

**Question.** Does adding information from clinical notes improve on the table alone?

**Method (p4-11)**
- The notes are **synthetic**: generated from the table's own columns, with Hindi-English phrases
  and negations added. The real data has no notes.
- Text entered in two ways: language-model embeddings compressed from 768 to 32 columns with
  truncated SVD (keeping 94.6% of the variance), and yes/no symptoms extracted by a language model.
- New columns:
  - Clinical complexity = number of diagnoses + number of procedures
  - Heavy utiliser = inpatient visits x number of diagnoses
  - Number of diabetes drugs in use
  - Age in 6 bands
- XGBoost with a moderate weight on `<30`: tuned between 1.5 and 1.5 x the square root of the class
  ratio, rather than fully balancing.
- Cut-off chosen on held-back training patients to maximise recall + specificity - 1 (Youden's J).
- 80/20 split by patient. Test classes kept their original sizes.

**Results (p12)**

| Inputs | AUC | Recall | Precision | F2 | Brier (lower is better) |
|---|---|---|---|---|---|
| Table only | 0.648 | 0.584 | 0.157 | 0.378 | 0.108 |
| + embeddings | 0.638 | 0.617 | 0.148 | 0.377 | 0.121 |
| + symptoms | 0.647 | 0.581 | 0.155 | 0.375 | 0.109 |
| + both | 0.638 | 0.667 | 0.141 | 0.382 | 0.098 |

- Using 128 raw embedding columns instead of 32 compressed ones raised recall to 0.696 and F2 to
  0.387, but worsened the Brier score to 0.140.
- Earlier hospital use dominated (SHAP): heavy utiliser, inpatient visits, emergency visits. Then
  age, length of stay and main diagnosis.
- Non-linear effects (p14): risk steps up from two earlier inpatient visits. The medication count
  changes from lowering to raising risk at about 12-13 medications.

**What the authors conclude.** The table already provides most of the achievable ranking. The text
features raise recall, not AUC.

## 4. Binary papers, scored on balanced data or without saying

### Hammoudeh et al., 2018: Predicting Hospital Readmission using Deep Learning

**Question.** Does a deep network combined with data preparation beat earlier models?

**Method (p4-5)**
- Kept one visit per patient, the first, leaving about 70,000 rows.
- Kept nearly all columns so the network could judge their importance. Dropped only IDs, columns with
  many missing values (`weight`, `payer_code`, `medical_specialty`), and columns where over 99.95% of
  rows share one value.
- New columns: number of medications and number of medication changes.
- One-hot encoding, scaling, SMOTE. CNN with ReLU, Adam and early stopping.

**Results.** AUC ~0.95, accuracy ~92%, F1 ~92%, shown only as a bar chart. The CNN beat an ordinary
network with the same layers. The comparison is with Mingle's earlier models, one per age group:

| Mingle's age group | Accuracy | Precision | Recall | AUC |
|---|---|---|---|---|
| Under 30 | 0.848 | 0.365 | 0.498 | 0.79 |
| 30-70 | 0.785 | 0.229 | 0.437 | 0.70 |
| Over 70 | 0.685 | 0.186 | 0.490 | 0.65 |

**What the authors conclude.** Deep learning with data preparation beats other models, at the cost of
being hard to interpret.

**Note.** The paper does not say whether SMOTE came before or after the split, and does not give the
network's layers.

### Sarthak et al., 2020: EmbPred30

**Question.** Is it better to let a network learn a short vector for each category than to group
categories by hand?

**Method (p6-10)**
- Each category gets a learned vector of about 1.6 x (number of categories)^0.56 values. Full
  diagnosis codes were kept (62-65 values each), as were `payer_code` and `medical_specialty`.
- These join 13 numeric columns and feed two layers of 512 units with dropout.
- Kept the first visit per patient. Removed deaths, end-of-life care, and visits without a diabetes
  code (250.xx) among the three diagnoses.
- Missing categories became their own category; missing numbers took the median. Visit counts were
  transformed with log(x + 1).
- A1C and glucose became normal / abnormal / not tested. Drugs became changed / not changed.
- New columns: `service_utilization` and `count_meds` (number of drugs whose dose changed).
- SMOTE to equal class sizes.

**Results (p9).** 6-fold AUC 0.974 (SD 0.0042), accuracy 95.2% (SD 0.34%). Correct for 96.0% of "no"
and 94.3% of "yes".

Most important features (p8): `count_meds`, `diabetesMed`, `change`, the three diagnoses, insulin.
Inpatient, outpatient and emergency visits were close to zero.

**What the authors conclude.** Embeddings beat previous results, and medication changes are vital.

**Note.** 95.2% is the plain average of 96.0% and 94.3%, which fits scoring on equal class sizes
(calculated). The order of SMOTE and fold splitting is not stated.

### Albahli, 2025: Readmission and Hospital Stays

**Question.** Which of eight models best predicts `<30`, and separately length of stay in three groups?

**Method (p12-22)**
- Dropped `weight`, `medical_specialty`, `payer_code`. Merged rare categories into "Other".
- log(x + 1) on skewed counts, categories as integer labels, everything scaled to 0-1.
- Majority class cut from 8:1 to 5:1, then the minority randomly repeated until equal. SMOTE was also
  tried and was less consistent.
- Tuned by grid search with 5-fold cross-validation, plus a 20% held-out set.

**Results for readmission (p25)**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random forest (500 trees, depth 30) | 0.963 | 0.961 | 0.966 | 0.963 |
| XGBoost | 0.953 | 0.923 | 0.988 | 0.954 |
| SVM, RBF | 0.919 | 0.921 | 0.919 | 0.918 |
| LightGBM | 0.916 | 0.886 | 0.957 | 0.920 |
| k-nearest neighbours (k = 1) | 0.904 | 0.845 | 0.990 | 0.912 |
| Decision tree | 0.902 | 0.842 | 0.989 | 0.910 |
| Neural network (64, 32) | 0.694 | 0.672 | 0.757 | 0.712 |
| Logistic regression | 0.604 | 0.618 | 0.541 | 0.577 |

- AUC: random forest 0.96, logistic regression 0.60.
- Most important: age, time in hospital, number of diagnoses. Gender made almost no difference.
- Length of stay: SVM best with 87.5% accuracy, logistic regression lowest with 54.8%.
- Misclassified patients mostly had borderline feature values (p30).

**What the authors conclude.** Random forest is best. Logistic regression is worst because it cannot
capture non-linear relationships.

**Notes**
- The scores imply that half of the test rows are `<30` (calculated), against 11% in the original
  data. So balancing appears to have reached the test rows. Splitting by patient is not mentioned.
- `num_lab_procedures` is said to be removed for its correlation with `num_medications` (0.85), but it
  is in the final feature list.
- Training on 1999-2005 and testing on 2006-2008 is described, but no separate results are given.

## 5. Fairness paper

### Raza, 2022: Predicting, Diagnosing, and Mitigating Health Disparities

**Question.** Does a model treat groups unequally by race, gender and age, and can that be reduced?

**Method (p6-11)**
- Logistic regression on `<30` against the rest.
- Reweighting: each combination of group and outcome gets a weight so that group and outcome look
  independent in training. Features and labels stay unchanged.
- Groups treated as privileged: male, non-Black, aged 25-65.
- Compared with three other bias-reduction methods, applied before, during and after training.

**Results (p11)**

| Version | Balanced accuracy | Disparate impact (1 = equal) | Equal opportunity gap (0 = equal) |
|---|---|---|---|
| Original data | 84.3% | 0.750 | -0.118 |
| Reweighting | 80.2% | 1.012 | 0.001 |
| Disparate impact remover | 67.7% | 0.913 | -0.017 |
| Adversarial debiasing | 65.5% | 0.835 | -0.022 |
| Calibrated equalised odds | 62.9% | 0.132 | -0.025 |

**What the authors conclude.** Removing bias before training works best. Fairness cost about 4
percentage points of accuracy.

**Notes**
- For calibrated equalised odds, the table gives a disparate impact of 0.132, but the text says it is
  above 1.25.
- Class balancing, splitting by patient and scores for `<30` are not reported.

## 6. The same topic across papers

### Class imbalance
| Approach | Used by | Reported effect |
|---|---|---|
| SMOTE | Hammoudeh, Sarthak, Hu, Ram, Liu | Ram: recall for `<30` still 0.005-0.013 in three classes |
| SMOTENC | Afridi | Recall 0.612 to 0.772 against no balancing |
| Class weights | Afridi | Recall 0.612 to 0.708 |
| Focal loss | Afridi | Recall 0.612 to 0.734 |
| Moderate class weight | Patro | Chosen to protect probability quality; no comparison given |
| Cut majority, repeat minority | Albahli | More consistent than SMOTE in their tests |
| Cut `NO` to the size of `>30` | Hu | Combined with SMOTE for `<30`; no comparison given |
| Choosing the cut-off | Patro | Youden's J on held-back rows. Liu recommends it but did not do it |

### New columns
| Column | Definition | Used by |
|---|---|---|
| Service utilisation | Outpatient + emergency + inpatient visits | Sarthak, Liu |
| Number of medication changes | Drugs whose dose went up or down | Hammoudeh, Sarthak, Liu |
| Number of diabetes drugs | Drugs not marked "No" | Patro; similar in Hammoudeh, Liu |
| Heavy utiliser | Inpatient visits x number of diagnoses | Patro |
| Clinical complexity | Diagnoses + procedures | Patro |
| Medical resource utilisation | Combines lab procedures and medications | Albahli |

### Treatment of columns
| Column | Choices |
|---|---|
| Diagnosis codes | 9 disease groups (Hu); two grouping levels (Liu); full codes as learned vectors (Sarthak) |
| Age | Middle of range (Hu, Liu); 6 bands (Patro); learned vector (Sarthak) |
| Admission and discharge codes | Merged to 2-3 groups (Hu); merged (Liu); kept (Afridi) |
| A1C and glucose | Ordered numbers (Hu); normal / abnormal / not tested (Sarthak) |
| Drug columns | Numbers for each status (Hu); changed or not (Sarthak); kept as categories (Patro) |
| `payer_code`, `medical_specialty` | Dropped (Hammoudeh, Hu, Albahli); kept (Sarthak) |
| Skewed counts | log(x + 1) (Sarthak, Albahli) |

### Which rows were kept
| Choice | Used by |
|---|---|
| First visit of each patient only | Hammoudeh, Sarthak |
| All visits, with patients kept on one side of the split | Liu, Afridi, Patro |
| Splitting by patient not mentioned | Hu, Raza, Ram, Albahli |
| Deaths removed | Sarthak, Ram, Afridi (Sarthak and Afridi also hospice) |
| Rows with missing values removed | Hu, Afridi |

### Features reported as most important
| Paper | Top features |
|---|---|
| Liu | Discharge disposition, service utilisation, inpatient visits, time in hospital, age |
| Afridi | Inpatient visits, number of diagnoses, emergency visits, time in hospital, medications |
| Patro | Inpatient visits x diagnoses, inpatient visits, emergency visits, age, length of stay |
| Albahli | Age, time in hospital, number of diagnoses |
| Sarthak | Medication changes, `diabetesMed`, `change`, diagnoses, insulin |

Earlier hospital use is at or near the top for Liu, Afridi and Patro, and close to zero for Sarthak,
who kept only first visits.

### Simple models against complex ones
| Paper | Logistic regression | Neural network | Best model |
|---|---|---|---|
| Liu, AUC | 0.63 | 0.58 | 0.64 XGBoost |
| Afridi, AUC | 0.690 | 0.740 | 0.861 CNN-LSTM |
| Albahli, accuracy | 0.604 | 0.694 | 0.963 random forest |
| Hu, three classes, accuracy | 0.453 | not tried | 0.648 gradient boosting |

### Limits the authors name
- The data is old (1999-2008), from the US only, and about 75% Caucasian (Liu, Afridi, Albahli).
- It lacks detailed lab values, vital signs, disease severity, whether patients take their
  medication, and social circumstances (Afridi).
- None of the papers tests its model on data from another source.

## 7. Earlier work the papers cite

Second-hand: we do not have these papers, and the numbers are as reported by the citing paper.

| Work | What it did | Result | Cited by |
|---|---|---|---|
| Strack et al., 2014 | Introduced the data. Measuring A1C was linked to fewer readmissions when diabetes was the main diagnosis | - | Liu |
| Rubin et al. | Logistic regression on 13 selected features (DERRI). A1C had little relation to `<30` | AUC 0.72 | Sarthak |
| Munnangi et al., 2015 | LASSO, LARS and stepwise selection, then several models; SVM best | AUC 0.633 | Sarthak |
| Bhuvan et al., 2016 | Compared naive Bayes, Bayes network, random forest, AdaBoost, neural network. Key features: inpatient visits, discharge, admission type | Precision-recall area 0.23-0.24 for `<30`, 0.65 for any readmission | Sarthak, Hu, Albahli |
| Mingle | A separate set of models for each age group | AUC 0.79 / 0.70 / 0.65, young to old | Hammoudeh, Sarthak |
| Chopra et al., 2017 | Recurrent network, unbalanced data | AUC 0.80-0.81 | Sarthak |
| Lin et al., 2018 | Log transforms, balancing, random forest | AUC 0.94 | Sarthak |
| Pham et al., 2019 | Combined 5 of 15 different models, picked for accuracy and for disagreeing with each other | 63.5% (called accuracy in the text, AUC in the table) | Sarthak |
| Goudjerkan et al., 2019 | Two-layer neural network, feature selection, SMOTE | AUC 0.95 | Sarthak |
| Hai et al., 2022 | LSTM over each patient's visit history, on different data (36,641 patients) | AUC 0.79, random forest 0.72 | Liu |
| Mukhopadhyay et al., 2023 | Zero-inflated negative binomial regression on the number of readmissions | - | Afridi |
| Shih et al., 2024 | Boruta and recursive feature elimination, then SVM | Accuracy 64.0% | Afridi |
