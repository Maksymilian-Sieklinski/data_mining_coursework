# Summary: the top 3 directions being explored

25 December 2026. Best model so far: urgency score **0.489**, three joined models, not yet verified. The first simple model scored 0.396. All three directions are paused, and each has a clear next step.

Scores below are ROC-AUC of `<30` on validation folds: 0.5 is guessing, and our models reach about 0.68 to 0.69.

## 1. Two routes back to hospital
- **Question:** does a hidden cause explain why the same column means different things after different discharges?
- **Found:** the first idea, a mix of planned care and relapse, gave no gain. A second idea works: a patient returns only if they fall ill again **and** can still come back to these hospitals. This raises the score by 0.003 on all 5 folds. It reproduces 71% of how effects on returning differ from patients sent home, against 37% without it.
- **Limit:** it says nothing about *when* patients return. The names of the two parts are our interpretation.
- **Next:** use this for whether patients return, and corrections by destination for when.

## 2. What the pairs of naive Bayes know
- **Question:** naive Bayes with pairs of columns finds patients that other models miss. What does it know?
- **Found:** for `<30`, mostly what other columns mean at each discharge destination, above all the diagnoses. 43 such pairs rank `<30` as well as 300. Pairs about how the visit was recorded add nothing for `<30`.
- **Limit:** we do not know yet why other models miss it. Giving a logistic regression the same pairs reaches 75% of the gain.
- **Next:** test whether those fitted pairs help the other models as much as counted ones do.

## 3. Discharge destination that does not fit the patient
- **Question:** does it matter how unusual a destination is for such a patient?
- **Found:** only a little (+0.001). What matters more is which *other* destination the patient resembles (+0.0055 on all 5 folds): 81 numbers give 83% of the gain of about 4,000 corrections. Resembling patients who died goes with an early return from home, but with no return after a nursing facility.
- **Limit:** part of the signal is how the visit was recorded, not the patient.
- **Next:** run the script that is ready.

## Also important
- **To do first in the next session:** check whether the best model survives on ways of recording it never saw. The plan is ready but no test was run. Other models lose 0.009 to 0.029 there.
- **Needs your answer:** `BLOCK_0.md`.
- Everything else needed to continue is in `HANDOVER.md`.
