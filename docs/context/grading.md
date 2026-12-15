# Grading and lecturer expectations (condensed)

Source: `docs/course-text/Modulbewertung_DSCI.txt` (read the full text for details) and `Use-Case-Check_DSCI.txt`.

## Formal

- Module grade = 50 % report (Semesterarbeit) + 50 % written exam (60 min).
- Report: about 15 pages. The example project is `DSAI_HS23_Abgabe_Psacal_Wetter`.
- Deadline: **31.12.2026, 23:59**, upload on Moodle.

## Suggested report structure

1. Introduction / motivation / business context
2. Use case / business case
3. Evaluation concept: consequences of misclassifications derived from the business case → metrics and acceptable value ranges
4. Training: example images, main challenges, optimisation effort and resulting improvements
5. Evaluation: confusion matrix and precision-recall curves, interpreted
6. Discussion with respect to the use case
7. Optional: conclusion and recommendations

## Grading grid (weights out of 21)

| Criterion | Weight | Top score (4–5 points) means |
|---|---|---|
| Completion of the image classification | 6/21 | Confusion matrix for training **and** test data is shown and discussed |
| Image processing steps shown | 3/21 | Raw and processed examples, plus the relevant parameter values and/or processing steps explained |
| Confusion matrix presentation | 1/21 | Shown separately for training and test data |
| Use-case orientation | 2/21 | Use case specified quantitatively, plausible, quantification justified |
| Modelling discussion | 2/21 | Explanations offered, **systematic optimisation of model complexity**, train and test results clearly separated |
| Evaluation of the use case | 5/21 | Detailed performance presentation tied to the use case; **reasoned derivation of the minimum accuracy (or similar)** for practical use |
| Discussion | 2/21 | Critical assessment of results with respect to a realistic deployment |

Low scores in modelling: only changing preprocessing, epochs, learning rate etc. **At least one change to the network topology is required** (add/remove a Conv2D layer, etc.). The use-case prompt mentions comparing at least 3 architectures.

## The lecturer's explicit do's and don'ts

- Show your images, several per class, to illustrate within-class variation.
- Object extraction is optional if it doesn't work for the use case, but then **show that and how it failed** (e.g. no usable HSV thresholds).
- Change one thing at a time; a rudimentary learning curve (e.g. 10 vs. 30 images per class, or more data) is welcome.
- Quantities are random variables: give uncertainty (mean ± std over runs, or at least an estimate and its sources).
- Lock a test set away right after data collection. Is test accuracy consistent with validation accuracy?
- Precision and recall **per class**.
- 100 % training precision on a class with 2 examples doesn't mean it can't improve.
- Don't try to prove the results are great for commercial use. Assess them soberly.
- **Never use the loss as a metric**, and don't give target values for it.
- Don't just claim "precision matters more than recall" without detailed reasons. Consider the cost of all off-diagonal confusion-matrix cells. Ad hoc "precision > 0.9 and recall > 0.9" is not enough; justify the values.
- No platitudes ("classification is possible in principle"). What matters is whether it works well enough.
- A misclassification is not automatically cheap just because a human could check it; the system doesn't know when it's wrong.
- Write for the lecturer: he knows precision/recall, Keras and the Kaggle notebooks. Code snippets only for decisive, specific changes.

## Use-case check criteria (Use-Case-Check_DSCI)

A simpler alternative? · B classes really mixed in the process? · C manual preparation needed for the camera? · D is the classified feature what matters economically? · E error costs quantifiable in CHF/time? · F baseline without AI describable? · G can you get enough good images? · H hard borderline cases?

For this project, the natural use case is: **automating manual BORIS annotation of blinks in behavioural research**. Costs: annotator hours per video (CHF), missed blinks (false negatives) vs. false alarms requiring re-checking (false positives). Derive the minimum blink recall/precision from that.
