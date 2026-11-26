<p align="center">
  <img src="RadiologyHedging/figures/banner.png" alt="Hedge phrases fading from certain on the left to doubtful on the right" width="100%">
</p>

# **Reading Between the Hedges: Calibrating Uncertainty Language in Chest Radiology Reports**

## **Abstract**

Radiologists express doubt in words such as "likely", "possible" and "cannot exclude". We audit how well those words track what happens later. Using 227,106 MIMIC-III chest radiology reports, we compare each hedge state with an ICD-9 outcome on the same admission, test how a fine-tuned Bio_ClinicalBERT responds to controlled hedge edits, and ask what a conformal deferral rule (a threshold calibrated to bound the miss rate) does when it ignores hedging. Under our main lexicon, hedges are ordered as expected (plainly stated > probable > possible > negated) for all four findings, though the probable class moves under a stricter lexicon. They are also weak signals: "possible effusion" is confirmed in 5.8% of admissions against 13.3% for a plain statement. Net of a neutral-word control, the model's score changes by only 12–43% of the change the data imply, and among hedge cues it reacts most to "cannot exclude", the weakest cue. A global conformal threshold clears 8–14% of confirmed findings in reports that do not mention the finding, against 0.5–2.6% for plainly stated findings, and hedge-level thresholds bring the miss rate back to about 5% in most cells. The possible-class result is consistent with MIMIC-IV for three of four findings on each outcome. Our hedge lexicon and outcome proxy have not been validated by clinicians.

<div align="center">

| Question | Finding |
|---|---|
| Do hedges mean what they say? | Ordered as expected (lexicon v1), but weak: possible effusion 5.8% confirmed against 13.3% for a plain statement; possible pneumonia 20.2% against 24.7% |
| Which cue is weakest? | "Cannot exclude": confirmed 0.58 times as often as a plain statement, and negated in the next report 1.50 times as often |
| Does the model know? | Seed-mean AUROC gain (the probability that a confirmed case outranks an unconfirmed one) over TF-IDF is 0.003–0.027, and net of a control its edit response is 12–43% of what the data imply |
| Can hedge-aware training fix that? | It raises response to inserted hedges but leaves natural-report AUROC and calibration unchanged within seed variation |
| Is a global deferral threshold safe? | Not for reports that do not mention the finding: 8–14% of confirmed cases missed against a 5% target (up to 17.8% for negated effusion) |
| Does it replicate? | The possible-class lowering is consistent in MIMIC-IV for three of four findings on each outcome; the probable-class results are mixed |

</div>

## **1. Introduction**

A radiology report is written for a reader who must decide what to do next. When it says "possible effusion" or "cannot exclude pneumonia", the writer is telling the reader how far to trust the finding. Radiologists themselves disagree about what such phrases convey (Shinagare et al., 2019), and downstream language models must still read them. We ask three questions. How often is a hedged finding later confirmed, compared with a plainly stated one (RQ1)? Does a fine-tuned clinical language model respond to hedge wording as the data say it should (RQ2)? And what happens when a calibrated "defer to a human" rule does not know about hedging (RQ3)?

The answers are mostly modest. Hedges carry less information than they sound, the model reacts weakly to them, and a hedge-aware training change does not carry over to natural reports. The work is a pilot on one hospital system with an unvalidated lexicon and a noisy outcome, and we state those limits throughout.

Section 2 describes the data, Section 3 the method and Section 4 the evaluation design. Sections 5 to 10 report the results: calibration of hedges and lexicon checks (RQ1), the model and its probes (RQ2), an augmentation experiment, conformal deferral (RQ3) and a replication in MIMIC-IV. Sections 11 to 14 discuss the results, their limits and the ethics of the data use, and Section 15 explains how to reproduce the work.

## **2. Data and Labels**

We use the radiology reports in MIMIC-III: 522,279 reports from 37,351 patients. The analysis covers the 227,106 chest reports linked to an admission (39,360 admissions). A report is a chest report if its examination line mentions the chest. We study four findings: pneumonia (including consolidation and infiltrate), pleural effusion, pneumothorax and edema (including congestive heart failure).

The **outcome** is an ICD-9 code for the finding on the same admission. This is a noisy proxy for truth. It can be circular with the report, and it includes heart failure for "edema" and pleurisy or iatrogenic codes for effusion and pneumothorax. A finding is **confirmed** if its code is present. The ICD-9 codes are 481–486 for pneumonia, 511 for effusion, 512 for pneumothorax, and 428 or 5184 for edema.

Across the corpus, 63% of reports contain a hedge cue (MRI 83%, CT 78%, ultrasound 54%). Hedge use rises with age (60% under 40, 67% at 80+) and shows no sex difference.

The reports are patient text. They stayed on the local machine, and nothing in this repository contains report text.

## **3. Method**

**Assertion states.** For each finding in each report, a regular-expression lexicon assigns one of five states: absent (not mentioned), negated, affirmed (stated plainly), hedged-probable ("likely", "consistent with", "suggestive") or hedged-possible ("possible", "may", "cannot exclude", "versus", "?"). Lexicon v1 matches cues anywhere. A stricter lexicon v2 removes the indication text and scopes each cue to the finding's own clause, and we use it as a sensitivity check.

<p align="center">
  <img src="RadiologyHedging/figures/fig_pipeline.png" alt="Figure 1: study pipeline" width="760">
</p>

<p align="center"><b>Figure 1.</b> <i>Study pipeline. Chest reports are labelled with assertion states (highlighted) and an ICD-9 outcome, split by patient, and used to train and compare models; four analyses and three external checks follow.</i></p>

**Models.** Bio_ClinicalBERT is fine-tuned as a multi-label classifier for the four findings on impression-first text (70,000 training reports, 2 epochs, 3 seeds per model set). It is trained on the ICD outcomes and never sees the lexicon states. The baselines are demographics only, hedge state plus demographics, and TF-IDF logistic regression.

**Hedge-edit probes.** Starting from reports where no mention of a finding carries a negation or hedge cue in its own clause, we insert one cue before every mention and record the mean change in the model's logit for that finding. A **logit** is the model's score before it is turned into a probability. We compare the change with the change the data imply for moving a finding from affirmed to the same state, and use the neutral word "visible" as a control.

**Conformal deferral.** For each finding, a split-conformal threshold on the model score clears the finding in a report when the score falls below the threshold. The threshold is set so that about 5% of confirmed findings are cleared (α = 0.05), and clearing a confirmed finding counts as a **miss**. Efficiency is the share of unconfirmed findings that are cleared. We compare one global threshold with hedge-level thresholds, a separate threshold for each hedge state (Mondrian conformal). Cells with fewer than 40 confirmed cases in the calibration half fall back to the global threshold.

**Hedge-aware augmentation.** In 30% of training reports we insert a hedge before every mention of a plainly stated finding and shrink that finding's training target by the ratio of hedged to affirmed confirmation in the training folds (0.53–0.84, listed in [`RadiologyHedging/docs/PROJECT_SUMMARY.md`](RadiologyHedging/docs/PROJECT_SUMMARY.md)). A second version, held-out-cue augmentation, trains on only "possible", "may represent", "probable" and "suggestive of", so that "cannot exclude", "questionable", "likely" and "suspected" test transfer to unseen cues.

## **4. Evaluation Design**

Splits are by patient: a hash of the subject identifier puts folds 0 to 5 in training, 6 and 7 in calibration and 8 and 9 in testing. MIMIC-III dates are shifted, so there is no temporal split. One random chest report per admission is used for calibration and testing. Intervals are 95% confidence intervals, and conformal results pool the calibration and test admissions and use 200 random patient-level half-and-half splits. Two independently trained model sets were used, each with three seeds. Set A (`finetune_reports.py`) feeds Table 3 and the conformal analysis in Section 9. Set B (`finetune_v2.py`) is a retrained baseline together with the augmented models, and feeds the calibration within hedge states, the probes and Section 8. Language-model results are means over the three seeds. AUROC is the probability that a randomly chosen confirmed case scores higher than a randomly chosen unconfirmed one. Odds ratios are adjusted for age, sex and radiograph view, with patient-clustered standard errors. Kappa is chance-corrected agreement.

## **5. Do Hedges Mean What They Say?**

<p align="center">
  <img src="RadiologyHedging/figures/fig1_confirmation.png" alt="Figure 2: confirmation rate by hedge state" width="760">
</p>

<p align="center"><b>Figure 2.</b> <i>Confirmation rate by hedge state for the four findings (lexicon v1, one random report per admission, 95% intervals). Hatched bars mark the small pneumothorax hedged cells (n = 117 and 393).</i></p>

<div align="center">

| Finding | Negated | Affirmed | Hedged-probable | Hedged-possible |
|---|---|---|---|---|
| Pneumonia | 0.058 | 0.247 | 0.232 | 0.202 |
| Effusion | 0.015 | 0.133 | 0.082 | 0.058 |
| Pneumothorax | 0.009 | 0.105 | 0.085 | 0.056 |
| Edema | 0.177 | 0.447 | 0.336 | 0.317 |

</div>

<p align="center"><b>Table 1.</b> <i>Confirmation rate (ICD-9 code on the same admission) by assertion state, lexicon v1. For pneumothorax the hedged cells are small (117 and 393 admissions) and the probable interval overlaps the affirmed rate.</i></p>

The order affirmed > probable > possible > negated holds for four of four findings under lexicon v1 (Section 6 shows how this changes under v2). Hedged findings are confirmed less often than plain ones, and the possible class is the lowest of the hedged states. The probable class sits close to a plain statement for pneumonia (0.232 against 0.247, with overlapping intervals) and for pneumothorax.

Adjusted odds ratios against a plain statement point the same way. For the possible class they are 0.69 [0.62, 0.77] for pneumonia, 0.44 [0.35, 0.55] for effusion, 0.61 [0.53, 0.71] for edema and 0.36 [0.20, 0.65] for pneumothorax. For the probable class they are 1.00 [0.88, 1.15], 0.60 [0.50, 0.72] and 0.72 [0.63, 0.82] for pneumonia, effusion and edema.

Hedged edema confirmation rises from 8% under 40 to 50% at 80+, but this mirrors baseline prevalence, because heart failure is part of the edema outcome. The gap between possible and plain is stable across ages (−0.06 to −0.11), so we make no claim that hedge meaning depends on the patient.

**Cues differ.** Pooling pneumonia, effusion and edema, "cannot exclude" is the weakest cue.

<div align="center">

| Cue | Confirmation, relative to a plain statement | Negated in the next report, relative to a plain statement |
|---|---|---|
| Cannot exclude / not excluded | 0.58 [0.42, 0.74] | 1.50 [1.22, 1.79] |
| Probable | 0.73 [0.59, 0.87] | 0.85 [0.69, 1.00] |
| Possible | 0.73 [0.55, 0.92] | 1.38 [1.13, 1.62] |
| May / might / could | 0.74 [0.66, 0.82] | 1.37 [1.24, 1.51] |
| Suggestive | 0.76 [0.64, 0.88] | 1.31 [1.11, 1.52] |
| Likely | 0.87 [0.76, 0.98] | 0.87 [0.74, 1.00] |
| Consistent with | 0.89 [0.79, 1.00] | 0.75 [0.64, 0.87] |
| Concerning for | 1.57 [1.17, 1.97] | 0.83 [0.52, 1.13] |

</div>

<p align="center"><b>Table 2.</b> <i>Per-cue calibration under the clause-scoped lexicon, pooled over pneumonia, effusion and edema (cells with at least 80 mentions). A ratio below 1 in the first column means confirmed less often than a plain statement; a ratio above 1 in the second means negated more often in the next chest report.</i></p>

<p align="center">
  <img src="RadiologyHedging/figures/fig_cues.png" alt="Figure 3: per-cue calibration" width="760">
</p>

<p align="center"><b>Figure 3.</b> <i>Per-cue calibration, pooled over pneumonia, effusion and edema, as ratios to a plain statement (dashed line at 1) with 95% intervals; Table 2 also lists "probable" and "concerning for". Left: confirmation. Right: negation in the next chest report.</i></p>

A **follow-up outcome** that uses no billing code agrees. Of 179,106 index reports with a later chest report in the same admission (78.9% of chest reports have one), possible-class hedges are followed by a negated finding more often than plain statements (gaps of +2.8, +8.1, +16.0 and +0.9 points for pneumonia, effusion, pneumothorax and edema under lexicon v1; Table 5 gives the v2 values), and probable-class hedges are about equal.

## **6. Lexicon Sensitivity and Independent Checks**

The two lexicons agree on 87–94% of reports. Under v2 the order negated < possible < affirmed still holds, but for pneumonia and pneumothorax the probable class sits at or above the affirmed class (pneumonia: affirmed 0.264, probable 0.313, possible 0.225, negated 0.061; pneumothorax: affirmed 0.102, probable 0.136). The pneumonia probable-class odds ratio becomes 1.27 [1.09, 1.49], so that result depends on the lexicon, while the possible-class results hold for pneumonia, effusion and edema. Even under v2, which removes indication text, affirmed pneumonia is confirmed only about 26–27% of the time in this comparison sample, so the low rate is not an artefact of indication phrasing. It reflects the ICD proxy and possibly genuinely uncertain "affirmed" statements.

Three checks test the lexicon from outside, and none is clinician validation.

- **A hand-written challenge set** of 25 sentences with known answers: v1 got 17 correct and v2 got 23. The test is circular, because the sentences were written after v1's errors were known and v2 was built to fix them, so it tests the rules and not the corpus.
- **BioScope** (biomedical literature with human-annotated cues). "May", "suggest", "might", "likely" and "possible" are speculation cues with precision of about 0.9–1.0, but "consistent with" scores 0.02, "differential" 0.00 and "?" 0.00. The radiology portion of BioScope is masked, so this is not radiology validation.
- **medSpaCy ConText** on 8,000 radiology sentences, in three classes (negated, plain, uncertain): overall agreement is 0.74 for v1 and 0.79 for v2 (kappa 0.52 and 0.58). Negation agrees well (93–94% of our negated sentences). Our uncertain class is broader than ConText's: ConText calls 71–78% of our uncertain sentences plain. Where v1 and v2 differ, medSpaCy sides with v2 78% of the time against 19% for v1.

Two local checks with a 3B language model were unusable as validation, since each labelled one class with a strong bias in the opposite direction. We report them in [`RadiologyHedging/results/`](RadiologyHedging/results/) as an unresolved negative. Hand-labelling about 100 corpus sentences, or clinician annotation, is the first thing to do next.

## **7. Does the Model Know?**

<div align="center">

| Finding | Demographics | Hedge state + demographics | TF-IDF | Bio_ClinicalBERT |
|---|---|---|---|---|
| Pneumonia | 0.569 | 0.707 | 0.776 | 0.796 ± 0.002 |
| Effusion | 0.579 | 0.751 | 0.795 | 0.799 ± 0.004 |
| Pneumothorax | 0.515 | 0.776 | 0.811 | 0.838 ± 0.012 |
| Edema | 0.705 | 0.779 | 0.821 | 0.824 ± 0.002 |

</div>

<p align="center"><b>Table 3.</b> <i>Test AUROC for the four findings (Bio_ClinicalBERT, model set A: mean ± sd over three seeds).</i></p>

The model discriminates slightly better than TF-IDF but responds weakly to hedge edits. Its seed-mean gain over TF-IDF is 0.003 to 0.027 AUROC. A three-seed ensemble beats TF-IDF by +0.027 [0.015, 0.038] for pneumonia, +0.014 [−0.004, 0.031] for effusion (the interval includes zero), +0.039 [0.012, 0.067] for pneumothorax and +0.009 [0.001, 0.017] for edema. Our interest is in how the model handles hedges, not in accuracy. Inside natural hedge states (set B baseline), predicted and observed rates agree well for edema (affirmed 0.542 predicted against 0.543 observed). The model over-predicts elsewhere, for example hedged-possible effusion at 0.106 against 0.073 and negated pneumonia at 0.132 against 0.052.

<p align="center">
  <img src="RadiologyHedging/figures/fig3_probes.png" alt="Figure 4: hedge-edit probes" width="760">
</p>

<p align="center"><b>Figure 4.</b> <i>Mean change in the model's logit when a cue is inserted before every mention of an affirmed finding (baseline model, three seeds). The dashed line is the change the data imply for affirmed to possible, bars are raw values (not net of the control), and "visible" is the neutral control.</i></p>

**The model reacts weakly to hedge wording.** For the possible class, the data imply a logit change of −0.21 for pneumonia, −0.75 for effusion, −1.16 for pneumothorax and −0.51 for edema. The baseline model (set B) moves by −0.08, −0.06, −0.25 and −0.13 (raw; −0.09, −0.10, −0.22 and −0.06 net of the neutral word "visible"), which is 12–43% of the data-implied change. "Probable", "likely" and "suspected" are close to ignored (changes of −0.09 to +0.06). "Cannot exclude" moves the score by −0.21 to −0.69 (raw), about as much as negation does (−0.18 to −0.60). This is the direction the data suggest, since "cannot exclude" is also the weakest cue in Table 2. The expected order negated ≤ possible ≤ original holds in 68–88% of reports. The word "right" is not a neutral control, because it adds localisation information (+0.12 to +0.27), and "visible" is the usable control. A hedge-removal probe could not be interpreted, since removing cues also deletes neighbouring words, and we do not use it for any claim.

## **8. Hedge-Aware Augmentation**

<p align="center">
  <img src="RadiologyHedging/figures/fig4_augmentation.png" alt="Figure 5: augmentation experiment" width="760">
</p>

<p align="center"><b>Figure 5.</b> <i>Left: raw mean logit change when "possible" is inserted, for the baseline, hedge-aware and held-out-cue models, against the data-implied change (the figures in the text are net of the neutral control). Right: test AUROC on natural reports, mean and standard deviation over three seeds.</i></p>

Augmentation raises the model's response to inserted hedges. For the possible class, net of "visible", the augmented model moves by −0.16, −0.24, −0.35 and −0.26 for pneumonia, effusion, pneumothorax and edema, against −0.09, −0.10, −0.22 and −0.06 for the baseline and −0.21, −0.75, −1.16 and −0.51 implied by the data. Three caveats apply. The probe cues are the same words used in training, so this is in-distribution. The augmented model also lowers its score for the neutral word "visible" and moves all hedge words about equally, so it partly learned that any word before a mention lowers the score. For pneumonia the data imply almost no effect of "probable" (+0.01), yet the augmented model gives −0.19, so there it moves away from the data.

A second model trained only on "possible", "may represent", "probable" and "suggestive of" tests transfer to held-out cues. Net of the neutral control, its response to "cannot exclude" equals the baseline's (−0.25, −0.22, −0.65 and −0.38 against −0.22, −0.25, −0.66 and −0.31), so that cue tests nothing about transfer, because the baseline already reacted to it. "Likely" and "suspected" move a little more than at baseline, and the neutral word is still lowered.

**Natural reports are unchanged.** Test AUROC is the same within seed variation (for example 0.795 against 0.797 for pneumonia; these use the set B baseline, which differs slightly from Table 3), predicted means per natural hedge state differ by at most about 0.015, and conformal miss rates by hedge state are essentially unchanged. The experiment therefore cannot say whether hedge insensitivity contributes to the deferral gaps in Section 9. It shows only that sensitivity trained on edits does not carry over to natural text.

## **9. Conformal Deferral**

<div align="center">

| Finding | Threshold | Absent | Negated | Affirmed | Probable | Possible | Unconfirmed cleared |
|---|---|---|---|---|---|---|---|
| Pneumonia | Global | 9.1% | 12.4% | 2.3% | 3.2% | 1.7% | 32.6% |
| | Hedge-level | 5.0% | 4.2% | 4.9% | 4.1% | 4.6% | 26.3% |
| Effusion | Global | 8.1% | 17.8% | 2.6% | 6.0% | 13.4% | 30.1% |
| | Hedge-level | 4.6% | 16.9% | 4.9% | 6.0% | 13.4% | 29.0% |
| Pneumothorax | Global | 13.6% | 6.9% | 0.5% | – | – (n = 4) | 32.0% |
| | Hedge-level | 13.5% | 5.3% | 4.5% | – | – (n = 4) | 30.0% |
| Edema | Global | 9.3% | 5.2% | 1.6% | 3.5% | 5.2% | 37.5% |
| | Hedge-level | 5.0% | 4.8% | 5.0% | 5.1% | 4.3% | 32.2% |

</div>

<p align="center"><b>Table 4.</b> <i>Miss rate among confirmed cases by hedge state, α = 0.05, mean over three seeds (set A) and 200 patient-level half-and-half splits, and the share of unconfirmed findings cleared (efficiency). Cells with fewer than 40 confirmed cases in the calibration half fall back to the global threshold, so they show near-identical values in the two rows. "–" marks a cell with no confirmed cases or only four.</i></p>

<p align="center">
  <img src="RadiologyHedging/figures/fig2_conformal.png" alt="Figure 6: conformal miss rates by hedge state" width="760">
</p>

<p align="center"><b>Figure 6.</b> <i>Miss rate among confirmed cases by hedge state under a global and a hedge-level threshold at the 5% target. Bars are means over three seeds, whiskers the standard deviation across 200 splits, and hatching marks cells with fewer than 80 confirmed cases pooled (about 40 per calibration half), which often fall back to the global threshold. Numbers in brackets are confirmed cases.</i></p>

With one global threshold, 8–14% of confirmed findings are missed in reports that do not mention them (pneumonia 9.1%, effusion 8.1%, pneumothorax 13.6%, edema 9.3%). The rate reaches 17.8% for negated effusion, against 0.5–2.6% for plainly stated findings. These high rates are largely mechanical, because confirmed cases in silent or negated reports get low scores whatever the model does, and some are ICD noise. Hedge-level thresholds bring the miss rate back to about 5% in most cells, at an efficiency cost of 1.1–6.3 points of unconfirmed findings cleared. They also raise the miss rate for plainly stated findings from near zero to about 5%, so the repair redistributes protection from well-covered groups to poorly covered ones and does not add any. Where a cell holds too few confirmed cases, the repair does not apply and the gap stays (pneumothorax absent 13.5%, effusion negated 16.9%). Hedged effusion and pneumothorax cells hold few confirmed cases (37 to 44 and 0 to 4) and should not be interpreted. The same pattern holds when thresholds come from calibration folds only and the miss rate is measured once on the test folds, and when states come from lexicon v2.

## **10. Replication in MIMIC-IV**

We repeated the follow-up and ICD analyses on MIMIC-IV-Note radiology reports (238,776 chest reports from 57,045 patients) using combined ICD-9 and ICD-10 codes, with an ICD-10 mapping of our own (J12–J18, J90–J91, J93 and J95.81x, I50 and J81) that has not been validated.

<div align="center">

| Finding | Follow-up gap, possible against plain: MIMIC-III | MIMIC-IV | ICD odds ratio, possible against affirmed: MIMIC-IV |
|---|---|---|---|
| Pneumonia | +1.9 | +6.6 | 0.84 |
| Effusion | +6.2 | +5.5 | 0.46 |
| Pneumothorax | +12.7 | +14.4 | 1.88 |
| Edema | +1.0 | −0.5 | 0.70 |

</div>

<p align="center"><b>Table 5.</b> <i>Replication under lexicon v2. Follow-up gaps are points of resolved-negative rate (positive means the finding is more often negated later). The pneumothorax odds ratio rests on few cases (n = 167) and depends on the lexicon (0.33 under v1).</i></p>

<p align="center">
  <img src="RadiologyHedging/figures/fig_replication.png" alt="Figure 7: replication in MIMIC-IV" width="760">
</p>

<p align="center"><b>Figure 7.</b> <i>Replication in MIMIC-IV-Note under lexicon v2, with 95% intervals. Left: next-report negation gap against plain statements, in points. Right: adjusted odds ratios against affirmed (log scale; filled symbols are the possible class, open symbols the probable class). MIMIC-IV uses combined ICD-9 and ICD-10 codes, MIMIC-III ICD-9 only.</i></p>

In MIMIC-IV the possible-class effect points the same way as in MIMIC-III for pneumonia and effusion on both outcomes, for pneumothorax on follow-up only, and for edema on the ICD outcome only. The probable-class results are mixed (probable odds ratios 1.78, 0.68, 3.66 and 1.05), and the pneumothorax estimates are unreliable.

## **11. Discussion**

Hedges carry information, in the order a reader would expect, but less of it than the wording suggests. A plainly stated pneumonia is confirmed about a quarter of the time and a possible one about a fifth, so the distance between "is" and "possibly is" is small against this outcome. The cue "cannot exclude" is the clearest case: it is negated in the next report 1.5 times as often as a plain statement, is confirmed a little over half as often, and is the cue the model treats most like negation.

The fine-tuned model sits between the data and the words. It discriminates a little better than TF-IDF, it follows the strongest cue in roughly the right direction, and it largely ignores "probable", "likely" and "suspected". Training with inserted hedges changes how the model responds to edits but not what it predicts on natural reports.

For deferral, a single threshold hides who is under-protected. Reports that are silent about a finding, or negate it, hold confirmed cases that the model scores low, and hedge-level thresholds shift protection towards them, at a cost of 1.1–6.3 points of efficiency and at the expense of plainly stated findings. Hedged cells are too small to settle most questions about hedged reports. Who should carry the remaining risk is not a modelling question.

## **12. Contributions**

1. Hedge-level calibration against a downstream outcome, and not against human-judged probability.
2. Counterfactual hedge edits that compare what the data imply with what the model does, cue by cue.
3. Data-implied hedge augmentation, with the finding that edit-trained sensitivity does not transfer to natural-report predictions.
4. A conformal audit by hedge state, with the cost of hedge-level thresholds and where they fail.
5. A replication in a second corpus and independent checks of the lexicon.

Not new: conformal risk control, Mondrian groups, negation and hedge detection (Chapman et al., 2001; Harkema et al., 2009) and BERT on clinical reports. We have not checked the combination against a full literature search.

## **13. Limitations and Threats to Validity**

**Internal validity**

- The hedge lexicon is unvalidated against clinician labels. The challenge set is circular, BioScope is literature, and the 3B-model checks were unusable.
- The pneumonia probable-class result depends on the lexicon version.
- "Cannot exclude" is pooled with "possible", "may", "versus" and "?" in the main states, so only the per-cue analysis measures it alone.
- Hedge-level thresholds use the same lexicon states as the evaluation groups, so the repair holds by construction where it applies. The findings are where it fails and what it costs.
- Augmentation cues were not held out from the probes in the first version, augmentation does not use the clean-mention filter, and the data-implied benchmark uses calibration and test rates while the training ratios use training folds.

**Construct validity**

- The outcome is an ICD-9 code on the same admission. It is not radiological or pathological truth, and it may be circular with the report.
- "Deferral" is a statistical rule and was not tested with people. No clinician was in the loop and there was no reader study.

**External validity**

- One hospital system, MIMIC-III (2001–2012), with a patient-level random split and no temporal validation. The MIMIC-IV replication uses an unvalidated ICD-10 mapping.
- Hedged pneumothorax cells are small (117 and 393 admissions overall, 16 to 56 in the test folds), and the 40-case fallback cutoff is arbitrary.

## **14. Ethics and Data Use**

This is a retrospective analysis of de-identified data obtained under the PhysioNet credentialed data use agreement. No patient text, patient-level scores or model checkpoints are released, no clinical text was sent to an external service, and all language-model runs were local. The work is a research analysis and not a clinical tool. Any use of hedge-level thresholds or hedge-aware training in practice would need clinician validation first.

## **15. Repository Layout and Reproduction**

```
README.md                        this file
LICENSE                          MIT
RadiologyHedging/
  requirements.txt
  docs/PROJECT_SUMMARY.md        full write-up with every number and its caveat
  scripts/                       analysis code and resumable GPU queue runners (*.sh)
  tests/                         lexicon tests
  results/                       aggregate text reports (no patient-level rows)
  figures/                       the figures above
  data/                          not included; see data access
  outputs/                       written by the scripts; git-ignored
  checkpoints/                   fine-tuned models; git-ignored
```

<div align="center">

| Step | Scripts | Produces |
|---|---|---|
| 1. Select reports, states, outcomes, split | `prep_reports.py`, `profile_radiology.py` | `prep_report.txt`, `profile_report.txt` |
| 2. Lexicon v2 and lexicon checks | `lexicon_v2.py`, `lexicon_challenge.py`, `validate_lexicon.py`, `validate_lexicon2.py` | `lexicon_v2_report.txt`, `lexicon_challenge.txt`, `lexicon_validation*.txt` |
| 3. Calibration of hedges | `rq1_calibration.py`, `rq1_robust.py`, `cue_level.py`, `followup_outcome.py` | `rq1_report.txt`, `rq1_robust.txt`, `cue_level.txt`, `followup_outcome.txt` |
| 4. Fine-tuning (GPU) | `finetune_reports.py`, `finetune_v2.py` through `queue.sh`, `queue2.sh`, `queue4.sh`, `after_queue2.sh` | score files (not committed) |
| 5. Analysis of the models | `analyze_reports.py`, `analyze_v2.py`, `auc_bootstrap.py` | `analysis_final.txt`, `analysis_final_v1_admission_split.txt` (earlier admission-level splits), `analysis_v2.txt`, `auc_bootstrap.txt` |
| 6. Conformal deferral | `conformal_sd.py`, `conformal_untouched.py`, `conformal_v2states.py` | `conformal_sd.txt`, `conformal_untouched.txt`, `conformal_v2states.txt` |
| 7. External checks | `bioscope_check.py`, `ms_extract.py`, `ms_label.py`, `ms_compare.py` | `bioscope_check.txt`, `ms_compare.txt` |
| 8. MIMIC-IV replication | `mimic4_prep.py`, `m4_followup.py`, `m4_rq1.py` | `m4_followup.txt`, `m4_rq1.txt`, `m4_prep_counts.txt` |
| 9. Figures | `make_figures.py` (reads `results/` only), `make_pipeline_figure.py`, `make_banner.py` | `figures/` |

</div>

<p align="center"><b>Table 6.</b> <i>Scripts in run order and the result files each step produces.</i></p>

Setup uses Python 3.10 or later:

```
cd RadiologyHedging
python -m venv .venv
source .venv/bin/activate        # Linux or macOS; on Windows run .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest tests -q
```

Fine-tuning needs a GPU and takes about 40 minutes per seed. Run one heavy GPU job at a time. The `.sh` runners chain the training and analysis steps and read a `PYTHON` environment variable for the interpreter. The medSpaCy labelling step (`ms_label.py`) needs medSpaCy in its own environment.

**Data access.** MIMIC-III, MIMIC-IV and MIMIC-IV-Note are available from PhysioNet after credentialing and signing the data use agreement. They are not included here, and neither are model checkpoints, scores or any other file derived from them at patient level. Set `MIMIC_III_DIR` to the folder with the MIMIC-III tables (NOTEEVENTS, ADMISSIONS, PATIENTS, DIAGNOSES_ICD), `MIMIC_IV_NOTE_RADIOLOGY` to the MIMIC-IV-Note radiology file and `MIMIC_IV_HOSP_DIR` to the MIMIC-IV hosp tables. The BioScope corpus is not redistributed; `bioscope_check.py` expects it under `external/bioscope_download/`.

## **16. References**

1. Shinagare, A. B. et al. (2019). Radiologist preferences, agreement, and variability in phrases used to convey diagnostic certainty in radiology reports. Journal of the American College of Radiology.
2. Chapman, W. W., Bridewell, W., Hanbury, P., Cooper, G. F. and Buchanan, B. G. (2001). A simple algorithm for identifying negated findings and diseases in discharge summaries. Journal of Biomedical Informatics 34(5), 301–310.
3. Harkema, H., Dowling, J. N., Thornblade, T. and Chapman, W. W. (2009). ConText: an algorithm for determining negation, experiencer, and temporal status from clinical reports. Journal of Biomedical Informatics 42(5), 839–851.
4. Irvin, J. et al. (2019). CheXpert: a large chest radiograph dataset with uncertainty labels and expert comparison. Proceedings of the AAAI Conference on Artificial Intelligence 33(1), 590–597.
5. Vincze, V., Szarvas, G., Farkas, R., Móra, G. and Csirik, J. (2008). The BioScope corpus: biomedical texts annotated for uncertainty, negation and their scopes. BMC Bioinformatics 9(Suppl 11), S9.
6. Alsentzer, E. et al. (2019). Publicly available clinical BERT embeddings. Proceedings of the 2nd Clinical Natural Language Processing Workshop, 72–78.
7. Johnson, A. E. W. et al. (2016). MIMIC-III, a freely accessible critical care database. Scientific Data 3, 160035.
8. Angelopoulos, A. N. and Bates, S. (2023). Conformal prediction: a gentle introduction. Foundations and Trends in Machine Learning 16(4), 494–591. arXiv:2107.07511.
9. Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L. and Schuster, T. (2024). Conformal risk control. International Conference on Learning Representations. arXiv:2208.02814.
10. Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning, PMLR 70, 1321–1330.
11. Ribeiro, M. T., Wu, T., Guestrin, C. and Singh, S. (2020). Beyond accuracy: behavioral testing of NLP models with CheckList. Proceedings of ACL, 4902–4912.
12. Lin, S., Hilton, J. and Evans, O. (2022). Teaching models to express their uncertainty in words. arXiv:2205.14334.

## **How to cite**

```
@misc{bondade2026hedging,
  author       = {Bondade, Navin},
  title        = {Reading Between the Hedges: Calibrating Uncertainty Language in Chest Radiology Reports},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/NavinBondade/radiology-hedging-audit}
}
```

A machine-readable version is in `CITATION.cff`.

## **Author**

Navin Bondade. Released under the MIT licence (see `LICENSE`).
