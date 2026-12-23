# NeuralBeam-6G — Phase 005 Final Report

## Objective
Evaluate temporal prediction and beam-ranking methods for predictive beam management.

## Experiments completed
- Temporal dataset construction and split verification.
- Pairwise ranking dataset construction and sampled semantic integrity audits.
- Siamese pairwise ranking baseline.
- Margin-aware ranking ablation.
- Relative temporal ranking model.
- Validation comparison and trajectory-cluster bootstrap.
- Locked test evaluation.
- Reproducible utility-ranking model experiment 005.40.
- Decision-level beam-selection pilot and score-direction diagnostic.

## Main findings

### Pairwise ranking
The relative temporal ranker improved pairwise accuracy and ROC-AUC over the original Siamese baseline on validation and locked test data.

Its log loss was worse on the locked test set, indicating that better discrimination did not guarantee better probability calibration.

### Decision-level beam selection
The 005.40 utility ranker performed poorly when selecting among all 64 candidate beams.

Reversing its score direction made performance substantially worse. Therefore, the issue is not a simple sign inversion.

Persistence substantially outperformed the utility ranker in the decision-level pilot.

### Research conclusion
Pairwise ranking performance does not necessarily translate into effective global beam selection. A future decision-level approach should optimize and evaluate the actual beam-selection objective directly.

## Limitations
- Decision-level pilot used 100 deterministic validation windows and 16 selected subcarriers, not the complete validation set.
- Cluster bootstrap used 18 independent validation trajectories.
- Results are simulation-based, not OTA or real-world radio validation.
- Physical CDL phase-convention validation remains an open limitation from earlier experiments.
- The utility ranker is not considered a successful beam-selection solution.

## Final status
Phase 005 establishes useful pairwise-ranking results and identifies a gap between pairwise discrimination and decision-level beam selection.

No claim of production-ready predictive beam management is made.
