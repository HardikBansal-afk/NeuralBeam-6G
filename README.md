# NeuralBeam-6G

### Predictive Beam Management for AI-Native Wireless Networks

```{=html}
<p align="center">
```
`<strong>`{=html}An experimental research project exploring Machine
Learning and Deep Learning for intelligent beam management in
next-generation wireless systems.`</strong>`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="https://img.shields.io/badge/Research-AI%20%2B%206G-2563eb"/>`{=html}
`<img src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c?logo=pytorch"/>`{=html}
`<img src="https://img.shields.io/badge/Wireless%20Simulation-NVIDIA%20Sionna-76b900?logo=nvidia"/>`{=html}
`<img src="https://img.shields.io/badge/Phase%20005-Closed-16a34a"/>`{=html}
```{=html}
</p>
```

------------------------------------------------------------------------

## Overview

NeuralBeam-6G investigates predictive beam management for
next-generation wireless communication systems.

Directional wireless links depend on selecting suitable beams as
propagation conditions and user mobility change. Conventional beam
selection reacts to observed channel conditions. This project explores
whether temporal learning models can use recent beam-power history to
rank candidate beams for future time horizons.

The research pipeline combines wireless channel modelling, antenna
arrays, spatial beamforming, OFDM analysis, mobility-aware temporal
datasets, neural ranking architectures and decision-level evaluation.

## NVIDIA 6G Developer Program

This work is being developed alongside learning and exploration through
the **NVIDIA 6G Developer Program**. The program provides an opportunity
to explore the technologies and research directions emerging around
AI-native wireless networks, including the NVIDIA wireless ecosystem,
Sionna and AI Aerial.

NeuralBeam-6G is an independent experimental project. It is not an
official NVIDIA project, product, deployment or endorsement.

------------------------------------------------------------------------

## Visual tour

### Spatial beamforming and codebook

```{=html}
<p align="center">
```
`<img src="results/beam_selection.png" alt="Conventional beam selection compared with user angle" width="82%"/>`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="results/beam_codebook.png" alt="Beam codebook visualization" width="82%"/>`{=html}
```{=html}
</p>
```
### CDL spatial channel experiments

```{=html}
<p align="center">
```
`<img src="results/cdl_beam_heatmap.png" alt="CDL beam heatmap" width="82%"/>`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="results/cdl_spatial_correlation.png" alt="CDL spatial correlation" width="82%"/>`{=html}
```{=html}
</p>
```
### OFDM and frequency-selective analysis

```{=html}
<p align="center">
```
`<img src="results/ofdm_frequency_correlation.png" alt="OFDM frequency correlation" width="82%"/>`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="results/bandwidth_selectivity.png" alt="Bandwidth selectivity analysis" width="82%"/>`{=html}
```{=html}
</p>
```
### Predictive ranking --- Phase 005

```{=html}
<p align="center">
```
`<img src="results/phase_005/visualizations/NeuralBeam6G_Relative_Ranking_Premium.png" alt="Relative temporal ranking model comparison" width="100%"/>`{=html}
```{=html}
</p>
```
The Phase 005 comparison reports pairwise ranking performance on the
locked test set. The relative temporal model improved pairwise accuracy
and ROC-AUC over the original Siamese baseline at the evaluated 1 ms, 2
ms and 5 ms horizons.

See [`results/phase_005/`](results/phase_005/) for detailed figures and
reports.

------------------------------------------------------------------------

## Research objectives

1.  Simulate wireless propagation under representative fading and
    multipath channel models.
2.  Study spatial beamforming, antenna patterns and beam-selection
    behaviour.
3.  Analyse OFDM frequency selectivity, subcarrier behaviour and beam
    disagreement.
4.  Build trajectory-aware datasets containing historical beam-power
    observations and future targets.
5.  Train temporal neural models to compare and rank candidate beams.
6.  Evaluate learned ranking against baselines and distinguish pairwise
    metrics from actual beam-selection utility.
7.  Investigate temporal prediction, counterfactual analysis and
    decision-support methods.

## Architecture and workflow

``` mermaid
flowchart TD
    A[Wireless channel simulation] --> B[Spatial beamforming and codebooks]
    B --> C[CDL, TDL and OFDM analysis]
    C --> D[Mobility-aware data generation]
    D --> E[Temporal feature and target construction]
    E --> F[Siamese pairwise ranking]
    E --> G[Relative temporal ranking]
    F --> H[Validation and locked-test evaluation]
    G --> H
    H --> I[Decision-level evaluation]
    I --> J[Advanced temporal prediction]
```

## Technology stack

  Area                     Tools
  ------------------------ ------------------------------
  Programming              Python
  Deep learning            PyTorch
  Wireless simulation      NVIDIA Sionna
  Numerical computing      NumPy, SciPy
  Data analysis            Pandas
  Visualization            Matplotlib
  Experiment environment   Google Colab, Jupyter, macOS
  Version control          Git, GitHub

------------------------------------------------------------------------

## Research progress

### Phase 001 --- Conventional beamforming

**Status: Completed**

-   Conventional beam-selection experiments.
-   Antenna steering, beam codebooks and beam patterns.
-   Angular coverage and selected-beam behaviour.

### Phase 002 --- Rayleigh channel simulation

**Status: Completed**

-   Rayleigh fading channel experiments.
-   Channel-power behaviour and signal/noise characteristics.

### Phase 003 --- 3GPP TDL channel modelling

**Status: Completed**

-   TDL multipath channel experiments.
-   Delay and fading characteristics and channel-power distributions.

### Phase 004 --- CDL spatial beamforming and OFDM

**Status: Completed**

-   CDL spatial channel modelling and beamforming.
-   Beam-power distributions, angular behaviour and spatial correlation.
-   OFDM frequency correlation, bandwidth selectivity, subcarrier
    behaviour and beam disagreement.
-   Statistical and physical-angle validation artifacts.

### Phase 005 --- Predictive beam management

**Status: Closed**

This phase investigated temporal pairwise ranking of candidate beams at
future horizons of **1 ms, 2 ms and 5 ms**.

Key work: - Trajectory-aware temporal datasets and future beam labels. -
Pairwise beam-ranking datasets. - Siamese ranking baseline. -
Margin-aware ranking objective ablation. - Relative temporal ranking
architecture with explicit swap antisymmetry. - Validation comparison
and trajectory-cluster bootstrap analysis. - Frozen-model evaluation on
a locked test set. - Global utility and decision-level evaluation.

#### Locked-test pairwise ranking results

  -----------------------------------------------------------------------
  Horizon           Original       Relative       Original       Relative
                     Siamese       temporal        Siamese       temporal
                    accuracy       accuracy        ROC-AUC        ROC-AUC
  ----------- -------------- -------------- -------------- --------------
  1 ms                57.95%     **58.90%**        0.61599    **0.62565**

  2 ms                57.28%     **58.37%**        0.60619    **0.61825**

  5 ms                55.13%     **56.33%**        0.57582    **0.58919**
  -----------------------------------------------------------------------

Each horizon contains **373,248 pairwise test comparisons**.

The relative temporal model improved pairwise accuracy and ROC-AUC at
all three evaluated horizons. Its locked-test log loss was worse than
the baseline at all three horizons, indicating a calibration trade-off.

**Important distinction:** pairwise ranking quality is not the same as
global beam-selection quality. In the decision-level validation pilot,
the tested utility-ranker strategy performed substantially worse than
persistence. This is retained as a negative finding, not presented as a
successful beam-selection result.

See the [Phase 005 final
report](results/phase_005/PHASE_005_FINAL_REPORT.md), [closure
record](results/phase_005/PHASE_005_CLOSURE.json), and [Phase 006
handoff](results/phase_005/PHASE_006_HANDOFF.md).

### Phase 006 --- Advanced temporal prediction

**Status: Next research phase**

Investigate stronger temporal representations and prediction methods,
including Transformer-based approaches. Evaluation will continue to
distinguish predictive metrics from decision-level utility and compare
against persistence baselines.

------------------------------------------------------------------------

## Repository structure

``` text
NeuralBeam-6G/
├── notebooks/
│   └── NeuralBeam_005_19_Cloud.ipynb
├── src/
│   └── neuralbeam/
│       ├── agents/
│       ├── counterfactual/
│       ├── data/
│       ├── orchestration/
│       └── simulation/
├── experiments/
├── results/
│   ├── phase_005/
│   │   ├── visualizations/
│   │   ├── PHASE_005_CLOSURE.json
│   │   ├── PHASE_005_FINAL_REPORT.md
│   │   └── PHASE_006_HANDOFF.md
│   └── ...
├── pyproject.toml
├── requirements.txt
└── README.md
```

Large generated datasets and model checkpoints are intentionally not
tracked in Git.

## Getting started

### Clone

``` bash
git clone https://github.com/HardikBansal-afk/NeuralBeam-6G.git
cd NeuralBeam-6G
```

### Environment

**macOS / Linux**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

``` powershell
python -m venv .venv
.venv\Scripts\activate
```

### Install

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Explore `src/neuralbeam/simulation/` for channel and beamforming
implementations, `src/neuralbeam/data/` for dataset generation and
analysis, `notebooks/` for the Colab workflow, and `results/` for
figures, metrics and phase reports.

Some experiments require generated datasets that are intentionally
excluded from Git. Follow the relevant experiment documentation and
data-generation scripts before running those workflows.

------------------------------------------------------------------------

## Evaluation principles and limitations

The reported results are simulation-based experimental findings, not
over-the-air validation or deployment claims.

-   Pairwise ranking accuracy and ROC-AUC do not establish improved
    global beam selection.
-   The Phase 005 decision-level pilot used a limited validation sample
    and is not a full-scale evaluation.
-   Trajectory-cluster bootstrap analysis used 18 independent validation
    trajectories; inference is limited and conditional on those
    trajectories.
-   The relative temporal model showed a calibration trade-off, with
    worse locked-test log loss despite improved pairwise accuracy and
    ROC-AUC.
-   Physical CDL phase-convention validation remains an open limitation
    from earlier experiments.
-   Real-time inference latency, hardware deployment performance and OTA
    behaviour have not been established.

These limitations inform the next phase of development.

## Future directions

-   Transformer-based temporal beam prediction.
-   Decision-oriented ranking and beam-selection objectives.
-   Counterfactual modelling for beam-management decisions.
-   Reinforcement Learning for adaptive beam management.
-   Generative AI for interpreting and explaining model decisions.
-   Efficient inference under low-latency constraints.
-   Further evaluation using advanced wireless simulation environments.

## Acknowledgements

This project is informed by exploration through the **NVIDIA 6G
Developer Program** and by the open research and engineering ecosystems
around NVIDIA Sionna, PyTorch, NumPy and SciPy.

## Author

**Hardik Bansal**\
B.Tech --- Computer Science and Engineering

Interests: Artificial Intelligence, Machine Learning, Deep Learning,
wireless communication, 6G and predictive beam management.

-   GitHub: [HardikBansal-afk](https://github.com/HardikBansal-afk)
-   Project:
    [NeuralBeam-6G](https://github.com/HardikBansal-afk/NeuralBeam-6G)

------------------------------------------------------------------------

```{=html}
<p align="center">
```
`<strong>`{=html}NeuralBeam-6G`</strong>`{=html}`<br/>`{=html}
`<em>`{=html}Exploring the intersection of AI and next-generation
wireless communication.`</em>`{=html}
```{=html}
</p>
```
**Disclaimer:** NeuralBeam-6G is an independent research and engineering
project. It is not an official NVIDIA product, and participation in the
NVIDIA 6G Developer Program does not imply NVIDIA endorsement of this
repository or its results.
