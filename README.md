# NeuralBeam-6G 📡

### Towards AI-Native Wireless Networks Through Predictive Beam Management

```{=html}
<p align="center">
```
**An experimental research project exploring Machine Learning, Deep
Learning, wireless channel modelling, and predictive beam management for
next-generation wireless communication systems.**

```{=html}
</p>
```
```{=html}
<p align="center">
```
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch)
![Sionna](https://img.shields.io/badge/NVIDIA-Sionna-76B900?logo=nvidia)
![Research](https://img.shields.io/badge/Project-Research%20%26%20Development-38BDF8)
![Status](https://img.shields.io/badge/Status-Active-success)

```{=html}
</p>
```

------------------------------------------------------------------------

## Overview

As wireless communication evolves towards 6G, traditional
signal-processing approaches are expected to increasingly work alongside
AI-driven methods.

One important challenge is **beam management**.

In directional wireless communication systems, beam selection plays a
crucial role in maintaining reliable connectivity. However, changing
channel conditions and user mobility can make selecting an appropriate
beam challenging.

**NeuralBeam-6G** explores whether temporal Machine Learning and Deep
Learning models can anticipate future beam behaviour and contribute to
more intelligent beam-management strategies.

The project combines wireless channel simulation, spatial beamforming,
OFDM analysis, temporal dataset engineering, and neural ranking
architectures into an experimental research pipeline.

The broader objective is to investigate the potential of AI-native
wireless systems under predictive and low-latency constraints.

## NVIDIA 6G Developer Program

This project is being developed as part of my learning and exploration
through the **NVIDIA 6G Developer Program**.

The program provides an opportunity to explore NVIDIA's wireless AI
ecosystem, including technologies such as NVIDIA Sionna and AI Aerial,
and investigate the intersection of accelerated computing, Machine
Learning, and next-generation wireless communication.

NeuralBeam-6G is an independent experimental research project. Its
current simulation results should not be interpreted as deployment or
validation on NVIDIA production radio infrastructure.

------------------------------------------------------------------------

## Research Objectives

-   Model wireless propagation and fading under different channel
    conditions.
-   Understand spatial beamforming and beam-selection behaviour.
-   Explore multipath propagation and spatial channel characteristics.
-   Investigate OFDM and MIMO-related signal-processing behaviour.
-   Construct trajectory-aware temporal datasets for predictive beam
    management.
-   Develop Deep Learning architectures for future beam ranking.
-   Evaluate learned approaches against conventional decision-making
    baselines.
-   Explore advanced temporal architectures for AI-assisted wireless
    systems.

------------------------------------------------------------------------

## System Architecture

``` mermaid
flowchart TD
    A[Wireless Channel Modelling] --> B[Spatial Beamforming]
    B --> C[Channel and Beam Analysis]
    C --> D[OFDM and MIMO Experiments]
    D --> E[Temporal Dataset Engineering]
    E --> F[Deep Learning Models]
    F --> G[Pairwise Beam Ranking]
    G --> H[Decision-Level Evaluation]
    H --> I[Advanced Temporal Prediction]
    I --> J[Future AI-Native Beam Management]
```

### Major Components

  -----------------------------------------------------------------------
  Component                           Description
  ----------------------------------- -----------------------------------
  Channel Simulation                  Rayleigh, TDL and CDL channel
                                      modelling

  Beamforming                         Antenna arrays, steering vectors
                                      and beam codebooks

  Spatial Analysis                    Beam coverage, angular distribution
                                      and spatial correlation

  OFDM Analysis                       Frequency correlation, beam
                                      dispersion and bandwidth studies

  Temporal Dataset                    Historical beam-power observations
                                      and future targets

  Deep Learning                       Siamese and relative temporal
                                      ranking architectures

  Evaluation                          Pairwise metrics, decision-level
                                      metrics and persistence comparisons
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## Technology Stack

  Category              Technologies
  --------------------- -----------------------------------------
  Programming           Python
  Deep Learning         PyTorch
  Wireless Simulation   NVIDIA Sionna
  Numerical Computing   NumPy, SciPy
  Data Processing       Pandas
  Visualization         Matplotlib
  Development           Jupyter Notebook, Google Colab, VS Code
  Version Control       Git and GitHub

------------------------------------------------------------------------

## Research Progress

The project is being developed through sequential experimental phases.

### Phase 001 --- Conventional Beamforming

**Status: Completed**

-   Implemented conventional beam-selection experiments.
-   Explored antenna steering and beam codebooks.
-   Investigated beam coverage and antenna patterns.
-   Analysed beam-selection behaviour against user-angle variation.

### Phase 002 --- Rayleigh Channel Simulation

**Status: Completed**

-   Implemented Rayleigh fading channel experiments.
-   Examined channel-power behaviour.
-   Investigated signal and noise power characteristics.

### Phase 003 --- 3GPP TDL Channel Modelling

**Status: Completed**

-   Explored 3GPP TDL channel models.
-   Investigated multipath fading and delay characteristics.
-   Analysed channel-power distributions and fading behaviour.

### Phase 004 --- CDL Spatial Beamforming and OFDM

**Status: Completed**

-   Explored CDL spatial channel modelling.
-   Implemented spatial beamforming experiments.
-   Investigated beam-power distributions and angular characteristics.
-   Analysed OFDM frequency correlation and subcarrier behaviour.
-   Explored bandwidth, beam disagreement and power-loss
    characteristics.

### Phase 005 --- Predictive Beam Management

**Status: Closed**

This phase investigated whether temporal Deep Learning models could
learn future beam relationships.

Major developments:

-   Constructed trajectory-aware temporal datasets.
-   Created pairwise beam-ranking datasets.
-   Developed a Siamese ranking baseline.
-   Investigated margin-aware ranking objectives.
-   Developed a relative temporal ranking architecture.
-   Conducted validation comparisons and trajectory-cluster bootstrap
    analysis.
-   Evaluated frozen models on a locked test set.
-   Investigated global utility-based beam selection.

#### Relative Temporal Ranking --- Locked Test Results

  Prediction Horizon     Siamese Accuracy   Relative Temporal Accuracy
  -------------------- ------------------ ----------------------------
  1 ms                             57.95%                       58.90%
  2 ms                             57.28%                       58.37%
  5 ms                             55.13%                       56.33%

  Prediction Horizon     Siamese ROC-AUC   Relative Temporal ROC-AUC
  -------------------- ----------------- ---------------------------
  1 ms                           0.61599                     0.62565
  2 ms                           0.60619                     0.61825
  5 ms                           0.57582                     0.58919

Each horizon contains 373,248 pairwise test comparisons.

The relative temporal model improved pairwise accuracy and ROC-AUC
across all three horizons.

However, its locked-test log loss was worse than the baseline across all
horizons, indicating a calibration trade-off.

**Important research finding:** Improved pairwise ranking performance
does not necessarily translate into improved global beam-selection
decisions.

The utility-ranking experiment demonstrated that the tested learned
decision strategy performed substantially worse than persistence in the
evaluated decision-level pilot.

This distinction is an important direction for future research.

### Phase 006 --- Advanced Temporal Prediction

**Status: Planned / In Progress**

The next stage will investigate more advanced temporal learning
approaches, including Transformer-based architectures.

Research directions include:

-   Temporal representation learning.
-   Transformer-based beam prediction.
-   Long-range temporal dependencies.
-   Prediction across multiple future horizons.
-   Decision-oriented evaluation against persistence baselines.

------------------------------------------------------------------------

## Project Structure

The repository is organized to separate simulation modules, experiments,
research documentation, and generated results.

``` text
NeuralBeam-6G/
├── data/
├── docs/
├── experiments/
├── notebooks/
├── results/
│   ├── beam_codebook.png
│   ├── beam_coverage_heatmap.png
│   ├── beam_patterns.png
│   ├── cdl_beam_heatmap.png
│   ├── cdl_spatial_correlation.png
│   ├── multipath_analysis.png
│   ├── ofdm_frequency_correlation.png
│   └── ...
├── src/
│   └── neuralbeam/
│       ├── agents/
│       ├── counterfactual/
│       ├── data/
│       ├── orchestration/
│       └── simulation/
├── tests/
├── pyproject.toml
├── requirements.txt
└── README.md
```

*The structure above represents the major project areas; individual
modules and files may evolve as development continues.*

------------------------------------------------------------------------

## Installation

### 1. Clone the repository

``` bash
git clone https://github.com/YOUR_USERNAME/NeuralBeam-6G.git
cd NeuralBeam-6G
```

### 2. Create a virtual environment

``` bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

``` bash
source .venv/bin/activate
```

**Windows**

``` bash
.venv\Scripts\activate
```

### 3. Install dependencies

``` bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install the project in editable mode

``` bash
pip install -e .
```

### 5. Verify the environment

``` bash
python -c "import torch; import sionna; print('PyTorch:', torch.__version__); print('Sionna:', sionna.__version__)"
```

Individual experiments are maintained in their respective modules,
notebooks, and experiment scripts. Refer to the corresponding experiment
documentation for execution instructions.

------------------------------------------------------------------------

## Experimental Results and Visualizations

The `results/` directory contains visual outputs from the wireless
simulation and signal-processing experiments.

These include:

-   Beam coverage heatmaps.
-   Antenna beam patterns.
-   CDL beam-power visualizations.
-   Multipath analysis.
-   Spatial correlation matrices.
-   Angular distributions.
-   OFDM frequency-correlation plots.
-   Bandwidth and beam-disagreement comparisons.

The results are intended to illustrate experimental behaviour and
support further analysis.

------------------------------------------------------------------------

## Research Limitations

NeuralBeam-6G is an ongoing experimental research project.

1.  Current results are primarily based on simulation rather than
    over-the-air radio measurements.
2.  Pairwise ranking improvements have not yet demonstrated
    corresponding improvements in global beam-selection decisions.
3.  Decision-level evaluation of the utility ranker has been conducted
    on a limited validation pilot.
4.  Trajectory-cluster bootstrap analysis is based on 18 independent
    validation trajectories.
5.  Physical CDL phase-convention validation remains an open issue from
    earlier experiments.
6.  Real-time inference, deployment latency and hardware-level radio
    performance have not yet been established.

These limitations will guide subsequent experimental phases.

------------------------------------------------------------------------

## Future Research Directions

-   Transformer-based temporal beam prediction.
-   More effective decision-level beam-selection objectives.
-   Counterfactual modelling for beam-management decisions.
-   Reinforcement Learning for adaptive beam management.
-   Generative AI for interpreting and explaining model decisions.
-   Efficient inference under low-latency constraints.
-   Further validation using advanced wireless simulation environments.

------------------------------------------------------------------------

## Acknowledgements

I am grateful for the opportunity to explore next-generation wireless
technologies through the **NVIDIA 6G Developer Program**.

I would also like to acknowledge the open-source research ecosystem,
particularly NVIDIA Sionna and the PyTorch community, for enabling
experimentation in wireless simulation and Deep Learning.

------------------------------------------------------------------------

## Author

**Hardik Bansal**

B.Tech --- Computer Science and Engineering

**Research Interests** - Artificial Intelligence and Machine Learning -
Deep Learning - Wireless Communication - 6G and AI-Native Networks -
Predictive Beam Management

GitHub: [HardikBansal-afk](https://github.com/HardikBansal-afk)

------------------------------------------------------------------------

```{=html}
<p align="center">
```
**NeuralBeam-6G**

*Exploring the intersection of AI, accelerated computing and
next-generation wireless communication.*

```{=html}
</p>
```
**Disclaimer:** NeuralBeam-6G is an independent research and engineering
project. It is not an official NVIDIA product or an NVIDIA-endorsed
implementation. References to NVIDIA technologies describe the tools and
ecosystem being explored.
