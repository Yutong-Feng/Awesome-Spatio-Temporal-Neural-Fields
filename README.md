# Awesome Spatio-Temporal Neural Fields

[![alphaXiv DOI](https://img.shields.io/badge/alphaXiv-10.83249%2F91c6--w905-b31b1b)](https://doi.org/10.83249/91c6-w905)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25149673-blue)](https://doi.org/10.5281/zenodo.25149673)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](#contributing)

A curated reading list and taxonomy of **neural fields** (also known as **implicit neural representations**, or **INRs**) for **spatio-temporal data**, accompanying our survey paper:

> **Neural Fields for Learning Spatio-Temporal Data: A Survey**<br>
> Yutong Feng, Weiming Huang, Yutong Xia, Yuankai Wu, Yuxuan Liang*, See-Kiong Ng*<br>
> [[alphaXiv]](https://www.alphaxiv.org/abs/2612.neural-fields-spatiotemporal-data-survey) | [[DOI: 10.83249/91c6-w905]](https://doi.org/10.83249/91c6-w905) | [[Zenodo Archive]](https://doi.org/10.5281/zenodo.25149673)

Spatio-temporal data are often collected at irregular locations, times, and resolutions that rarely match where predictions are needed. This repository tracks neural field methods scattered across **spatio-temporal data mining (STDM)**, **scientific machine learning (SciML)**, and **GeoAI**, organized around a unified component-based formulation.

---

## Contents

- [Unified Formulation & Tasks](#unified-formulation--tasks)
- [Comparison of Surveyed Methods](#comparison-of-surveyed-methods)
- [Papers by Application Domain](#papers-by-application-domain)
  - [Air Quality & Environment](#air-quality--environment)
  - [Weather & Climate](#weather--climate)
  - [Ocean & Earth Observation](#ocean--earth-observation)
  - [Ecology & Species Distribution](#ecology--species-distribution)
  - [Traffic & Mobility](#traffic--mobility)
  - [Scientific Systems & PDE Dynamics](#scientific-systems--pde-dynamics)
- [Coordinate & Location Encoding (GeoAI)](#coordinate--location-encoding-geoai)
- [Adjacent Directions & Baselines](#adjacent-directions--baselines)
  - [Continuous Time-Series & Residual Fields](#continuous-time-series--residual-fields)
  - [Generative Fields, Neural Processes & Synthetic Pretraining](#generative-fields-neural-processes--synthetic-pretraining)
  - [Graph Kriging & Physics-Guided Baselines](#graph-kriging--physics-guided-baselines)
  - [Foundations & Related Surveys](#foundations--related-surveys)
- [Open Problems](#open-problems)
- [Citation](#citation)
- [Contributing](#contributing)

---

## Unified Formulation & Tasks

We represent a spatio-temporal neural field as a continuous mapping from query coordinates $(\mathbf{s}, t)$ and a finite observation set $\mathcal{O} = \{(\mathbf{s}_i, t_i, \mathbf{y}_i)\}_{i=1}^{N}$ to predictions:

$$\hat{u}(\mathbf{s}, t) = D_\theta\big(\gamma(\mathbf{s}, t),\, \mathbf{z}\big), \qquad \mathbf{z} = E_\phi(\mathcal{O})$$

- **Coordinate encoding ($\gamma$):** Maps planar, spherical ($\mathbb{S}^2$), or road-network coordinates and time into learnable features.
- **Observation conditioner ($E_\phi$):** Summarizes an unordered, variable-size observation set $\mathcal{O}$ into a context representation $\mathbf{z}$ (dropped in per-instance fitting).
- **Decoder ($D_\theta$):** Predicts the field value at any query $(\mathbf{s}, t)$ via global MLPs, local feature grids/tokens, or hybrid graphs.
- **Optional modules:** Latent dynamics $\mathbf{z}(t + \Delta t) = \Phi_\psi(\mathbf{z}(t), \Delta t)$ for forecasting beyond the observed window, and physics priors or differential penalties $\lambda \|\mathcal{N}[\hat{u}]\|^2$.

Under this formulation, common spatio-temporal tasks differ only in how the query set $\mathcal{Q}$ relates to the observation set $\mathcal{O}$:

| Task | Observed Set $\mathcal{O}$ | Query Set $\mathcal{Q}$ |
| :--- | :--- | :--- |
| **Spatial inference (Inf)** | Sensor sites at $t$ | Unmonitored points at $t$ |
| **Spatial extrapolation (Ext)** | Sites in one region | Sites in an unseen region |
| **Downscaling (DS)** | Coarse grid | Finer grid or arbitrary points |
| **Forecasting (Fc)** | Times up to $t$ | Future times after $t$ |
| **Imputation (Imp)** | Observed entries | Missing entries within observed records |

---

## Comparison of Surveyed Methods

Abbreviations: **Inf** (spatial inference), **Ext** (spatial extrapolation), **DS** (downscaling), **Fc** (forecasting), **Imp** (imputation), **AQ** (air quality), **RFF** (random Fourier features), **IDW** (inverse distance weighting), **RBF** (radial basis functions), **ADR** (advection-diffusion-reaction).

### Hybrid and Explicit Grid Methods

| Method | Venue | Encoding $\gamma$ | Conditioning $E_\phi$ | Decoder $D_\theta$ | Dynamics | Prior | Tasks | Domain |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [STFNN](https://doi.org/10.24963/ijcai.2024/803) | IJCAI 2024 | Raw, periodic $t$ | Local neighbors | Gradient + graph | Coordinate | Gradient field | Inf | AQ |
| [CausalHMoE-STFNN](https://doi.org/10.1016/j.envsoft.2026.107090) | EMS 2026 | Raw, periodic $t$ | Local neighbors | Gradient + graph | Coordinate, history | Causal weights | Inf | AQ |
| [T\_INRI](https://doi.org/10.3390/rs15245646) | Remote Sensing 2023 | Offset, month | CNN grid | Local MLP | Static | -- | DS, Imp | Ocean |
| KANI | IEEE TGRS 2025 | Learned | Hypernetwork | KAN | Static | Topography | DS | Weather |
| [HyperDS](https://doi.org/10.1109/TGRS.2024.3447073) | IEEE TGRS 2024 | Raw | Hypernetwork | Generated MLP | Static | -- | DS | Weather |
| [SpLIIF](https://arxiv.org/abs/2510.20228) | arXiv 2025 | -- | IDW, CNN grid | Local MLP | Static | Topography | Ext, DS | Weather |
| CTENet | NeurIPS 2025 | -- | RBF interp. | Grid interp. | Grid step | ADR layer | Fc | AQ |

### Implicit Neural Field Methods

| Method | Venue | Encoding $\gamma$ | Conditioning $E_\phi$ | Decoder $D_\theta$ | Dynamics | Prior | Tasks | Domain |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [ST-INR](https://doi.org/10.1016/j.trc.2024.104890) | Transp. Res. C 2024 | Multiscale RFF | Per-instance | Global MLP | Coordinate | Low rank | Inf, Imp | Traffic |
| [GINR](https://arxiv.org/abs/2406.08743) | arXiv 2024 | Multiscale RFF | Meta-learning | Global MLP | Coordinate | Low rank | Imp | Traffic |
| [MMGN](https://openreview.net/forum?id=kuTZMZdCPZ) | ICLR 2024 | Gabor ($\mathbf{s}$ only) | Auto-decoding | Modulated MLP | Code interp. | -- | Inf | Weather, Ocean |
| SINR | ICML 2023 | Sinusoidal | Per-instance | Global MLP | Static | -- | Inf | Ecology |
| [Senseiver](https://doi.org/10.1038/s42256-023-00746-x) | Nat. Mach. Intell. 2023 | Fourier | Set attention | Cross-attn. | Static | -- | Inf | Ocean, PDE |
| SCENT | ICML 2025 | Fourier | Set attention | Cross-attn. | Latent $\Delta t$ step | -- | Inf, Fc | PDE, AQ |
| [OmniField](https://openreview.net/forum?id=VpWDZ3yTBn) | ICLR 2026 | Fourier | Set attention | Cross-attn. | Coordinate | -- | Fc | Weather, AQ |
| [DINo](https://openreview.net/forum?id=B73niNjbPs) | ICLR 2023 | Gabor | Auto-decoding | Modulated MLP | Latent ODE | -- | Fc | PDE |
| [CORAL](https://doi.org/10.52202/075280-3093) | NeurIPS 2023 | Sine | Meta-learning | Modulated MLP | Latent ODE | -- | Fc | PDE |
| [AROMA](https://doi.org/10.52202/079017-0431) | NeurIPS 2024 | Fourier | Set attention | Cross-attn. | Latent step | -- | Fc | PDE |
| [STRIDE](https://arxiv.org/abs/2602.04201) | arXiv 2026 | Fourier | Recurrent encoder | Modulated MLP | Recurrent | -- | Inf, Fc | PDE |

---

## Papers by Application Domain

### Air Quality & Environment

- **STFNN** — *Spatio-Temporal Field Neural Networks for Air Quality Inference*, IJCAI 2024. [[Paper]](https://doi.org/10.24963/ijcai.2024/803)
  Learns field gradients integrated along paths from neighboring stations and combines them with a local graph for nationwide PM2.5 inference.
- **CausalHMoE-STFNN** — *CausalHMoE-STFNN: A Two-Stage Causal-Inspired Spatio-Temporal Model for Multi-Pollutant Air Quality Inference*, Environ. Model. Softw. 2026. [[Paper]](https://doi.org/10.1016/j.envsoft.2026.107090)
  Pairs a causal mixture of experts with a short-term STFNN stage to infer multiple air pollutants simultaneously.
- **CTENet** — *Eulerian Neural Network Informed by Chemical Transport for Air Quality Forecasting*, NeurIPS 2025.
  Interpolates irregular stations onto an Eulerian grid via RBFs and evolves pollutant fields with a finite-difference advection-diffusion-reaction module.
- **SCENT** — *SCENT: Robust Spatiotemporal Learning for Continuous Scientific Data via Scalable Conditioned Neural Fields*, ICML 2025.
  Uses set-conditioned cross-attention and latent temporal stepping for continuous reconstruction and forecasting, including bus-mounted PM2.5 sensors in Delhi.
- **OmniField** — *OmniField: Conditioned Neural Fields for Robust Multimodal Spatiotemporal Learning*, ICLR 2026. [[Paper]](https://openreview.net/forum?id=VpWDZ3yTBn)
  Fuses heterogeneous and partially observed modalities without regridding via modality-specific attention encoders and iterative global summaries.

### Weather & Climate

- **HyperDS** — *Deriving Accurate Surface Meteorological States at Arbitrary Locations via Observation-Guided Continuous Neural Field Modeling*, IEEE TGRS 2024. [[Paper]](https://doi.org/10.1109/TGRS.2024.3447073)
  Downscales ERA5 reanalysis to unseen meteorological stations using satellite imagery and hypernetwork-generated decoders.
- **KANI** — *Topographic Informed Kolmogorov-Arnold Neural Interpolator for Downscaling and Correcting Meteorological Fields from In Situ Observations*, IEEE TGRS 2025.
  Combines elevation covariates and convolutional hypernetworks with KAN layers for meteorological downscaling.
- **SpLIIF** — *Sparse Local Implicit Image Function for Sub-km Weather Downscaling*, arXiv 2025. [[Paper]](https://arxiv.org/abs/2510.20228)
  Projects sparse stations onto a topography-refined latent grid via learnable inverse distance weighting for sub-kilometer downscaling and cross-region extrapolation.

### Ocean & Earth Observation

- **T\_INRI** — *Reconstruction of Continuous High-Resolution Sea Surface Temperature Data Using Time-Aware Implicit Neural Representation*, Remote Sensing 2023. [[Paper]](https://doi.org/10.3390/rs15245646)
  Applies a local implicit CNN feature grid conditioned on calendar month to super-resolve and impute sea surface temperature.
- **MMGN** — *Continuous Field Reconstruction from Sparse Observations with Implicit Neural Networks*, ICLR 2024. [[Paper]](https://openreview.net/forum?id=kuTZMZdCPZ)
  Uses Gabor-encoded auto-decoding networks with temporal code interpolation to reconstruct satellite sea surface temperature from under 1% of grid points.
- **Senseiver** — *Development of the Senseiver for Efficient Field Reconstruction from Sparse Observations*, Nature Machine Intelligence 2023. [[Paper]](https://doi.org/10.1038/s42256-023-00746-x)
  Reconstructs global sea temperature and fluid fields from sparse point sensors using Perceiver-style cross-attention over coordinate-value pairs.

### Ecology & Species Distribution

- **SINR** — *Spatial Implicit Neural Representations for Global-Scale Species Mapping*, ICML 2023.
  Fits sinusoidal coordinate networks with environmental covariates to crowdsourced presence-only records across 47,375 species.

### Traffic & Mobility

- **ST-INR** — *Spatiotemporal Implicit Neural Representation as a Generalized Traffic Data Learner*, Transp. Res. Part C 2024. [[Paper]](https://doi.org/10.1016/j.trc.2024.104890)
  Factorizes spatial and temporal coordinate networks with multiscale random Fourier features and graph Laplacian eigenvectors for trajectories, grids, and road sensors.
- **GINR** — *Generalizable Implicit Neural Representation as a Universal Spatiotemporal Traffic Data Learner*, arXiv 2024. [[Paper]](https://arxiv.org/abs/2406.08743)
  Extends ST-INR with meta-learning to adapt quickly across new traffic instances and imputation patterns.

### Scientific Systems & PDE Dynamics

- **DINo** — *Continuous PDE Dynamics Forecasting with Implicit Neural Representations*, ICLR 2023. [[Paper]](https://openreview.net/forum?id=B73niNjbPs)
  Separates space and time by evolving auto-decoded modulation codes through a learned latent neural ODE.
- **CORAL** — *Operator Learning with Neural Fields: Tackling PDEs on General Geometries*, NeurIPS 2023. [[Paper]](https://doi.org/10.52202/075280-3093)
  Meta-learns coordinate-based neural fields with latent ODE dynamics to act as resolution- and geometry-independent neural operators.
- **AROMA** — *AROMA: Preserving Spatial Structure for Latent PDE Modeling with Local Neural Fields*, NeurIPS 2024. [[Paper]](https://doi.org/10.52202/079017-0431)
  Encodes irregular geometries into structured latent tokens decoded via query cross-attention and advanced in time with a conditional diffusion transformer.
- **STRIDE** — *From Sparse Sensors to Continuous Fields: STRIDE for Spatiotemporal Reconstruction*, arXiv 2026. [[Paper]](https://arxiv.org/abs/2602.04201)
  Replaces test-time auto-decoding with a recurrent encoder that infers and rolls forward modulation codes from fixed sparse sensors.

---

## Coordinate & Location Encoding (GeoAI)

- **Space2Vec** — *Multi-Scale Representation Learning for Spatial Feature Distributions using Grid Cells*, ICLR 2020. [[Paper]](https://openreview.net/forum?id=rJljdh4KDH)
- **Sphere2Vec** — *Sphere2Vec: A General-Purpose Location Representation Learning over a Spherical Surface for Large-Scale Geospatial Predictions*, ISPRS J. Photogramm. Remote Sens. 2023. [[Paper]](https://doi.org/10.1016/j.isprsjprs.2023.06.016)
- **GeoCLIP** — *GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective Worldwide Geo-localization*, NeurIPS 2023.
- **SH-SIREN** — *Geographic Location Encoding with Spherical Harmonics and Sinusoidal Representation Networks*, ICLR 2024. [[Paper]](https://openreview.net/forum?id=PudduufFLa)
- **TorchSpatial** — *TorchSpatial: A Location Encoding Framework and Benchmark for Spatial Representation Learning*, NeurIPS 2024. [[Paper]](https://doi.org/10.52202/079017-2588)
- **SatCLIP** — *SatCLIP: Global, General-Purpose Location Embeddings with Satellite Imagery*, AAAI 2025. [[Paper]](https://doi.org/10.1609/aaai.v39i4.32457)

---

## Adjacent Directions & Baselines

### Continuous Time-Series & Residual Fields

- **DeepTime** — *Learning Deep Time-index Models for Time Series Forecasting*, ICML 2023.
- **TimeFlow** — *Time Series Continuous Modeling for Imputation and Forecasting with Implicit Neural Representations*, arXiv 2023. [[Paper]](https://arxiv.org/abs/2306.05880)
- **ResFields** — *ResFields: Residual Neural Fields for Spatiotemporal Signals*, ICLR 2024.

### Generative Fields, Neural Processes & Synthetic Pretraining

- **CNP** — *Conditional Neural Processes*, ICML 2018. [[Paper]](https://proceedings.mlr.press/v80/garnelo18a.html)
- **GraphNP** — *Graph Neural Processes for Spatio-Temporal Extrapolation*, KDD 2023. [[Paper]](https://doi.org/10.1145/3580305.3599372)
- **CoNFiLD** — *Conditional Neural Field Latent Diffusion Model for Generating Spatiotemporal Turbulence*, Nature Communications 2024. [[Paper]](https://doi.org/10.1038/s41467-024-54712-1)
- **NeoST** — *Learning Spatio-Temporal Foundation Models from Pure Synthetic Data*, arXiv 2026. [[Paper]](https://arxiv.org/abs/2607.16251)

### Graph Kriging & Physics-Guided Baselines

- **IGNNK** — *Inductive Graph Neural Networks for Spatiotemporal Kriging*, AAAI 2021. [[Paper]](https://doi.org/10.1609/aaai.v35i5.16575)
- **AirFormer** — *AirFormer: Predicting Nationwide Air Quality in China with Transformers*, AAAI 2023. [[Paper]](https://doi.org/10.1609/aaai.v37i12.26676)
- **AirPhyNet** — *AirPhyNet: Harnessing Physics-Guided Neural Networks for Air Quality Prediction*, ICLR 2024. [[Paper]](https://openreview.net/forum?id=JW3jTjaaAB)
- **KITS** — *KITS: Inductive Spatio-Temporal Kriging with Increment Training Strategy*, AAAI 2025. [[Paper]](https://doi.org/10.1609/aaai.v39i12.33412)
- **Air-DualODE** — *Air Quality Prediction with Physics-Guided Dual Neural ODEs in Open Systems*, ICLR 2025. [[Paper]](https://openreview.net/forum?id=kOJf7Dklyv)
- **FlowNet** — *FlowNet: Modeling Dynamic Spatio-Temporal Systems via Flow Propagation*, NeurIPS 2025. [[Paper]](https://doi.org/10.52202/085713-4589)
- **AnchorGK** — *AnchorGK: Anchor-based Incremental and Stratified Graph Learning Framework for Inductive Spatio-Temporal Kriging*, KDD 2026. [[Paper]](https://doi.org/10.1145/3770854.3780189)
- **Kriformer** — *Kriformer: A Novel Spatiotemporal Kriging Approach Based on Graph Transformers*, Transportmetrica A 2026.

### Foundations & Related Surveys

- **PINN** — *Physics-Informed Neural Networks: A Deep Learning Framework for Solving Forward and Inverse Problems Involving Nonlinear Partial Differential Equations*, J. Comput. Phys. 2019. [[Paper]](https://doi.org/10.1016/j.jcp.2018.10.045)
- **SIREN** — *Implicit Neural Representations with Periodic Activation Functions*, NeurIPS 2020.
- **Fourier Features** — *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*, NeurIPS 2020.
- **FNO** — *Fourier Neural Operator for Parametric Partial Differential Equations*, ICLR 2021. [[Paper]](https://openreview.net/forum?id=c8P9NQVtmnO)
- **LIIF** — *Learning Continuous Image Representation with Local Implicit Image Function*, CVPR 2021. [[Paper]](https://doi.org/10.1109/CVPR46437.2021.00852)
- **Functa** — *From Data to Functa: Your Data Point Is a Function and You Can Treat It Like One*, ICML 2022. [[Paper]](https://proceedings.mlr.press/v162/dupont22a.html)
- **Neural Fields in Visual Computing and Beyond**, Comput. Graph. Forum 2022. [[Paper]](https://doi.org/10.1111/cgf.14505)
- **Deep Learning for Spatio-Temporal Data Mining: A Survey**, IEEE TKDE 2022. [[Paper]](https://doi.org/10.1109/TKDE.2020.3025580)
- **Spatio-Temporal Graph Neural Networks for Predictive Learning in Urban Computing: A Survey**, IEEE TKDE 2024. [[Paper]](https://doi.org/10.1109/TKDE.2023.3333824)
- **Foundation Models for Spatio-Temporal Data Science: A Tutorial and Survey**, KDD 2025. [[Paper]](https://doi.org/10.1145/3711896.3736552)
- **Neural Fields and 3D Gaussian Splatting in Robotics: A Survey**, IEEE Trans. Robot. 2026.

---

## Open Problems

1. **Foundation models for continuous fields:** Pretraining unified conditioned fields across planar, spherical, and network domains—potentially leveraging synthetic dynamics to offset scarce real sensor records.
2. **Uncertainty quantification:** Moving beyond point estimates toward calibrated predictive intervals that reflect growing uncertainty away from sparse sensors and over longer horizons.
3. **Multimodal and multi-source fusion:** Aligning point observations, area-averaged satellite pixels, and coarse reanalysis products through explicit observation operators and cross-source bias modeling.
4. **Shared real-sensor benchmarks:** While simulated PDE benchmarks subsample dense ground truth for direct comparison, real-sensor field reconstruction still lacks a shared benchmark, and studies using the same data source rarely share experimental settings.

---

## Citation

If you find this repository or our survey helpful in your research, please consider citing:

```bibtex
@misc{2612.neural-fields-spatiotemporal-data-survey,
      title={Neural Fields for Learning Spatio-Temporal Data: A Survey},
      author={Yutong Feng and Weiming Huang and Yutong Xia and Yuankai Wu and Yuxuan Liang and See-Kiong Ng},
      year={2026},
      publisher={alphaXiv},
      doi={10.83249/91c6-w905},
      url={https://www.alphaxiv.org/abs/2612.neural-fields-spatiotemporal-data-survey},
}
```

---

## Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request to:
- Add newly published papers on spatio-temporal neural fields, coordinate encodings, or benchmarks.
- Link official code repositories or datasets for listed methods.
- Report broken links or missing entries.
