# AI-Physics-Ship-Fuel-Prediction

> **Carbon Footprinting with Hybrid Physics-AI Design for Real-Time Ship Fuel Prediction**
> A comprehensive research repository documenting the journey of building advanced machine learning models, physics-informed architectures, and uncertainty quantification strategies for predicting ship fuel consumption and carbon emissions.

---

## 📖 Research Overview

This repository holds the datasets, preprocessing pipelines, model checkpoints, and evaluation notebooks developed for two research papers. The work transitions from traditional dynamic fleet statistical modeling to advanced hybrid physics-AI architectures.

```mermaid
graph TD
    A[Raw Voyage & Weather Data] --> B[Preprocessing & Weather Integration]
    B --> C[Paper 1: Dynamic Fleet Model]
    B --> D[Paper 2: Hybrid Physics-AI Design]
    C --> C1[XGBoost & Feature Engineering]
    C --> C2[Data Leak Fixes & Normalization]
    D --> D1[PEGNN: Graph Neural Network]
    D --> D2[CFPML: Meta-Learning via FOMAML]
    D --> D3[BPE: Bayesian Physics Ensemble]
```

---

## 🚢 Paper 1: Advanced Dynamic Fleet Modeling

### Objective
Building a dynamic statistical framework to predict fuel consumption across a fleet of ships by integrating structural ship particulars with dynamic oceanographic and meteorological variables.

### Key Research Iterations & "Hit-and-Trial"
* **Weather Data Ingestion**: Iterative development of API downloaders for Copernicus Marine Service (**CMEMS**) and Climate Data Store (**CDS**) to fetch ocean current, wave, and wind parameters.
* **Feature Engineering**: Creating normalization protocols for voyages (`Voyage_Normalize.ipynb`) and feature sets to improve regression bounds.
* **Data Leak Rectification**: Identifying and fixing data leaks during temporal preprocessing splits (`Model_Preprocess_dataleak.ipynb`) to ensure generalizability.
* **Final Model**: The final robust XGBoost regressor predicting `FuelCon` and mapping feature importances, accompanied by output plots (learning curves and SHAP explanations).

---

## ⚡ Paper 2: Hybrid Physics-AI Design & Uncertainty Quantification

### Objective
Enhancing ship fuel consumption predictions by embedding physics-based constraints into machine learning models, adapting models to unseen ships via meta-learning, and quantifying prediction uncertainty.

### Core Methodologies
1. **Bayesian Physics Ensemble (BPE)** *(Main Paper 2 Code)*:
   * Located in Section 6 of `Models.ipynb`.
   * Ensembles three champion models (XGBoost, Random Forest, and a multi-layer MLP) using a `BayesianRidge` meta-regressor.
   * **Uncertainty Quantification**: Manually extracts standard deviations from the Bayesian meta-model to construct 95% confidence intervals, achieving a highly calibrated prediction interval coverage.
2. **Physics-Embedded Graph Neural Networks (PEGNN)**:
   * Maps individual ships as nodes in a graph, utilizing fleet similarities to share environmental and structural parameters.
   * Embeds physics-based proxy constraints (e.g., power proportional to speed cubed: $P \propto v^3$) as regularizers to guide GNN predictions.
3. **Cross-Fleet Physics Meta-Learning (CFPML)**:
   * Uses first-order MAML (FOMAML) style inner-outer training loops to enable models to adapt to held-out ships with very few support points (few-shot learning).
4. **Classic ML Benchmarks**:
   * Rigorous comparisons against isolated XGBoost, Random Forest, MLP (ANN), Stacking Regressor, and LightGBM models.

---

## 📂 Repository Structure

The codes are organized chronologically, separating experimental trials from final approved pipelines:

```text
AI-Physics-Ship-Fuel-Prediction/
├── Paper1_Codes/
│   ├── 01_Hit_And_Trial_Experiments/    (CDS/CMEMS tests, data leak fixes, and feature engineering)
│   ├── 02_Final_Paper1/                 (Final modeling notebooks, datasets, and evaluation plots)
│   └── 03_Revision_Code/                (Post-completion revision scripts and datasets)
│
├── Paper2_Codes/
│   ├── 01_Baseline_and_Trial_Models/    (Traditional ML algorithms: XGB, RF, ANN, Stacking, LightGBM)
│   └── 02_Bayesian_Physics_Ensemble_BPE/ (Main Paper 2: Preprocessing, GNNs, CFPML, BPE, and weights)
│
├── LICENSE
└── README.md                            (This File)
```

*Note: For detailed sub-directory files and outputs, see the individual [Paper 1 README](file:///C:/Users/LENOVO/Deep/AI-Physics-Ship-Fuel-Prediction/Paper1_Codes/README.md) and [Paper 2 README](file:///C:/Users/LENOVO/Deep/AI-Physics-Ship-Fuel-Prediction/Paper2_Codes/README.md).*

---

## 🛠️ Requirements & Environment

To run the notebooks in this repository, you will need a standard scientific Python environment containing:
* `numpy` & `pandas` (Data handling)
* `scikit-learn` & `scipy` (Machine learning and statistical sweeps)
* `torch` (Deep learning for PEGNN & CFPML models)
* `xgboost` & `lightgbm` (Gradient boosting frameworks)
* `tabulate` (Formatting metric tables)
* `matplotlib` & `seaborn` (Plotting evaluation curves)
