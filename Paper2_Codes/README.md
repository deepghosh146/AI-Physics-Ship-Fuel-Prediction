# Paper 2 Codes Organization

This directory contains the code, data, and model weights developed for Paper 2 (Hybrid Physics-AI Design for Real-Time Ship Fuel Prediction). It is structured to separate the final Bayesian Physics Ensemble (BPE) codes from baseline model trials.

## Directory Structure

* **`01_Baseline_and_Trial_Models/`**: Contains the classic machine learning models used for comparison and feature importance sweeps:
  * Baseline regressions: XGBoost, Random Forest, MLP (ANN), Stacking Ensemble, and LightGBM (`Paper2_Model.ipynb`).
  * Feature importance exports (`xgb_top25_importance.csv`).
* **`02_Bayesian_Physics_Ensemble_BPE/`**: Contains the main Paper 2 codes:
  * Main notebook (`Models.ipynb`) containing the **Bayesian Physics Ensemble (BPE)** implementation in Section 6, alongside PEGNN and CFPML models.
  * Dataset preparation and cleaning (`Preprocessing.ipynb`).
  * Final dataset (`fleet_dataset_paper2_physics_final.csv`).
  * Trained PyTorch weights (`best_sample_mlp.pt`, `peg_nn_samplemlp.pt`, `peg_nn_shipgnn.pt`).
  * Model results and logs (`pgrl_hybrid_results.csv`).
