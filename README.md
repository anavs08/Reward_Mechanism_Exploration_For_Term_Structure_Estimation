# Reward Mechanism Exploration for Term Structure Estimation

This repository contains the implementation notebook for a reinforcement learning experiment on dynamic Nelson-Siegel yield curve modeling. The project studies whether PPO agents can improve one-step-ahead Treasury yield curve forecasts by adapting Nelson-Siegel parameters over time under different reward designs.

## Overview

The notebook estimates Nelson-Siegel latent factors from U.S. Treasury yield curve data and compares several forecasting approaches:

- No-change random walk benchmark
- Fixed-lambda Diebold-Li VAR baseline
- Global-lambda Nelson-Siegel VAR baseline
- Global-lambda diagonal VAR ablation
- PPO agents with fitting, predictive, and hybrid reward formulations

The main goal is not simply to show that reinforcement learning beats classical models, but to understand how reward design affects learned parameter dynamics, forecast accuracy, and policy stability.

## Main Findings

The no-change random walk is the strongest benchmark for one-step daily yield forecasts, reflecting the high persistence of Treasury yields. Among Nelson-Siegel model-based approaches, the calibrated global-lambda VAR performs best. Reward-scaled PPO with a predictive reward improves over naive PPO designs, but it does not consistently outperform the strongest classical baselines over the full 2016–2026 test period.

The diagnostics suggest that reward design and baseline calibration are critical when applying reinforcement learning to financial forecasting. The tuned Nelson-Siegel decay parameter also implies a curvature peak around the 3-year maturity range, rather than the standard Diebold-Li convention near 2.5 years.

## Files

- `NS_YieldCurve_RL.ipynb`: Main implementation notebook containing data preparation, Nelson-Siegel factor estimation, baseline models, PPO training, reward scaling, and diagnostic evaluation.

## Requirements

The notebook uses Python and common scientific/RL libraries, including:

- `numpy`
- `pandas`
- `matplotlib`
- `scipy`
- `scikit-learn`
- `gymnasium`
- `stable-baselines3`
- `pandas-datareader`

Install missing packages with:

```bash
pip install numpy pandas matplotlib scipy scikit-learn gymnasium stable-baselines3 pandas-datareader
