# Leakage-Free NR-V2X Performance Prediction Across Vehicle Densities

This repository contains the source code, simulation configuration, and results for the study:

**"When ML Predictors Meet Unseen Traffic: Extrapolation Failure and Data-Efficient Transfer in NR-V2X Performance Prediction"**
by Rasha M. Hammad and Ahmed S. Ashur, Department of Electrical and Electronic Engineering, University of Tripoli.

## Overview

This work investigates whether machine-learning models that predict 5G NR sidelink V2X performance remain reliable when traffic becomes denser than the conditions they were trained on. Using a per-vehicle dataset generated with OMNeT++ and Simu5G on a highway scenario across nine vehicle densities (50–975 vehicles/km²), it shows that:

1. Under conventional random-split evaluation, models appear strong (Gradient Boosting reaches R² = 0.97 for throughput, 0.86 for PDR).
2. Under a density-extrapolation protocol, accuracy collapses (throughput falls to ~0.07–0.15; PDR to 0.17 or below).
3. Adding only a small fraction of high-density data recovers most of the lost accuracy.
4. A density-only analytical baseline explains almost none of the variation, confirming that the engineered features add real value.
5. Two proxy features inflate the random-split scores without improving extrapolation at all.

The contribution is methodological (a diagnosis and an honest evaluation protocol), not a new algorithm.

## Repository Structure

```
.
├── code/
│   ├── ml_leakfree.py                    # Main pipeline: features, leakage control,
│   │                                     # 4 models, 3 strategies, all metrics
│   └── analytical_baseline_standalone.py # Density-only analytical baseline
├── simulation/
│   ├── omnetpp.ini                       # Simu5G NR cars (highway) configuration
│   └── Highway.ned                       # Highway network definition
├── results/
│   ├── tables/                           # All result CSVs (k-fold, strategies,
│   │                                     # learning curves, ablation, etc.)
│   └── figures/                          # Key result figures
├── requirements.txt
├── LICENSE
└── README.md
```

## How to Reproduce

### 1. Generate the raw data (simulation)
The radio data is generated in OMNeT++ with the Simu5G library using the configuration in `simulation/`. The scenario is the Simu5G NR vehicular (cars) **highway** scenario with its validated default radio parameters; only two aspects were modified:
- the **number of vehicles** (to produce the nine density levels), and
- the **number of repetitions** (5 independent seeds per density).

Vehicle counts used: **8, 16, 32, 52, 64, 72, 82, 115, 156** in a 400 m × 400 m service area (0.16 km²). The simulation exports per-vehicle output vectors as `density_<N>_raw.csv` files.

### 2. Run the machine-learning pipeline
```bash
pip install -r requirements.txt
cd code
python ml_leakfree.py
```
This reads the `density_*_raw.csv` files, builds the 89 leakage-free features over 530 samples, trains the four models (Random Forest, Gradient Boosting, Ridge, Elastic Net) under the three evaluation strategies, and writes all metrics, learning curves, feature importances, and figures.

### 3. Run the analytical baseline (optional)
```bash
python analytical_baseline_standalone.py
```

## Key Configuration Notes

- **Service area:** the `playgroundSize` was set to 400 m × 400 m in `omnetpp.ini` so that the chosen vehicle counts produce a realistic density range (50–975 vehicles/km²). The default Simu5G highway playground spans several kilometres, which would yield densities below 1 vehicle/km² and no congestion.
- **Density sweep:** to reproduce all nine densities, change the vehicle count in `omnetpp.ini` to each of `8, 16, 32, 52, 64, 72, 82, 115, 156` and run with 5 repetitions (seeds) each. See `simulation/omnetpp.ini` for the exact parameter (and the comment listing all nine values).

## Software Versions

- OMNeT++ with the Simu5G library (NR sidelink)
- Python 3.x with scikit-learn, pandas, numpy, matplotlib (see `requirements.txt`)

## Citation

If you use this code or data, please cite the paper:

```
R. M. Hammad and A. S. Ashur, "When ML Predictors Meet Unseen Traffic:
Extrapolation Failure and Data-Efficient Transfer in NR-V2X Performance
Prediction," [Conference], [Year].
```

## License

This project is released under the MIT License. See `LICENSE`.
