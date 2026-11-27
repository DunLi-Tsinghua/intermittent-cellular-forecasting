# Forecasting Intermittently Sampled Performance Indicators from Hourly Counters in Cellular Networks

Experiment code for one-hour cellular performance forecasting when the target is read every four hours and selected additional counters are read hourly.

## Quick start

Python 3.11 or later is recommended.

~~~bash
python -m pip install -r requirements.txt
python smoke_example.py
~~~

The example generates its own data and checks the common target clock, exact four-counter budgets and finite Ridge predictions across four phases.

## Experiment setting

The paper studies 33 cells, 48 candidate counters and 103,983 cell-hour records. Throughput and downlink PRB utilization are separate tasks. Fixed acquisition reads four counters per cell-hour, including the target whenever scheduled. The target-only control reads once per four-hour cycle. Thus the main contrast compares 16 reads with one read per cell per cycle. Both issue forecasts at identical origins.

Counter ranking, scaling and feature support use the fitting period. The Ridge implementation requires at least 1% direct observation and five observed cells, clips standardized features to ±6 and uses alpha=1 for the locked final comparison. The final 631 hours were evaluated after protocol selection.

## Data requirements

Operator telemetry is private. Running the real-data experiments requires an authorized copy. Set CELLULAR_DATA_PATH to its location, or place it at 04_Data/510957.csv. Create the output directories 03_Results and 01_Manuscript/paper_figures_tables before generating results.

The loader expects a CSV sorted by time, with the same cell order at each timestamp. The first columns are Time and Cell, followed by 48 numeric counter columns. Time has format YYYYMMDDhhmmss. The two target headers are LTE_User DL Average Throughput(Mbps) and LTE_DL PRB Utilizing Rate(%). The experiment entry points retain the original panel sizes and splits.

The package contains source code and a synthetic example. Raw telemetry, derived experimental results and model weights remain private. Recreating figures 3–5 requires generating the development summaries and error arrays with an authorized dataset.

## Main entry points

Run commands from the repository root.

~~~bash
python 02_Code/run_acquisition_robust_ridge.py
python 02_Code/run_acquisition_robust_ridge.py --later-validation
python 02_Code/run_acquisition_robust_ridge.py --target "LTE_DL PRB Utilizing Rate(%)"
python 02_Code/run_acquisition_robust_ridge.py --later-validation --target "LTE_DL PRB Utilizing Rate(%)"
~~~

run_acquisition_pilot.py, run_low_budget.py and run_acquisition_phases.py contain earlier baseline and phase experiments. run_acquisition_slot_gain.py examines target age and alternative counter selections. run_acquisition_state_budget.py compares state-dependent allocation with fixed total reads.

run_acquisition_final_holdout.py --prepare reproduces the two later-validation comparisons and records a preflight signature. --formal verifies that signature before evaluating the reserve. Both refuse to overwrite a final run. Regenerate the two later-validation summaries, run --prepare, then --formal. The historical protocol is in 06_Records/final_holdout_protocol.md. Signatures cover the code in the reproduction environment.

The development budget sweep and neural comparisons check a local final aggregate hash before and after analysis when that file exists. They can also run independently on development data without a final record.

~~~bash
python 02_Code/run_development_budget_sweep.py
python 02_Code/plot_development_budget_sweep.py --budget-only
python 02_Code/plot_development_budget_sweep.py --traces-only
~~~

Figures are written to 01_Manuscript/paper_figures_tables. plot_locked_holdout.py draws figure 3 from the development Ridge and neural records. Plotting does not rerun training.

## Neural comparators

Install requirements-neural.txt and obtain the original model repositories at the revisions listed in third_party.json:

~~~bash
git clone https://github.com/Secilia-Cxy/SOFTS.git 05_Environment/vendor/SOFTS
git -C 05_Environment/vendor/SOFTS checkout f5d35fd7c3e716b6383ce6d3cc42c131e32c3c44
git clone https://github.com/kwuking/TimeMixer.git 05_Environment/vendor/TimeMixer
git -C 05_Environment/vendor/TimeMixer checkout e24610583b36fdd8c76cc17a8df4e65759a5f460
python 02_Code/run_recent_forecasters.py --model SOFTS --policy fixed
python 02_Code/run_recent_forecasters.py --model SOFTS --policy target_only
python 02_Code/run_recent_forecasters.py --model TimeMixer --policy fixed
python 02_Code/run_recent_forecasters.py --model TimeMixer --policy target_only
python 02_Code/summarize_recent_forecasters.py
~~~

The training entry points require a CUDA GPU. The study used PyTorch 2.6.0+cu124 on an RTX 4070 Laptop GPU. Upstream requirements and licenses also apply. --smoke checks one short training run. compare_pretrained.py contains the exploratory Chronos-2 comparison with hourly target reads. Install chronos-forecasting and supply --model PATH_TO_CHRONOS2 --budget 12 or 24. Its observation schedule differs from the main intermittent-target experiment.

## License

The original code is released under the MIT License. SOFTS, TimeMixer and Chronos-2 remain subject to their respective licenses. Their implementations and weights are obtained separately.
