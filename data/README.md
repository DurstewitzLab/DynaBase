# Data

The real-world series are preprocessed excerpts of public datasets:

- `etth1.npy`: [ETDataset](https://github.com/zhouhaoyi/ETDataset)
- `traffic.npy`: [Traffic Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset)
- `cloud.npy`: [Huawei Cloud traces](https://github.com/sir-lab/data-release)
- `weather_temp.npy`, `weather_press.npy`: [Deutscher Wetterdienst](https://www.dwd.de/EN/ourservices/cdc/cdc_ueberblick-klimadaten_en.html)
- `fmri.npy`: [fMRI data](https://github.com/DurstewitzLab/mmPLRNN)
- `eeg.npy`: [EEG Motor Movement/Imagery Dataset](https://doi.org/10.13026/C28G6P)
- `electricity_price.npy`: [Electricity benchmark](https://github.com/amazon-science/chronos-forecasting)
- `mocap_forced.npy`, `mocap_activities.npy`: [Motion Capture Data](https://github.com/fchavelli/tsseg-eval/)

All other series are simulated, partly with [dysts](https://github.com/williamgilpin/dysts) (Gilpin, 2021). [`_generate_chaotic_DS_benchmark.ipynb`](_generate_chaotic_DS_benchmark.ipynb) generates the chaotic benchmark.
