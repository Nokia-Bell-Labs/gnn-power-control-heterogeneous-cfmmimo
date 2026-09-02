# GNN-Aided Power Control for CF-mMIMO Coexistence

This repository contains the Graph Neural Network (GNN) implementation accompanying our paper **"Optimization of CF-mMIMO Systems for the Coexistence between eMBB+ and mMTC+: From Analytical to GNN-Aided Designs"** by **Sergi Liesegang, Lou Salaün, Chung Shue Chen, and Stefano Buzzi**, submitted to the IEEE for possible publication. The preprint is available at: https://arxiv.org/abs/2605.27930.

This repository contains the GNN-aided design used in the paper. The analytical dataset generation is **not** included. Accordingly, the datasets required for training, validation, testing, and reproducing the reported numerical results for the GNN implementation are publicly available at https://doi.org/10.6084/m9.figshare.32849852.

© 2026 Nokia\
Licensed under the BSD 3-Clause License\
SPDX-License-Identifier: BSD-3-Clause

## Dependencies

This program is implemented in **Python 3.12** with **PyTorch 2.8**, **PyTorch Geometric 2.7.0**, and **PyTorch Lightning 2.6**. The complete list of required packages is provided in `requirements.txt`.

Install all dependencies with:

```bash
pip install -r requirements.txt
```

## Quickstart

The following steps reproduce the GNN results reported in the paper.

1. Download the datasets from https://doi.org/10.6084/m9.figshare.32849852. Put them in a folder named `datasets_folder` for example.

2. Preprocess the raw datasets:

```bash
python data_preprocessing.py <datasets_folder>
```

This generates the preprocessed graph dataset `dataset_train.pt`, containing the training, validation, and test splits.

3. Train the GNN and evaluate it on the test set:

```bash
python gnn_train_end2end.py
```

The GNN's hyperparameters and training settings are hardcoded in `gnn_train_end2end.py`.
The testing stage automatically saves the predicted and reference power coefficients, energy efficiencies, SINRs, and achievable rates as MATLAB `.mat` files.

4. Create a folder named `results`, copy all generated `.mat` files into this folder, and run

```matlab
generate_figures
```

to reproduce the figures reported in the paper.

## Repository Overview

### Data Preprocessing

`data_preprocessing.py` converts the raw optimization datasets into heterogeneous PyTorch Geometric graphs, computes the normalization statistics, and stores the preprocessed dataset in `dataset_train.pt`.

### Graph Neural Network

- `gnn.py` implements the heterogeneous Graph Neural Network architecture, the PyTorch Lightning data module, and the complete training, validation, and testing pipeline.
- `utils.py` contains the utility functions used to compute the achievable data rates, energy efficiencies, and SINRs during training and evaluation.
- `gnn_train_end2end.py` is the main script used for training and testing the proposed GNN.

### MATLAB Post-processing

`generate_figures.m` loads all MATLAB result files stored in the `results` folder and generates the CDF figures reported in the paper.

### Training Loss Configuration
The training loss is controlled by two parameters, $\alpha$ and $\beta$. The parameter $\alpha$ determines the relative contribution of the power-coefficient loss and the energy-efficiency (EE) loss, whereas $\beta$ controls the contribution of the Lagrangian term used to enforce the eMBB+ rate constraint.

By default, the code uses $\alpha=0$ and $\beta=1$. Therefore, only the EE loss is considered in the training objective (i.e., the power-coefficient loss is omitted), while the Lagrangian term is active. For comparison, training logs for the remaining combinations of $\alpha \in \{0,1\}$ and $\beta \in \{0,1\}$ are also available at https://doi.org/10.6084/m9.figshare.32849852.

### Training Logs and Model Checkpoints

The training logs and model checkpoints can be found in https://doi.org/10.6084/m9.figshare.32849852. Each item in `training_logs` corresponds to a model trained with a specific combination of $\alpha$ and $\beta$. Each folder contains:
- Lightning checkpoint of the model's weights
- Hyperparameter file `hparams.yaml`
- Log file `metrics.csv` 

## Citation

If you use this code in your research, please cite:

```bibtex
@article{liesegang2026gnn,
  title={Optimization of CF-mMIMO Systems for the Coexistence between eMBB+ and mMTC+: From Analytical to GNN-Aided Designs},
  author={Liesegang, Sergi and Salaün, Lou and Chen, Chung Shue and Buzzi, Stefano},
  journal={Submitted to IEEE},
  year={2026},
  note={Preprint available at https://arxiv.org/abs/2605.27930}
}
```
