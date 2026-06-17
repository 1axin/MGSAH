# MGSAH

This repository provides the implementation of **MGSAH: Mechanism-Guided Scale-Adaptive Hypergraph Learning for ncRNA–Disease Association Prediction**.

The code is used to learn node representations from the training subgraph and generate node features for downstream ncRNA–disease association prediction.

## Files

- `main.py`: main script for training MGSAH and saving node features
- `model.py`: MGSAH model, including HGNN encoder and CT-SSM scale fusion
- `train.py`: model training with validation AUC-based early stopping
- `utils.py`: data loading, hypergraph construction, and RRW feature generation

## Requirements

```bash
pip install torch pandas numpy scikit-learn matplotlib lightgbm dhg
```

## Usage

Prepare the following files:

- `CENAtrain.csv`: edge list file without header
- `nodetype.csv`: node type range file

Then run:

```bash
python main.py
```

The generated node features will be saved as:

```text
node_features_RRW.csv
node_features_train.csv
```

## Key Parameters

### RRW Initialization

- Random walk rounds: `6`
- Walk length: `5`
- Initial feature dimension: `64`
- Dimensionality reduction: Truncated SVD

### Hypergraph Construction

- Hop scales: `{1, 2, 3}`
- Hypergraphs are constructed from the training subgraph only.

### Model Settings

- Input dimension: `64`
- Hidden dimension: `128`
- Output classes: `2`
- HGNN layers per scale: `2`
- Dropout: `0.3`
- Scale fusion: CT-SSM
- Final node embedding: last CT-SSM output

### Training Settings

- Optimizer: Adam
- Learning rate: `0.01`
- Weight decay: `5e-4`
- Maximum epochs: `500`
- Early stopping metric: validation AUC
- Patience: `20`
- Positive/negative sample ratio: `1:1`


## Environment

The experiments were implemented with PyTorch and run on a workstation with:


## License

This project is licensed under the MIT License.