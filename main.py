import warnings
import torch
import pandas as pd
from model import MGSAH
from utils import load_data_from_csv
from train import train_model
warnings.filterwarnings('ignore')

if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    csv_file = "CENAtrain.csv"

    hg_list, num_nodes, node_mapping, reverse_mapping, train_edge_indices, train_edge_labels, val_edge_indices, val_edge_labels, x = load_data_from_csv(
        csv_file, hops=(1, 2, 3)
    )

    in_channels = 64
    hidden_channels = 128
    out_channels = 2

    model = MGSAH(in_channels, hidden_channels, out_channels, num_nodes, num_hops=len(hg_list))
    node_features = train_model(
        model, x, hg_list,
        train_edge_indices, train_edge_labels,
        val_edge_indices, val_edge_labels,
        epochs=500, lr=0.01, patience=20
    )

    feature_data = []
    for i in range(num_nodes):
        original_id = reverse_mapping[i]
        features = node_features[i].detach().cpu().numpy().tolist()
        feature_data.append([original_id] + features)

    df = pd.DataFrame(feature_data)
    df.to_csv("node_features_train.csv", index=False, header=False)
    print("[Save] node_features_mixup.csv saved successfully")













