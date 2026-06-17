import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear
from dhg.nn import HGNNConv


class ScaleAwareDynamicCTSSMBlock(nn.Module):

    def __init__(self, d_model: int, max_hops: int = 8):
        super().__init__()
        self.d_model = d_model
        self.max_hops = max_hops
        self.hop_emb = nn.Parameter(torch.randn(max_hops, d_model) * 0.02)
        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.A_log_proj = nn.Linear(d_model, d_model)
        self.B_proj = nn.Linear(d_model, d_model)
        self.C = nn.Parameter(torch.randn(d_model) * 0.02)
        self.delta_raw = nn.Parameter(torch.zeros(max_hops))
        self.scale_confidence = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Bsz, L, D = x.shape
        assert L <= self.max_hops
        x = x + self.hop_emb[:L].unsqueeze(0)
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        gate = torch.sigmoid(gate)
        delta = F.softplus(self.delta_raw[:L]).to(x.device)
        h = torch.zeros(Bsz, D, device=x.device)
        outputs = []
        for t in range(L):
            u_t = u[:, t, :]           # [B, D]
            gate_t = gate[:, t, :]    # [B, D]
            conf_t = self.scale_confidence(u_t)  # [B, 1]
            A_log_t = self.A_log_proj(u_t)
            A_t = -torch.exp(A_log_t)             # ensure stability
            B_t = self.B_proj(u_t)
            decay = torch.exp(A_t * delta[t])
            h = conf_t * (decay * h + B_t * u_t) + (1 - conf_t) * h
            y_t = gate_t * (self.C * h)
            outputs.append(y_t.unsqueeze(1))
        y = torch.cat(outputs, dim=1)
        return self.out_proj(y)


class MGSAH(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_nodes, num_hops=3):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_channels = hidden_channels
        self.num_hops = num_hops
        self.hgnn1_list = nn.ModuleList(
            [HGNNConv(in_channels, hidden_channels) for _ in range(num_hops)]
        )
        self.hgnn2_list = nn.ModuleList(
            [HGNNConv(hidden_channels, hidden_channels) for _ in range(num_hops)]
        )
        self.ssm_fusion = ScaleAwareDynamicCTSSMBlock(
            hidden_channels, max_hops=max(8, num_hops)
        )
        self.edge_classifier = Linear(hidden_channels * 2, out_channels)

    def forward(self, x, hg_list, edge_indices):
        assert len(hg_list) == self.num_hops

        hop_embs = []
        for i, hg in enumerate(hg_list):
            h = self.hgnn1_list[i](x, hg)
            h = F.relu(h)
            h = F.dropout(h, p=0.3, training=self.training)
            h = self.hgnn2_list[i](h, hg) + h
            h = F.relu(h)
            h = F.dropout(h, p=0.3, training=self.training)
            hop_embs.append(h)

        hop_seq = torch.stack(hop_embs, dim=1)
        fused_seq = self.ssm_fusion(hop_seq)
        node_emb = fused_seq[:, -1, :]
        edge_emb = torch.cat(
            [node_emb[edge_indices[0]], node_emb[edge_indices[1]]], dim=1
        )
        edge_pred = self.edge_classifier(edge_emb)

        return edge_pred, node_emb

