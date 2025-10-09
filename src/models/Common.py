import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EarlyStopping:
    def __init__(self, patience=10, delta=0.0):
        # Early stopping criterion for evaluation stability
        self.patience = patience
        self.delta = delta
        self.best_recall = -np.inf
        self.counter = 0
        self.stopped_epoch = 0

    def __call__(self, recall):
        if recall - self.best_recall > self.delta:
            self.best_recall = recall
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.stopped_epoch = self.counter
            return True
        return False


def contrastive_loss(logits, ignore_idx: int = -100) -> torch.Tensor:
    # Compute contrastive loss between item and image representations
    labels = torch.arange(logits.shape[0]).to(logits.device)
    labels[torch.sum(logits, dim=0) == 0] = -100
    labels = labels.type(torch.long)
    logits[logits.isnan()] = 0

    # Following CLIP loss implementation (Radford et al., 2021)
    return nn.functional.cross_entropy(logits, labels, ignore_index=ignore_idx)


def clip_loss(item_embs, img_embs, logit_scale, epsilon: float = 1e-8) -> torch.Tensor:
    # CLIP-style symmetric contrastive loss (Radford et al., 2021)
    img_embs = img_embs / (img_embs.norm(p=2, dim=-1, keepdim=True) + epsilon)
    item_embs = item_embs / (item_embs.norm(p=2, dim=-1, keepdim=True) + epsilon)
    logit_scale = logit_scale.exp()
    total_loss = []

    if len(img_embs.shape) < 3:
        img_embs = img_embs.unsqueeze(1)  # Ensure [B, T, D] shape

    seq_len = img_embs.shape[1]

    for i in range(seq_len):
        item_emb = item_embs[:, i, :]
        img_emb = img_embs[:, i, :]
        logits_per_item = torch.matmul(item_emb, img_emb.t()) * logit_scale

        item_loss = contrastive_loss(logits_per_item)
        image_loss = contrastive_loss(logits_per_item.t())

        if (not torch.isnan(item_loss)) and (not torch.isnan(image_loss)):
            total_loss.append((item_loss + image_loss) / 2.0)

    return (
        (sum(total_loss) / len(total_loss))
        if len(total_loss) > 0
        else torch.tensor([0.0]).to(item_embs.device)
    )


class PositionwiseFeedForward(nn.Module):
    def __init__(self, hidden_size, dropout_prob):
        super(PositionwiseFeedForward, self).__init__()
        # Transformer FFN layer (Vaswani et al., 2017)
        # First projection: d -> 4d
        self.W_1 = nn.Linear(hidden_size, 4 * hidden_size)
        # Activation: GELU (Hendrycks & Gimpel, 2016), smoother than ReLU
        self.activate = nn.GELU()
        # Second projection: 4d -> d
        self.W_2 = nn.Linear(4 * hidden_size, hidden_size)
        # Dropout as regularization
        self.dropout = nn.Dropout(dropout_prob)
        # Layer normalization (Ba et al., 2016)
        self.layerNorm = nn.LayerNorm(hidden_size, eps=1e-6)

    def forward(self, x):
        residual = x
        output = self.W_2(self.dropout(self.activate(self.W_1(x))))
        # Add & Norm: residual connection + dropout + LayerNorm
        output = self.layerNorm(self.dropout(output) + residual)
        return output


class SelfAttention(nn.Module):
    def __init__(
        self,
        num_attention_heads,
        hidden_size,
        hidden_dropout_prob,
        attn_dropout_prob,
    ):
        super().__init__()
        # Multihead Self-Attention (Vaswani et al., 2017)
        self.MHA = torch.nn.MultiheadAttention(
            hidden_size, num_attention_heads, attn_dropout_prob, batch_first=True
        )
        # Position-wise Feed Forward layer (Vaswani et al., 2017)
        self.pointwise_FFN = PositionwiseFeedForward(hidden_size, hidden_dropout_prob)
        # Pre-LN Transformer (Xiong et al., 2020): LN before MHA
        self.LN = nn.LayerNorm(hidden_size, eps=1e-6)

    def forward(self, x, attn_mask):
        x = self.LN(x)  # Pre-LN
        attn_out, _ = self.MHA(x, x, x, attn_mask=attn_mask)
        attn_out += x  # Residual connection
        block_out = self.pointwise_FFN(self.LN(attn_out))  # FFN with LN and residual

        return block_out


class Router(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_experts: int,
        capacity_factor: float = 1.0,
        epsilon: float = 1e-6,
    ):
        super().__init__()
        # Top-1 Gating as in GShard (Lepikhin et al., 2020)
        self.hidden_size = hidden_size
        self.num_expaerts = num_experts  # typo preserved if intentional
        self.capacity_factor = capacity_factor
        self.epsilon = epsilon
        self.w = nn.Linear(self.hidden_size, self.num_expaerts)

    def forward(self, x):
        gate_scores = F.softmax(self.w(x), dim=-1)  # routing weights
        _, top_k_idx = gate_scores.topk(1, dim=-1)  # top-1 routing
        return gate_scores, top_k_idx


class MoEAttenBlock(nn.Module):
    def __init__(
        self,
        num_attention_heads,
        hidden_size,
        hidden_dropout_prob,
        attn_dropout_prob,
        num_experts,
    ):
        super().__init__()
        # Cross Attention Layer (e.g., encoder-decoder attention)
        self.CA = torch.nn.MultiheadAttention(
            hidden_size, num_attention_heads, attn_dropout_prob, batch_first=True
        )
        # Mixture of Experts: Each expert is a Position-wise FFN
        # GShard / Switch Transformer style MoE (Lepikhin et al., 2020; Fedus et al., 2021)
        self.experts = nn.ModuleList(
            [
                PositionwiseFeedForward(hidden_size, hidden_dropout_prob)
                for _ in range(num_experts)
            ]
        )
        # Routing network (Top-1 Gating)
        self.gate = Router(hidden_size, num_experts)
        # LayerNorm for stability
        self.layerNorm = nn.LayerNorm(hidden_size, eps=1e-6)

    def forward(self, kv, q, mask):
        # Pre-LN normalization
        kv, q = (
            self.layerNorm(kv),
            self.layerNorm(q),
        )

        # Cross-attention block
        ca_out, _ = self.CA(q, kv, kv, attn_mask=mask)
        ca_out += q  # Residual connection
        ln_ca_out = self.layerNorm(ca_out)  # Pre-normalization before MoE

        # Top-1 expert selection for each token
        _, top_k_idx = self.gate(ca_out)

        # [B, T, E, D] = stack expert outputs (E = # experts)
        selected_expert_outputs = torch.stack(
            [expert(ln_ca_out) for expert in self.experts],
            dim=-2,
        )

        # Gather top-1 expert output per token
        selected_expert_outputs = torch.gather(
            selected_expert_outputs,
            dim=-2,
            index=top_k_idx.unsqueeze(-1).expand(
                -1, -1, -1, selected_expert_outputs.size(-1)
            ),
        ).squeeze(-2)

        # Residual connection with input
        moe_output = selected_expert_outputs + ln_ca_out
        return moe_output
