import numpy as np
import torch
import torch.nn as nn

from .Common import MoEAttenBlock, SelfAttention


class AGMM(nn.Module):
    def __init__(
        self,
        num_item: int,
        d: int = 512,
        d_V: int = 512,
        d_T: int = 512,
        num_encoder_layers: int = 3,
        num_encoder_heads: int = 4,
        num_item_attn_layers: int = 3,
        num_item_attn_heads: int = 4,
        num_text_gen_layers: int = 2,
        num_text_gen_heads: int = 3,
        num_img_gen_layers: int = 2,
        k: int = 3,
        max_len: int = 50,
        hidden_dropout_prob: float = 0.2,  # dropout probability
        attn_dropout_prob: float = 0.2,  # dropout probability
        modal_dropout_prob: float = 0.2,  # dropout probability
        use_positional_embedding: bool = True,
        logit_scale_init_value: float = 2.6592,
        device: str = "cpu",
        initializer_range=0.02,
        temperature=2.0,
        **kwargs,
    ):
        super().__init__()
        self.num_item = num_item

        self.d = d  # item hidden dim : d
        self.d_V = d_V  # dim of visual feature
        self.d_T = d_T  # dim of textual feature
        self.temperature = temperature

        self.num_encoder_layers = num_encoder_layers  # num of prediction layer
        self.num_encoder_heads = num_encoder_heads
        self.num_item_attn_layers = num_item_attn_layers
        self.num_item_attn_heads = num_item_attn_heads
        self.num_text_gen_layers = num_text_gen_layers
        self.num_text_gen_heads = num_text_gen_heads
        self.num_img_gen_layers = num_img_gen_layers

        self.use_positional_embedding = use_positional_embedding
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attn_dropout_prob = attn_dropout_prob
        self.k = k  # MoE Attention experts num

        self.initializer_range = initializer_range  # for initialization
        self.device = device

        self.item_emb = nn.Embedding(num_item + 1, self.d, padding_idx=0)
        self.modal_layernorm = nn.LayerNorm(self.d, eps=1e-6)
        self.dropout = nn.Dropout(modal_dropout_prob)
        self.emb_layernorm = nn.LayerNorm(d, eps=1e-6)
        self.logit_scale = nn.Parameter(
            torch.tensor(logit_scale_init_value)
        )  # Trainable logit scale for contrastive loss, inspired by CLIP (Radford et al., 2021).

        if self.use_positional_embedding:
            self.positional_emb = nn.Embedding(
                max_len, d, padding_idx=0
            )  # Positional encoding following Vaswani et al. (2017), "Attention is All You Need".

        ########## Generation Module
        self.d_T_to_d = nn.Linear(self.d_T, self.d)
        self.d_to_d_T = nn.Linear(self.d, self.d_T)
        self.d_to_d_V = nn.Linear(self.d, self.d_V)

        self.text_generator = nn.ModuleList(
            [
                SelfAttention(
                    self.num_text_gen_heads,
                    self.d,
                    self.hidden_dropout_prob,
                    self.attn_dropout_prob,
                )
                for _ in range(num_text_gen_layers)
            ]
        )  # text generator with Self Attention.

        self.f = nn.ModuleList(
            [nn.Linear(self.d, self.d * 2), nn.ReLU(), nn.Linear(self.d * 2, self.d)]
        )  # Image generator with MLP.

        ########## Context Encoder
        self.item_SA = nn.ModuleList(
            [
                SelfAttention(
                    self.num_encoder_heads,
                    self.d,
                    self.hidden_dropout_prob,
                    self.attn_dropout_prob,
                )
                for _ in range(self.num_item_attn_layers)
            ]
        )

        self.encoder = nn.ModuleList(
            [
                MoEAttenBlock(
                    self.num_encoder_heads,
                    self.d,
                    self.hidden_dropout_prob,
                    self.attn_dropout_prob,
                    self.k,
                )
                for _ in range(self.num_encoder_layers)
            ]
        )  # Context Encoder with Cross Attention(MoE).

        # ########## Adaptive Gating

        self.v2d = nn.Linear(self.d_V, self.d)
        self.t2d = nn.Linear(self.d_T, self.d)

        self.adaptive_gate_KV = nn.Sequential(
            nn.Linear(self.d * 2, self.d),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(self.d, 2),
        )
        self.adaptive_gate_Q = nn.Sequential(
            nn.Linear(self.d * 2, self.d),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(self.d, 2),
        )

        ########## Parameter Init
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight.data)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, seqs, S_V, S_T):
        S_V = S_V.to(self.device)
        S_T = S_T.to(self.device)
        S_I = self.item_emb(seqs).to(self.device)

        ########## Positional Eembedding
        tl = S_I.shape[1]  # time dim len for enforce causality
        attn_mask = ~torch.tril(
            torch.ones((tl, tl), dtype=torch.bool, device=self.device)
        )

        if self.use_positional_embedding:  # add positional embedding
            positions = np.tile(np.array(range(seqs.shape[1])), [seqs.shape[0], 1])
            positions = torch.tensor(positions).to(self.device)
            positions[seqs == 0] = 0
            S_I += self.positional_emb(positions)

        S_I = self.dropout(self.emb_layernorm(S_I))

        ########## Generation Module
        G = self.d_T_to_d(self.dropout(S_T)) + S_I

        for enc in self.text_generator:
            G = enc(G, attn_mask)

        T_L = self.d_to_d_T(G)  # d -> d_T
        t_hat = G

        for enc in self.f:
            G = enc(G)

        V_L = self.d_to_d_V(G)  # d -> d_T
        v_hat = G

        ########## Adaptive Gating
        S_V = self.v2d(self.dropout(S_V))
        S_T = self.t2d(self.dropout(S_T))

        modal_features_concat = torch.cat([S_V, S_T], dim=-1)
        gate_logits = self.adaptive_gate_KV(modal_features_concat)
        alpha = nn.functional.softmax(gate_logits / self.temperature, dim=-1)

        m = S_V * alpha[..., 0].unsqueeze(-1) + S_T * alpha[..., 1].unsqueeze(-1)
        KV_R = S_I + m

        i_hat = S_I
        for block in self.item_SA:
            i_hat = block(i_hat, attn_mask)

        generated_features_concat_q = torch.cat([v_hat, t_hat], dim=-1)
        gate_logits_q = self.adaptive_gate_Q(generated_features_concat_q)
        alpha_g = nn.functional.softmax(gate_logits_q / self.temperature, dim=-1)

        m_g = v_hat * alpha_g[..., 0].unsqueeze(-1) + t_hat * alpha_g[..., 1].unsqueeze(
            -1
        )

        Q_R = i_hat + m_g
        for block in self.encoder:
            Q_R = block(KV_R, Q_R, attn_mask)

        logits = torch.matmul(Q_R, self.item_emb.weight.T)

        return (V_L, T_L, logits)


class AGMM_S(nn.Module):
    def __init__(
        self,
        num_item: int,
        num_user: int,
        d: int = 512,
        d_V: int = 512,
        d_T: int = 512,
        num_encoder_layers: int = 3,
        num_encoder_heads: int = 4,
        num_item_attn_layers: int = 3,
        num_item_attn_heads: int = 4,
        k: int = 2,
        max_len: int = 50,
        hidden_dropout_prob: float = 0.2,
        attn_dropout_prob: float = 0.2,
        modal_dropout_prob: float = 0.2,  # dropout probability
        use_positional_embedding: bool = True,
        logit_scale_init_value: float = 2.6592,
        device: str = "cpu",
        initializer_range: float = 0.02,
        temperature=2.0,
        **kwargs,
    ):
        super().__init__()
        self.num_item = num_item
        self.num_user = num_user
        self.temperature = temperature

        self.d = d  # item hidden dim : d
        self.d_V = d_V  # dim of visual feature
        self.d_T = d_T  # dim of textual feature

        self.num_encoder_layers = num_encoder_layers
        self.num_encoder_heads = num_encoder_heads
        self.num_item_attn_layers = num_item_attn_layers
        self.num_item_attn_heads = num_item_attn_heads

        self.use_positional_embedding = use_positional_embedding
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attn_dropout_prob = attn_dropout_prob
        self.k = k  # MoE Attention experts num

        self.initializer_range = initializer_range  # for initialization
        self.device = device

        self.item_emb = nn.Embedding(self.num_item + 1, self.d, padding_idx=0)
        self.user_visual_embedding = nn.Embedding(self.num_user, self.d_V)
        self.modal_layernorm = nn.LayerNorm(self.d, eps=1e-6)
        self.dropout = nn.Dropout(modal_dropout_prob)
        self.emb_layernorm = nn.LayerNorm(d, eps=1e-6)
        self.logit_scale = nn.Parameter(
            torch.tensor(logit_scale_init_value)
        )  # Trainable logit scale for contrastive loss, inspired by CLIP (Radford et al., 2021).

        if self.use_positional_embedding:
            self.positional_emb = nn.Embedding(
                max_len, d, padding_idx=0
            )  # Positional encoding following Vaswani et al. (2017), "Attention is All You Need".

        ########## Context Encoder
        self.item_SA = nn.ModuleList(
            [
                SelfAttention(
                    self.num_item_attn_heads,
                    self.d,
                    self.hidden_dropout_prob,
                    self.attn_dropout_prob,
                )
                for _ in range(self.num_item_attn_layers)
            ]
        )
        self.encoder = nn.ModuleList(
            [
                MoEAttenBlock(
                    self.num_encoder_heads,
                    self.d,
                    self.hidden_dropout_prob,
                    self.attn_dropout_prob,
                    self.k,
                )
                for _ in range(self.num_encoder_layers)
            ]
        )  # Context Encoder with Cross Attention(MoE).

        self.v2d = nn.Linear(self.d_V, self.d)
        self.t2d = nn.Linear(self.d_T, self.d)

        ######### Adaptive_gate
        self.adaptive_gate_KV = nn.Sequential(
            nn.Linear(self.d * 2, self.d),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(self.d, 2),
        )
        self.adaptive_gate_Q = nn.Sequential(
            nn.Linear(self.d * 2, self.d),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(self.d, 2),
        )

        ########## Parameter Init
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight.data)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, users, seqs, S_V, S_T, S_Gen_Img, S_Query):
        S_V = S_V.to(self.device)
        S_T = S_T.to(self.device)
        S_I = self.item_emb(seqs).to(self.device)
        u_vis_emb = self.user_visual_embedding(users).unsqueeze(1).to(self.device)

        ########## Positional Eembedding
        tl = S_I.shape[1]  # time dim len for enforce causality
        attn_mask = ~torch.tril(
            torch.ones((tl, tl), dtype=torch.bool, device=self.device)
        )

        if self.use_positional_embedding:
            positions = np.tile(np.array(range(seqs.shape[1])), [seqs.shape[0], 1])
            positions = torch.tensor(positions).to(self.device)
            positions[seqs == 0] = 0
            S_I += self.positional_emb(positions)

        S_I = self.dropout(self.emb_layernorm(S_I))
        S_V += u_vis_emb

        S_V = self.v2d(self.dropout(S_V))
        S_T = self.t2d(self.dropout(S_T))

        modal_features_concat = torch.cat([S_V, S_T], dim=-1)
        gate_logits = self.adaptive_gate_KV(modal_features_concat)
        alpha = nn.functional.softmax(gate_logits / self.temperature, dim=-1)

        m = S_V * alpha[..., 0].unsqueeze(-1) + S_T * alpha[..., 1].unsqueeze(-1)
        KV_R = S_I + m

        i_hat = S_I
        for block in self.item_SA:
            i_hat = block(i_hat, attn_mask)

        S_Gen_Img = self.v2d(S_Gen_Img)
        S_Query = self.t2d(self.dropout(S_Query))
        generated_features_concat_q = torch.cat([S_Gen_Img, S_Query], dim=-1)

        gate_logits_q = self.adaptive_gate_Q(generated_features_concat_q)
        alpha_g = nn.functional.softmax(gate_logits_q / self.temperature, dim=-1)

        m_g = S_Gen_Img * alpha_g[..., 0].unsqueeze(-1) + S_Query * alpha_g[
            ..., 1
        ].unsqueeze(-1)
        Q_R = i_hat + m_g

        for block in self.encoder:
            Q_R = block(KV_R, Q_R, attn_mask)

        logits = torch.matmul(Q_R, self.item_emb.weight.T)

        return logits, u_vis_emb.squeeze(1)
