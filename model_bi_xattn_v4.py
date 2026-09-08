
import torch
import torch.nn as nn
from config_bi_xattn_v4 import *


class VecEncoder(nn.Module):
    def __init__(self, n_in, hidden, dropout=0.1):
        super().__init__()
        self.x_proj = nn.Linear(n_in, hidden)
        self.m_proj = nn.Linear(n_in, hidden)
        self.net = nn.Sequential(
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask):
        h = self.x_proj(x) + self.m_proj(mask)
        return self.net(h)


class TokenProjector(nn.Module):
    def __init__(self, hidden_in, n_tokens, d_model, dropout=0.1):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.fc = nn.Sequential(
            nn.Linear(hidden_in, n_tokens * d_model),
            nn.GELU(),
            nn.LayerNorm(n_tokens * d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h):
        z = self.fc(h)
        return z.view(h.shape[0], self.n_tokens, self.d_model)


class FFN(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(x + self.net(x))


class AttnResidual(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v):
        out, _ = self.attn(q, k, v, need_weights=False)
        return self.norm(q + self.drop(out))


class CrossBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.self_e = AttnResidual(d_model, n_heads, dropout)
        self.self_a = AttnResidual(d_model, n_heads, dropout)
        self.cross_e = AttnResidual(d_model, n_heads, dropout)
        self.cross_a = AttnResidual(d_model, n_heads, dropout)
        self.ffn_e = FFN(d_model, dropout)
        self.ffn_a = FFN(d_model, dropout)

    def forward(self, e_tok, a_tok, cond_tok):
        e_tok = self.self_e(e_tok, e_tok, e_tok)
        a_tok = self.self_a(a_tok, a_tok, a_tok)

        a_ctx = torch.cat([a_tok, cond_tok], dim=1)
        e_ctx = torch.cat([e_tok, cond_tok], dim=1)

        e_tok = self.cross_e(e_tok, a_ctx, a_ctx)
        a_tok = self.cross_a(a_tok, e_ctx, e_ctx)

        e_tok = self.ffn_e(e_tok)
        a_tok = self.ffn_a(a_tok)
        return e_tok, a_tok


class LowRankHead(nn.Module):
    def __init__(self, in_dim, out_dim, rank):
        super().__init__()
        self.proj = nn.Linear(in_dim, rank)
        self.weight = nn.Parameter(torch.randn(rank, out_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, h):
        z = self.proj(h)
        return z @ self.weight + self.bias


class BiCrossAttentionNet(nn.Module):
    def __init__(self, n_expr, n_site, n_cond):
        super().__init__()
        self.cond_emb = nn.Embedding(n_cond, COND_EMB_DIM)
        self.cond_to_token = nn.Linear(COND_EMB_DIM, D_MODEL)

        self.enc_e = VecEncoder(n_expr, HIDDEN_VEC, DROPOUT)
        self.enc_a = VecEncoder(n_site, HIDDEN_VEC, DROPOUT)

        self.e_tok_proj = TokenProjector(HIDDEN_VEC, E_TOKENS, D_MODEL, DROPOUT)
        self.a_tok_proj = TokenProjector(HIDDEN_VEC, A_TOKENS, D_MODEL, DROPOUT)

        self.blocks = nn.ModuleList([CrossBlock(D_MODEL, N_HEADS, DROPOUT) for _ in range(N_XATTN_BLOCKS)])

        self.fuse = nn.Sequential(
            nn.Linear(HIDDEN_VEC * 2 + D_MODEL * 2 + COND_EMB_DIM, HIDDEN_VEC),
            nn.GELU(),
            nn.LayerNorm(HIDDEN_VEC),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_VEC, HIDDEN_VEC),
            nn.GELU(),
            nn.LayerNorm(HIDDEN_VEC),
            nn.Dropout(DROPOUT),
        )

        self.head_e = LowRankHead(HIDDEN_VEC, n_expr, DECODE_RANK)
        self.head_a_logit = LowRankHead(HIDDEN_VEC, n_site, DECODE_RANK)
        self.head_a_calib = LowRankHead(HIDDEN_VEC, n_site, max(64, DECODE_RANK // 2))

    def forward(self, xe, xa, mE, mA, cond_id):
        c = self.cond_emb(cond_id)
        cond_tok = self.cond_to_token(c).unsqueeze(1)

        hE = self.enc_e(xe, mE)
        hA = self.enc_a(xa, mA)

        e_tok = self.e_tok_proj(hE)
        a_tok = self.a_tok_proj(hA)

        for blk in self.blocks:
            e_tok, a_tok = blk(e_tok, a_tok, cond_tok)

        e_pool = e_tok.mean(dim=1)
        a_pool = a_tok.mean(dim=1)

        fused = self.fuse(torch.cat([hE, hA, e_pool, a_pool, c], dim=1))

        pred_e = self.head_e(fused)
        pred_a_logit = self.head_a_logit(fused)
        pred_a_ratio = torch.sigmoid(pred_a_logit + self.head_a_calib(fused))
        return pred_e, pred_a_logit, pred_a_ratio