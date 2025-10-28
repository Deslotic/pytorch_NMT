import torch, math
from torch import nn


class DyT(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(1))
        
    def forward(self, x):
        return torch.tanh(self.alpha * x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.d_model = d_model
        self.d_k = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.out_linear = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.layernorm = nn.LayerNorm(d_model)
        self.k_cache = []
        self.v_cache = []

    def forward(self, q, k, v, mask=None, kv_cache=False):
        shortcut = q
        q, k, v = self.layernorm(q), self.layernorm(k), self.layernorm(v)
        batch_size = q.shape[0]
        q = self.q_proj(q).reshape(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        if not kv_cache:
            k = self.k_proj(k).reshape(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
            v = self.v_proj(v).reshape(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        else:
            self.k_cache.append(self.k_proj(k))  # 生成当前k
            # 拼接cache
            k = torch.cat(self.k_cache, dim=1).reshape(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
            self.v_cache.append(self.v_proj(v))
            v = torch.cat(self.v_cache, dim=1).reshape(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)  # 在num_heads维度升维，广播到每个头上
        attn = self._attention(q, k, v, mask, self.dropout)
        concat = attn.transpose(1, 2).reshape(batch_size, -1, self.d_model)
        return self.out_linear(concat) + shortcut

    @staticmethod
    def _attention(query, key, value, mask=None, dropout=None):
        d_k = key.shape[-1]
        score = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(d_k)
        if mask is not None:
            score = score.float().masked_fill(mask, -1e9).type_as(score)  # 使用混合精度训练时要注意转换类型
        weights = torch.softmax(score, -1)
        if dropout is not None:
            weights = dropout(weights)
        return torch.matmul(weights, value)


class PositionEncording(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.empty(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(-1)
        div_term = torch.pow(torch.tensor(10000), torch.arange(0, d_model, 2) / d_model)
        inner = pos / div_term
        pe[:, ::2] = torch.sin(inner)
        pe[:, 1::2] = torch.cos(inner)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.shape[1]]


class Embedding(nn.Module):
    def __init__(self, vocab_size, d_model, padding_idx=None):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size,
                                      d_model,
                                      padding_idx)

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)


class FeedForwardNeutral(nn.Module):
    def __init__(self, d_model, expand_dim, dropout=0.1):
        super().__init__()
        self.l1 = nn.Linear(d_model, expand_dim)
        self.l2 = nn.Linear(expand_dim, d_model)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x):
        out = self.ln(x)
        out = self.gelu(self.l1(out))
        out = self.dropout(self.l2(out))
        return out + x


class EncoderBlock(nn.Module):
    def __init__(self, d_model, expand_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.msa = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForwardNeutral(d_model, expand_dim)

    def forward(self, x, mask=None):
        return self.ffn(self.msa(x, x, x, mask))


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, expand_dim, num_blocks=6, padding_idx=0, num_heads=8, dropout=0.1, max_len=5000):
        super().__init__()
        self.padding_idx = padding_idx
        self.embedding = Embedding(vocab_size, d_model, padding_idx)
        self.pos_enc = PositionEncording(d_model, max_len)
        self.blocks = nn.ModuleList([
            EncoderBlock(d_model, expand_dim, num_heads, dropout) for _ in range(num_blocks)
        ])

    def forward(self, x, mask=None):
        if mask is None:
            mask = self._get_padding_mask(x)
        x = self.pos_enc(self.embedding(x))
        for block in self.blocks:
            x = block(x, mask)
        return x, mask

    def _get_padding_mask(self, x: torch.Tensor):
        return (x == self.padding_idx).unsqueeze(1)


class DecoderBlock(nn.Module):
    def __init__(self, d_model, expand_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.msa = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_msa = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForwardNeutral(d_model, expand_dim, dropout)

    def forward(self, x, encoder_out, msa_mask, cross_mask, kv_cache=False):
        x = self.msa.forward(x, x, x, msa_mask, kv_cache)
        x = self.cross_msa.forward(x, encoder_out, encoder_out, cross_mask)
        return self.ffn(x)

    def clr_cache(self):
        self.msa.k_cache, self.msa.v_cache = [], []


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, expand_dim, num_blocks=6, padding_idx=0, num_heads=8, dropout=0.1, max_len=5000):
        super().__init__()
        self.padding_idx = padding_idx
        self.embedding = Embedding(vocab_size, d_model, padding_idx)
        self.pos_enc = PositionEncording(d_model, max_len)
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, expand_dim, num_heads, dropout) for _ in range(num_blocks)
        ])

    def forward(self, x, encoder_out, cross_mask, msa_mask=None, kv_cache=False):
        if msa_mask is None:
            msa_mask = self._get_padding_mask(x) | self._get_look_ahead_mask(x)
        x = self.pos_enc(self.embedding(x))
        for block in self.blocks:
            x = block(x, encoder_out, msa_mask, cross_mask, kv_cache)
        return x

    def _get_padding_mask(self, x: torch.Tensor):
        return (x == self.padding_idx).unsqueeze(1)

    def clr_cache(self):
        for block in self.blocks:
            block.clr_cache()

    @staticmethod
    def _get_look_ahead_mask(x: torch.Tensor):
        seq_len = x.shape[1]
        return (~torch.full((seq_len, seq_len), True).tril()).unsqueeze(0).to(x.device)


class Generator(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return self.linear(x)


class Generator_with_weight_tying(nn.Module):
    def __init__(self, embedding_weight):
        super().__init__()
        self.weight = embedding_weight

    def forward(self, x):
        return torch.matmul(x, self.weight.t())


class Transformer(nn.Module):
    def __init__(self, enc_vocab_size, dec_vocab_size, d_model, expand_dim, num_blocks=6, padding_idx=0, num_heads=8,
                 dropout=0.1, max_len=5000, weight_tying=False):
        super().__init__()
        self.encoder = Encoder(
            enc_vocab_size, d_model,
            expand_dim, num_blocks,
            padding_idx, num_heads,
            dropout, max_len
        )
        self.decoder = Decoder(
            dec_vocab_size, d_model,
            expand_dim, num_blocks,
            padding_idx, num_heads,
            dropout, max_len
        )
        if weight_tying:
            self.generator = Generator_with_weight_tying(self.decoder.embedding.embedding.weight)
        else:
            self.generator = Generator(dec_vocab_size, d_model)

    def forward(self, src, tgt, cross_mask=None, dec_mask=None):
        encoder_out, cross_mask = self.encoder.forward(src, cross_mask)
        tgt = self.decoder.forward(tgt, encoder_out, cross_mask, dec_mask)
        return self.generator(tgt)

    def predict(self, encoder_out, tgt, cross_mask=None, dec_mask=None):
        tgt = self.decoder.forward(tgt, encoder_out, cross_mask, dec_mask)
        return torch.softmax(self.generator(tgt[:, -1]), -1)

    def encoding(self, src, cross_mask=None):
        return self.encoder.forward(src, cross_mask)

    def predict_with_kv_cache(self, encoder_out, tgt, cross_mask=None, dec_mask=None):
        tgt = self.decoder.forward(tgt, encoder_out, cross_mask, dec_mask, True)
        return torch.softmax(self.generator(tgt), -1)

    def clr_cache(self):
        self.decoder.clr_cache()


def make_model(device, enc_vocab_size,
              dec_vocab_size, d_model,
              expand_dim, num_blocks=6,
              padding_idx=0, num_heads=8,
              dropout=0.1, max_len=5000, weight_tying=False):
    model = Transformer(enc_vocab_size, dec_vocab_size,
                        d_model, expand_dim,
                        num_blocks,padding_idx,
                        num_heads,dropout, max_len, weight_tying)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model.to(device)


if __name__ == '__main__':
    src_idx = torch.tensor([
        [1, 2, 3],
        [4, 5, 0]
    ])
    tgt_idx = torch.tensor([
        [1, 2, 3, 4],
        [5, 6, 0, 0]
    ])
    transformer = Transformer(10, 10, 4, 8, 3, 0, 2)
    print(transformer.predict(src_idx, tgt_idx).shape)
