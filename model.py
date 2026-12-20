import torch
from torch import nn
from transformers import AutoModel

from dataset import WEIGHTS


class PriceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            WEIGHTS, attn_implementation="sdpa", reference_compile=False, local_files_only=True
        )
        self.pad_id = self.encoder.config.pad_token_id
        dim = self.encoder.config.hidden_size
        self.price = nn.Sequential(
            nn.Linear(dim * 3 + 4, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1)
        )
        self.none = nn.Linear(dim, 1)

    def forward(self, ids, spans, numeric, mask):
        h = self.encoder(input_ids=ids, attention_mask=ids.ne(self.pad_id).long()).last_hidden_state
        row = torch.arange(len(ids), device=ids.device)[:, None]
        start, end = spans.unbind(-1)
        prefix = nn.functional.pad(h.float().cumsum(1), (0, 0, 1, 0))
        mean = (prefix[row, end + 1] - prefix[row, start]) / (end - start + 1).unsqueeze(-1)
        x = torch.cat((h[row, start], h[row, end], mean, numeric), dim=-1)
        scores = self.price(x).squeeze(-1).float().masked_fill(~mask, -torch.inf)
        return torch.cat((self.none(h[:, 0]).float(), scores), dim=1)


def marginal_loss(logits, gold):
    correct = logits.masked_fill(~gold, -torch.inf)
    return (logits.logsumexp(1) - correct.logsumexp(1)).mean()
