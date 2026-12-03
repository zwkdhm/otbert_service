import torch
import torch.nn as nn


class TextcnnEncoder(nn.Module):
    def __init__(self, args):
        super(TextcnnEncoder, self).__init__()
        self.emb_size = args.emb_size
        self.hidden_size = args.hidden_size
        ks = getattr(args, "kernel_sizes", None)
        if ks is None:
            ks = [getattr(args, "kernel_size", 3)]
        self.kernel_sizes = ks
        m = len(self.kernel_sizes)
        base = self.hidden_size // m
        rem = self.hidden_size - base * m
        out_channels = [base] * m
        for i in range(rem):
            out_channels[i] += 1
        self.convs = nn.ModuleList(
            [nn.Conv2d(1, c, (k, self.emb_size)) for k, c in zip(self.kernel_sizes, out_channels)]
        )
        self.drop = nn.Dropout(args.dropout)

    def forward(self, emb, seg):
        bsz, seq_length, _ = emb.size()
        outs = []
        for k, conv in zip(self.kernel_sizes, self.convs):
            pad = torch.zeros([bsz, k - 1, self.emb_size], device=emb.device)
            x = torch.cat([pad, emb], dim=1).unsqueeze(1)
            y = conv(x).squeeze(3)
            y = torch.relu(y)
            y = y.transpose(1, 2)
            outs.append(y)
        hidden = torch.cat(outs, dim=2)
        hidden = self.drop(hidden)
        return hidden
