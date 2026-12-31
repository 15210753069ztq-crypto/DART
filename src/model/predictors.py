"""DART predictor on the AGCRN backbone.

The model exposes two forecasting paths that share the same backbone weights:
a shared path without sensor-specific parameters and a sensor-specific path.
A gate alpha_i computed from the number of labelled windows per sensor blends
the two forecasts and attenuates outgoing adaptive-graph messages.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def dart_on(args):
    return getattr(args, "dart", None) is not None and getattr(args, "dart_alpha", None) is not None


def dart_mix(model, z_shared, z_node, alpha):
    """y = y_shared + alpha * (y_node - y_shared); keep shared output for loss."""
    model.last_shared = model.outputs(z_shared)
    return model.outputs(z_shared + alpha[None, :, None] * (z_node - z_shared))


class PredBase(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.node_emb_names = []
        self.num_nodes = args.base_node_size

    def expand_nodes(self, n):
        if n <= self.num_nodes:
            return
        for name in self.node_emb_names:
            p = getattr(self, name)
            new_rows = torch.randn(n - self.num_nodes, p.shape[1], dtype=p.dtype, device=p.device)
            setattr(self, name, nn.Parameter(torch.cat([p.data, new_rows], dim=0)))
        self.num_nodes = n

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        node = sum(getattr(self, k).numel() for k in self.node_emb_names)
        self.args.logger.info(f"Total Parameters: {total} (node embeddings: {node})")

    def inputs(self, data, N):
        return data.x.reshape(-1, N, self.args.x_len)

    def outputs(self, z):
        return (z * self.args.y_std + self.args.y_mean).reshape(-1, self.args.y_len)


class AVWGCN(nn.Module):
    """Node-adaptive graph convolution: weights = E @ weight pool."""
    def __init__(self, cin, cout, emb, cheb_k=2):
        super().__init__()
        self.cheb_k = cheb_k
        self.w_pool = nn.Parameter(torch.empty(emb, cheb_k, cin, cout))
        self.b_pool = nn.Parameter(torch.zeros(emb, cout))
        nn.init.xavier_normal_(self.w_pool)

    def forward(self, x, E, A):
        N = E.shape[0]
        supports = torch.stack([torch.eye(N, device=x.device), A])
        xg = torch.einsum("knm,bmc->bnkc", supports, x)
        W = torch.einsum("nd,dkio->nkio", E, self.w_pool)
        return torch.einsum("bnki,nkio->bno", xg, W) + E @ self.b_pool


class AGCRN(PredBase):
    """Two-layer node-adaptive GRU with learned graph softmax(ReLU(E E^T))."""
    def __init__(self, args, hidden=32, emb=10, layers=2):
        super().__init__(args)
        self.E = nn.Parameter(torch.randn(args.base_node_size, emb))
        self.node_emb_names = ["E"]
        self.hidden = hidden
        self.gates = nn.ModuleList()
        self.cands = nn.ModuleList()
        cin = 1
        for _ in range(layers):
            self.gates.append(AVWGCN(cin + hidden, 2 * hidden, emb))
            self.cands.append(AVWGCN(cin + hidden, hidden, emb))
            cin = hidden
        self.head = nn.Linear(hidden, args.y_len)
        if getattr(args, "dart", None) is not None:
            # Shared embedding used by the shared path.
            self.e_bar = nn.Parameter(torch.randn(1, emb))

    def forward(self, data, adj):
        N = adj.shape[0]
        seq = self.inputs(data, N).unsqueeze(-1)
        E = self.E[:N]
        if not dart_on(self.args):
            return self.outputs(self._run(seq, E, F.softmax(F.relu(E @ E.T), dim=1)))
        alpha = self.args.dart_alpha[:N]
        cfg = self.args.dart
        Eb = self.e_bar.expand(N, -1)
        E_mix = E if cfg.get("shrink", True) else Eb + alpha[:, None] * (E - Eb)
        A = F.softmax(F.relu(E_mix @ E_mix.T), dim=1)
        if cfg.get("weaken_edge", True):
            A = A * alpha[None, :]
        A = A / (A.sum(1, keepdim=True) + 1e-8)
        z_node = self._run(seq, E_mix, A)
        z_shared = self._run(seq, Eb, torch.full((N, N), 1.0 / N, device=seq.device))
        if not cfg.get("mix", True):
            return self.outputs(z_node)
        return dart_mix(self, z_shared, z_node, alpha)

    def _run(self, seq, E, A):
        for gate, cand in zip(self.gates, self.cands):
            h = torch.zeros(seq.shape[0], seq.shape[1], self.hidden, device=seq.device)
            outs = []
            for t in range(seq.shape[2]):
                xt = seq[:, :, t]
                zr = torch.sigmoid(gate(torch.cat([xt, h], -1), E, A))
                z, r = zr.chunk(2, dim=-1)
                hc = torch.tanh(cand(torch.cat([xt, z * h], -1), E, A))
                h = r * h + (1 - r) * hc
                outs.append(h)
            seq = torch.stack(outs, dim=2)
        return self.head(seq[:, :, -1])


def make_predictor(args):
    if args.predictor != "agcrn":
        raise ValueError(f"Unknown predictor {args.predictor}; DART release supports agcrn only.")
    return AGCRN(args)
