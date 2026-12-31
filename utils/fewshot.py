"""Few-shot visibility protocol and sensor groups."""
import numpy as np
import torch
from torch_geometric.utils import k_hop_subgraph

STEPS_PER_DAY = 288
DAYS = 31
TRAIN_LEN = int(DAYS * STEPS_PER_DAY * 0.6)
X_LEN = Y_LEN = 12


def window_end_steps(num_windows, train_len=TRAIN_LEN):
    expected = train_len - 1 - (X_LEN + Y_LEN) + 1
    if num_windows != expected:
        raise ValueError(f"Training windows {num_windows} do not match the protocol (expected {expected})")
    return (train_len - 1) - np.arange(num_windows)


def fewshot_masks(train_x, new_idx, k_days, steps_per_day=STEPS_PER_DAY, train_len=None):
    num_windows, _, n = train_x.shape
    mask = np.ones((num_windows, n), dtype=np.float32)
    if k_days < 0 or len(new_idx) == 0:
        return train_x, mask
    if train_len is None:
        train_len = num_windows + X_LEN + Y_LEN
    ends = window_end_steps(num_windows, train_len)
    obs_start = train_len - k_days * steps_per_day
    x_steps = ends[:, None] - (X_LEN + Y_LEN) + np.arange(X_LEN)[None, :]
    x_visible = (x_steps >= obs_start).astype(train_x.dtype)
    train_x = train_x.copy()
    train_x[:, :, new_idx] *= x_visible[:, :, None]
    valid = (ends - (X_LEN + Y_LEN) >= obs_start).astype(np.float32)
    mask[:, new_idx] = valid[:, None]
    return train_x, mask


def undirected_edge_index(adj):
    rows, cols = np.nonzero(adj)
    keep = rows != cols
    return torch.from_numpy(np.stack([rows[keep], cols[keep]])).long()


def node_groups(adj, n_prev, n_cur, num_hops=2):
    new_idx = np.arange(n_prev, n_cur)
    old_idx = np.arange(n_prev)
    if len(new_idx) == 0:
        return {"New": new_idx, "Old-Near": np.array([], dtype=int), "Old-Far": old_idx}
    subset, _, _, _ = k_hop_subgraph(torch.from_numpy(new_idx).long(), num_hops,
                                     undirected_edge_index(adj), num_nodes=n_cur)
    near = np.intersect1d(subset.numpy(), old_idx)
    far = np.setdiff1d(old_idx, near)
    return {"New": new_idx, "Old-Near": near, "Old-Far": far}
