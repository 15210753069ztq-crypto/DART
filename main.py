"""DART: Data-Aware node-parameter RouTing for continual traffic forecasting.

This release contains only the DART model (AGCRN backbone) and the three
benchmark datasets used for the main results. It runs one stage sequence
(initial stage plus incremental stages) for a given configuration and seed.
"""
import sys
import argparse
import random
import io
import json
import lzma
import os
import os.path as osp

import numpy as np
import torch
import networkx as nx
from torch_geometric.loader import DataLoader

sys.path.append("src/")
from utils.data_convert import generate_samples
from utils import fewshot
from src.model.predictors import make_predictor
from src.dataer.SpatioTemporalDataset import SpatioTemporalDataset
from utils.initialize import init, seed_anything, init_log
from utils.common_tools import mkdirs, load_test_best_model
from src.trainer.default_trainer import train, test_model


def load_npz(path):
    if osp.exists(path):
        return np.load(path, allow_pickle=True)
    xz = path + ".xz"
    if osp.exists(xz):
        with lzma.open(xz) as handle:
            payload = handle.read()
        return np.load(io.BytesIO(payload), allow_pickle=True)
    raise FileNotFoundError(path)


def main(args):
    args.logger.info("params : %s", vars(args))
    args.result = {k: {" MAE": {}, "MAPE": {}, "RMSE": {}} for k in ("3", "6", "12", "Avg")}
    args.group_result = {}
    mkdirs(args.save_data_path)
    vars(args)["graph_size_list"] = []

    for year in range(args.begin_year, args.end_year + 1):
        graph = nx.from_numpy_array(np.load(osp.join(args.graph_path, str(year) + "_adj.npz"))["x"])
        if year == args.begin_year:
            vars(args)["base_node_size"] = graph.number_of_nodes()
        vars(args)["graph_size"] = graph.number_of_nodes()
        vars(args)["year"] = year
        args.graph_size_list.append(graph.number_of_nodes())

        inputs = generate_samples(31, osp.join(args.save_data_path, str(year)),
                                  load_npz(osp.join(args.raw_data_path, str(year) + ".npz"))["x"], graph,
                                  val_test_mix=False) \
            if args.data_process else load_npz(osp.join(args.save_data_path, str(year) + ".npz"))
        inputs = {k: inputs[k] for k in inputs.keys()}

        vars(args)["n_prev"] = args.graph_size if year == args.begin_year else args.graph_size_list[-2]
        new_idx = np.arange(args.n_prev, args.graph_size)
        inputs["train_x"], inputs["train_mask"] = fewshot.fewshot_masks(
            inputs["train_x"], new_idx, args.fewshot_k, getattr(args, "steps_per_day", 288))
        if year == args.begin_year:
            vars(args)["y_mean"] = float(inputs["train_y"].mean())
            vars(args)["y_std"] = float(inputs["train_y"].std())

        # Data-aware gate: alpha_i = [n_i/(n_i+tau)] / [W/(W+tau)].
        n_win = inputs["train_mask"].sum(0).astype(np.float64)
        tau = float(getattr(args, "steps_per_day", 288)) * float(getattr(args, "dart_tau", 1.0))
        W = float(inputs["train_mask"].shape[0])
        alpha = (n_win / (n_win + tau)) / (W / (W + tau))
        vars(args)["dart_alpha"] = torch.from_numpy(np.clip(alpha, 0.0, 1.0)).float().to(args.device)
        if len(new_idx):
            args.logger.info("[DART] new-node alpha {:.3f}".format(float(alpha[new_idx].mean())))

        raw_adj = np.load(osp.join(args.graph_path, str(year) + "_adj.npz"))["x"]
        vars(args)["groups"] = {} if year == args.begin_year else fewshot.node_groups(raw_adj, args.n_prev, args.graph_size)
        args.logger.info("[fewshot] K={} new nodes={} valid new windows={}".format(
            args.fewshot_k, len(new_idx),
            int(inputs["train_mask"][:, new_idx].sum(0).min()) if len(new_idx) else 0))

        adj = np.load(osp.join(args.graph_path, str(year) + "_adj.npz"))["x"]
        adj = adj / (np.sum(adj, 1, keepdims=True) + 1e-6)
        vars(args)["adj"] = torch.from_numpy(adj).to(torch.float).to(args.device)

        if year == args.begin_year and args.load_first_year:
            model, _ = load_test_best_model(args)
            test_loader = DataLoader(SpatioTemporalDataset(inputs, "test"), batch_size=args.batch_size,
                                     shuffle=False, pin_memory=True, num_workers=0)
            test_model(model, args, test_loader, pin_memory=True)
            continue

        train(inputs, args)

    args.logger.info("\n\n")
    for i in ["3", "6", "12", "Avg"]:
        for j in [" MAE", "RMSE", "MAPE"]:
            info, info_list = "", []
            for year in range(args.begin_year, args.end_year + 1):
                if year in args.result[i][j]:
                    info += "{:>10.2f}\t".format(args.result[i][j][year])
                    info_list.append(args.result[i][j][year])
            args.logger.info("{:<4}\t{}\t".format(i, j) + info + "\t{:>8.2f}".format(np.mean(info_list)))

    total_time = 0
    for year in range(args.begin_year, args.end_year + 1):
        if year in args.result:
            info = "year\t{:<4}\ttotal_time\t{:>10.4f}\taverage_time\t{:>10.4f}\tepoch\t{}".format(
                year, args.result[year]["total_time"], args.result[year]["average_time"], args.result[year]["epoch_num"])
            total_time += args.result[year]["total_time"]
            args.logger.info(info)
    args.logger.info("total time: {:.4f}".format(total_time))

    out = {"logname": args.logname, "method": "DART", "seed": args.seed, "fewshot_k": args.fewshot_k,
           "total_time": total_time,
           "years": {str(y): {**args.group_result.get(y, {}),
                              "epoch_num": args.result.get(y, {}).get("epoch_num")}
                     for y in range(args.begin_year, args.end_year + 1)}}
    res_dir = osp.join(osp.dirname(osp.abspath(__file__)), "results")
    os.makedirs(res_dir, exist_ok=True)
    with open(osp.join(res_dir, "{}-{}.json".format(args.logname, args.seed)), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--conf", type=str, default="configs/pems_dart_k3.json")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--gpuid", type=int, default=0)
    parser.add_argument("--load_first_year", type=int, default=0,
                        help="0: train the initial stage; 1: load an existing initial-stage checkpoint")
    args = parser.parse_args()
    vars(args)["device"] = torch.device("cuda:{}".format(args.gpuid)) \
        if torch.cuda.is_available() and args.gpuid != -1 else "cpu"
    init(args)
    seed_anything(args.seed)
    init_log(args)
    main(args)
