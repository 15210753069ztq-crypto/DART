import os
import re
import json
import torch
import os.path as osp
from src.model.predictors import make_predictor


def mkdirs(path):
    if not os.path.exists(path):
        os.makedirs(path)


def load_json_file(file_path):
    with open(file_path, "r") as f:
        s = f.read()
        s = re.sub(r'\s', "", s)
    return json.loads(s)


def _load_checkpoint(args, path, n_nodes):
    args.logger.info("[*] load from {}".format(path))
    state_dict = torch.load(path, map_location=args.device)["model_state_dict"]
    model = make_predictor(args)
    model.expand_nodes(n_nodes)
    model.load_state_dict(state_dict)
    return model.to(args.device)


def load_best_model(args):
    loss = []
    year_dir = osp.join(args.model_path, args.logname + "-" + str(args.seed), str(args.year - 1))
    for filename in os.listdir(year_dir):
        loss.append(filename[0:-4])
    loss = sorted(loss, key=float)
    load_path = osp.join(year_dir, loss[0] + ".pkl")
    n_nodes = args.graph_size_list[-2] if len(args.graph_size_list) >= 2 else args.graph_size
    return _load_checkpoint(args, load_path, n_nodes), loss[0]


def load_test_best_model(args):
    loss = []
    year_dir = osp.join(args.model_path, args.logname + "-" + str(args.seed), str(args.year))
    for filename in os.listdir(year_dir):
        loss.append(filename[0:-4])
    loss = sorted(loss, key=float)
    load_path = osp.join(year_dir, loss[0] + ".pkl")
    return _load_checkpoint(args, load_path, args.graph_size), loss[0]
