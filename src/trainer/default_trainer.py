import torch
import numpy as np
import os.path as osp
import torch.nn.functional as func
from torch import optim
from datetime import datetime
from torch_geometric.utils import to_dense_batch
from torch_geometric.loader import DataLoader

from src.model.predictors import make_predictor
from dataer.SpatioTemporalDataset import SpatioTemporalDataset
from utils.metric import cal_metric, masked_mae_np, cal_group_metric
from utils.common_tools import mkdirs, load_best_model


def masked_loss(lossfunc, y, pred, m=None):
    if m is None:
        return lossfunc(y, pred, reduction="mean")
    err = lossfunc(pred, y, reduction="none").mean(-1)
    return (err * m).sum() / (m.sum() + 1e-8)


def old_node_positions(args):
    return torch.arange(min(args.n_prev, args.graph_size))


def train(inputs, args):
    path = osp.join(args.path, str(args.year))
    mkdirs(path)

    lossfunc = func.mse_loss if args.loss == "mse" else func.smooth_l1_loss
    train_mask = inputs.get("train_mask")
    train_loader = DataLoader(SpatioTemporalDataset(inputs, "train"), batch_size=args.batch_size,
                              shuffle=True, pin_memory=True, num_workers=0)
    val_loader = DataLoader(SpatioTemporalDataset(inputs, "val"), batch_size=args.batch_size,
                            shuffle=False, pin_memory=True, num_workers=0)
    test_loader = DataLoader(SpatioTemporalDataset(inputs, "test"), batch_size=args.batch_size,
                             shuffle=False, pin_memory=True, num_workers=0)
    args.logger.info("[*] Year " + str(args.year) + " Dataset load!")

    if args.init and args.year > args.begin_year:
        model, _ = load_best_model(args)
        model.expand_nodes(args.graph_size)
    else:
        model = make_predictor(args).to(args.device)
        model.expand_nodes(args.graph_size)

    if hasattr(model, "count_parameters"):
        model.count_parameters()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    args.logger.info("[*] Year " + str(args.year) + " Training start")
    lowest_validation_loss = 1e7
    counter = 0
    patience = 5
    model.train()
    use_time = []

    for epoch in range(args.epoch):
        start_time = datetime.now()
        cn = 0
        training_loss = 0.0
        for batch_idx, data in enumerate(train_loader):
            if epoch == 0 and batch_idx == 0:
                args.logger.info("node number {}".format(data.x.shape))
            data = data.to(args.device, non_blocking=True)
            optimizer.zero_grad()
            pred = model(data, args.adj)
            m = data.m if "m" in data else None
            loss = masked_loss(lossfunc, data.y, pred, m)
            if getattr(args, "dart", None) is not None and args.dart.get("lam", 0) > 0 and hasattr(model, "last_shared"):
                loss = loss + args.dart["lam"] * masked_loss(lossfunc, data.y, model.last_shared, m)
            training_loss += float(loss)
            cn += 1
            loss.backward()
            optimizer.step()

        elapsed = (datetime.now() - start_time).total_seconds()
        total_time = elapsed if epoch == 0 else total_time + elapsed
        use_time.append(elapsed)
        training_loss = training_loss / cn

        validation_loss = 0.0
        cn = 0
        val_pos = old_node_positions(args).to(args.device)
        model.eval()
        with torch.no_grad():
            for data in val_loader:
                data = data.to(args.device, non_blocking=True)
                pred = model(data, args.adj)
                pred, _ = to_dense_batch(pred, batch=data.batch)
                data.y, _ = to_dense_batch(data.y, batch=data.batch)
                pred = pred[:, val_pos, :]
                data.y = data.y[:, val_pos, :]
                validation_loss += float(masked_mae_np(data.y.cpu().data.numpy(), pred.cpu().data.numpy(), 0))
                cn += 1
        validation_loss = float(validation_loss / cn)
        model.train()
        args.logger.info(f"epoch:{epoch}, training loss:{training_loss:.4f} validation loss:{validation_loss:.4f}")

        if validation_loss <= lowest_validation_loss:
            counter = 0
            lowest_validation_loss = round(validation_loss, 4)
            torch.save({"model_state_dict": model.state_dict()},
                       osp.join(path, str(round(validation_loss, 4)) + ".pkl"))
        else:
            counter += 1
            if counter > patience:
                break

    best_model_path = osp.join(path, str(lowest_validation_loss) + ".pkl")
    model.load_state_dict(torch.load(best_model_path, args.device)["model_state_dict"])
    model = model.to(args.device)
    test_model(model, args, test_loader, True)
    args.result[args.year] = {"total_time": total_time, "average_time": sum(use_time) / len(use_time),
                              "epoch_num": epoch + 1}
    args.logger.info("Finished optimization, total time:{:.2f} s, best model:{}".format(total_time, best_model_path))


def test_model(model, args, testset, pin_memory):
    model.eval()
    pred_, truth_ = [], []
    loss = 0.0
    with torch.no_grad():
        cn = 0
        for data in testset:
            data = data.to(args.device, non_blocking=pin_memory)
            pred = model(data, args.adj)
            loss += func.mse_loss(data.y, pred, reduction="mean")
            pred, _ = to_dense_batch(pred, batch=data.batch)
            data.y, _ = to_dense_batch(data.y, batch=data.batch)
            pred_.append(pred.cpu().data.numpy())
            truth_.append(data.y.cpu().data.numpy())
            cn += 1
        loss = loss / cn
        args.logger.info("[*] loss:{:.4f}".format(loss))
        pred_ = np.concatenate(pred_, 0)
        truth_ = np.concatenate(truth_, 0)
        cal_metric(truth_, pred_, args)
        if getattr(args, "groups", None) is not None:
            args.group_result[args.year] = cal_group_metric(truth_, pred_, args.groups, args)
