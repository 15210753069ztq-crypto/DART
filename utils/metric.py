import numpy as np

def mask_np(array, null_val):
    if np.isnan(null_val):
        return (~np.isnan(null_val)).astype('float32')
    else:
        return np.not_equal(array, null_val).astype('float32')


def masked_mape_np(y_true, y_pred, null_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        mask = mask_np(y_true, null_val)
        mask /= mask.mean()
        mape = np.abs((y_pred - y_true) / y_true)
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape) * 100


def masked_mse_np(y_true, y_pred, null_val=np.nan):
    mask = mask_np(y_true, null_val)
    mask /= mask.mean()
    mse = (y_true - y_pred) ** 2
    return np.mean(np.nan_to_num(mask * mse))


def masked_mae_np(y_true, y_pred, null_val=np.nan):
    mask = mask_np(y_true, null_val)
    mask /= mask.mean()
    mae = np.abs(y_true - y_pred)
    return np.mean(np.nan_to_num(mask * mae))


def cal_metric(ground_truth, prediction, args):
    args.logger.info("[*] year {}, testing".format(args.year))
    mae_list, rmse_list, mape_list = [], [], []
    for i in range(1, 13):
        mae = masked_mae_np(ground_truth[:, :, :i], prediction[:, :, :i], 0)
        rmse = masked_mse_np(ground_truth[:, :, :i], prediction[:, :, :i], 0) ** 0.5
        mape = masked_mape_np(ground_truth[:, :, :i], prediction[:, :, :i], 0)
        mae_list.append(mae)
        rmse_list.append(rmse)
        mape_list.append(mape)
        if i==3 or i==6 or i==12:
            args.logger.info("T:{:d}\tMAE\t{:.4f}\tRMSE\t{:.4f}\tMAPE\t{:.4f}".format(i,mae,rmse,mape))
            args.result[str(i)][" MAE"][args.year] = mae
            args.result[str(i)]["MAPE"][args.year] = mape
            args.result[str(i)]["RMSE"][args.year] = rmse
    args.result["Avg"][" MAE"][args.year] = np.mean(mae_list)
    args.result["Avg"]["RMSE"][args.year] = np.mean(rmse_list)
    args.result["Avg"]["MAPE"][args.year] = np.mean(mape_list)
    args.logger.info("T:Avg\tMAE\t{:.4f}\tRMSE\t{:.4f}\tMAPE\t{:.4f}".format(np.mean(mae_list), np.mean(rmse_list), np.mean(mape_list)))


def avg_metrics(ground_truth, prediction):
    """与 cal_metric 的 T:Avg 口径一致：对前 i 步（i=1..12）的指标再取平均。输入 [S, N, 12]。"""
    mae, rmse, mape = [], [], []
    for i in range(1, 13):
        g, p = ground_truth[:, :, :i], prediction[:, :, :i]
        mae.append(masked_mae_np(g, p, 0))
        rmse.append(masked_mse_np(g, p, 0) ** 0.5)
        mape.append(masked_mape_np(g, p, 0))
    return {"MAE": float(np.mean(mae)), "RMSE": float(np.mean(rmse)), "MAPE": float(np.mean(mape))}


def cal_group_metric(ground_truth, prediction, groups, args):
    """groups: {组名: 节点下标数组}。另返回新节点的逐节点 MAE（用于 E4）。"""
    res = {"All": avg_metrics(ground_truth, prediction)}
    for name, idx in groups.items():
        if len(idx) == 0:
            continue
        res[name] = avg_metrics(ground_truth[:, idx, :], prediction[:, idx, :])
        args.logger.info("[group] year {} {:<8} n={:<4d} MAE {:.4f} RMSE {:.4f} MAPE {:.4f}".format(
            args.year, name, len(idx), res[name]["MAE"], res[name]["RMSE"], res[name]["MAPE"]))
    new_idx = groups.get("New", [])
    res["New_node_MAE"] = [avg_metrics(ground_truth[:, [j], :], prediction[:, [j], :])["MAE"] for j in new_idx]
    res["n_nodes"] = {k: int(len(v)) for k, v in groups.items()}
    return res