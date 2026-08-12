"""
按置信度阈值扫描统计 TP/TN/FP/FN, 并绘制 per-class 的折线图:
    - 横轴 conf, 纵轴 FP 数量     (每类一条不同颜色的线)
    - 横轴 conf, 纵轴 FN 数量     (每类一条不同颜色的线)
    - 横轴 conf, 纵轴 Precision   (每类一条不同颜色的线)
    - 横轴 conf, 纵轴 Recall      (每类一条不同颜色的线)

判定规则(与 COCO 标准一致, 类别感知):
    - 置信度 >= conf 且 IoU >= iou 且类别一致的预测框 -> 正确检出(TP)
    - 未匹配到预测框的 GT          -> 漏检(FN)
    - 未匹配到 GT 的预测框         -> 误检(FP)
    - 图像级 真阴性(TN): 该图某类无 GT 且该类也没有任何置信度 >= conf 的预测
    - Precision = TP / (TP + FP), Recall = TP / GT

验证数据集直接取自 yml 配置里的 val_dataloader(COCO 格式: images + annotation json),
无需手动输入数据路径。

用法示例:
    python tools/plot_conf_fp_fn.py \\
        -c configs/dfine/custom/dfine_hgnetv2_n_custom.yml \\
        -m output/dfine_hgnetv2_n_custom/best_stg2.pth

注意: -c 需要传入能构建出模型结构的完整配置(如 dfine_hgnetv2_n_custom.yml,
其 __include__ 已包含 configs/dataset/custom_detection.yml 的数据集定义)。
仅传 configs/dataset/custom_detection.yml 无法构建模型结构。

输出(默认 <config output_dir>/analysis/conf_fp_fn/):
    table.csv                   每 (conf, class) 一行: conf,class_id,class_name,tp,tn,fp,fn,precision,recall
    conf_vs_fp.png              横轴 conf, 纵轴 FP, 每类一条线
    conf_vs_fn.png              横轴 conf, 纵轴 FN, 每类一条线
    conf_vs_precision.png       横轴 conf, 纵轴 Precision, 每类一条线
    conf_vs_recall.png          横轴 conf, 纵轴 Recall, 每类一条线
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig
from src.solver import TASKS


def parse_args():
    parser = argparse.ArgumentParser(
        description="扫描 conf 阈值统计 TP/TN/FP/FN 并绘制 FP/FN/Precision/Recall 折线图"
    )
    parser.add_argument("-c", "--config", type=str, required=True, help="能构建出模型结构的完整 yaml 配置")
    parser.add_argument("-m", "--model", type=str, required=True, help="模型权重 *.pth")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU 阈值(默认 0.5)")
    parser.add_argument("--conf-min", type=float, default=0.0, help="扫描的置信度下限(默认 0.0)")
    parser.add_argument("--conf-max", type=float, default=1.0, help="扫描的置信度上限(默认 1.0)")
    parser.add_argument("--conf-step", type=float, default=0.05, help="扫描步长(默认 0.05)")
    parser.add_argument("--summary-conf", type=float, default=0.5, help="终端打印明细的置信度(默认 0.5)")
    parser.add_argument("--device", type=str, default=None, help="device, 默认自动选择 cuda")
    parser.add_argument("-o", "--output-dir", type=str, default=None, help="输出目录")
    parser.add_argument("--limit", type=int, default=None, help="最多处理的图片数(调试用)")
    return parser.parse_args()


def build(args):
    update = {
        "resume": args.model,
        "device": args.device,
        "use_ema": True,
        "use_wandb": False,
    }
    if args.output_dir is not None:
        update["output_dir"] = args.output_dir
    cfg = YAMLConfig(args.config, **update)

    if "model" not in cfg.yaml_cfg:
        raise ValueError(
            f"\n传入的 yaml 无法构建模型结构: {args.config}\n"
            f"configs/dataset/custom_detection.yml 只包含数据集定义。\n"
            f"请传入完整的训练/模型配置, 如 configs/dfine/custom/dfine_hgnetv2_n_custom.yml\n"
            f"(该文件 __include__ 中已包含 custom_detection.yml 的数据集部分)。"
        )

    ds = cfg.yaml_cfg["val_dataloader"]["dataset"]
    print(f"val images : {ds['img_folder']}")
    print(f"val ann    : {ds['ann_file']}")

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver._setup()
    if cfg.resume:
        solver.load_resume_state(cfg.resume)
    model = solver.ema.module if solver.ema else solver.model
    model.eval()
    print(f"use_ema: {solver.ema is not None}, last_epoch: {solver.last_epoch}")
    return cfg, solver, model


def compute_per_class_dets(records, n_classes, iou_thresh):
    """按 COCO 每类分数降序贪心匹配, 记录每个检测的 (score, is_tp, image_index)。

    返回:
        dets:      每类一个 dict {"scores", "is_tp", "img"}, 均按 score 降序
        n_gt_class: 每类 GT 总数
        has_gt:    (n_images, n_classes) bool, 该图某类是否存在 GT
    """
    scores_all = [[] for _ in range(n_classes)]
    is_tp_all = [[] for _ in range(n_classes)]
    img_all = [[] for _ in range(n_classes)]
    n_images = len(records)
    has_gt = np.zeros((n_images, n_classes), dtype=bool)
    n_gt_class = np.zeros(n_classes, dtype=int)

    for img_i, rec in enumerate(records):
        g_boxes = rec["gt_boxes"]
        g_labels = rec["gt_labels"]
        p_boxes = rec["full_pred_boxes"]
        p_labels = rec["full_pred_labels"]
        p_scores = rec["full_pred_scores"]
        n_p, n_g = len(p_boxes), len(g_boxes)
        iou = box_iou(p_boxes, g_boxes).numpy() if (n_p > 0 and n_g > 0) else None
        for i in range(n_classes):
            gt_idx = (g_labels == i).nonzero(as_tuple=True)[0]
            if len(gt_idx):
                n_gt_class[i] += len(gt_idx)
                has_gt[img_i, i] = True
            p_idx = (p_labels == i).nonzero(as_tuple=True)[0]
            if len(p_idx) == 0:
                continue
            scores = p_scores[p_idx]
            order = torch.argsort(-scores)
            p_idx_s = p_idx[order].tolist()
            scores_s = scores[order].tolist()
            if len(gt_idx) == 0:
                for s in scores_s:
                    scores_all[i].append(s)
                    is_tp_all[i].append(False)
                    img_all[i].append(img_i)
                continue
            sub = iou[np.ix_(p_idx_s, gt_idx)]
            gt_order = np.argsort(-sub, axis=1)
            matched = np.zeros(len(gt_idx), dtype=bool)
            for k, s in enumerate(scores_s):
                is_tp = False
                for gi in gt_order[k]:
                    if sub[k, gi] >= iou_thresh and not matched[gi]:
                        matched[gi] = True
                        is_tp = True
                        break
                scores_all[i].append(s)
                is_tp_all[i].append(is_tp)
                img_all[i].append(img_i)

    dets = []
    for i in range(n_classes):
        dets.append(
            {
                "scores": scores_all[i],
                "is_tp": is_tp_all[i],
                "img": img_all[i],
            }
        )
    return dets, n_gt_class, has_gt


def sweep_counts(dets, n_gt_class, has_gt, confs):
    """对每个 conf 阈值统计每类 TP/TN/FP/FN。"""
    n_classes = len(n_gt_class)
    n_images = len(has_gt)
    rows = []
    for t in confs:
        row = {"conf": float(t), "classes": []}
        for c in range(n_classes):
            keep = np.asarray(dets[c]["scores"], dtype=np.float64) >= t
            n_keep = int(keep.sum())
            tp = int(np.count_nonzero(keep & np.asarray(dets[c]["is_tp"], dtype=bool)))
            fp = n_keep - tp
            fn = int(n_gt_class[c]) - tp
            present = np.zeros(n_images, dtype=bool)
            if n_keep:
                present[np.asarray(dets[c]["img"], dtype=int)[keep]] = True
            neg = ~has_gt[:, c]
            tn = int(np.count_nonzero(neg & ~present))
            row["classes"].append({"tp": tp, "tn": tn, "fp": fp, "fn": fn})
        rows.append(row)
    return rows


def plot_curve(confs, series, names, ylabel, title, save_path, ylim=None, overall=None):
    n = len(series)
    colors = cm.tab20(np.linspace(0, 1, n)) if n <= 20 else cm.turbo(np.linspace(0, 1, n))
    fig, ax = plt.subplots(figsize=(10, 7))
    for i, s in enumerate(series):
        if s is None:
            continue
        ax.plot(confs, s, marker="o", ms=3, lw=1.6, color=colors[i], label=names[i])
    if overall is not None:
        ax.plot(confs, overall, color="k", lw=2.6, linestyle="--", label="all classes")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel(ylabel)
    ax.set_xlim(confs[0], confs[-1])
    if ylim is not None:
        ax.set_ylim(ylim)
    else:
        ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, ncol=2, loc="upper center")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"save {save_path}")


def print_table(conf_slot, names, n_gt_class):
    print(f"\n===== 明细 (conf={conf_slot['conf']:.2f}, 每类 TP/TN/FP/FN/Precision/Recall) =====")
    print(f"{'class':<12}{'gt':>6}{'tp':>6}{'tn':>6}{'fp':>6}{'fn':>6}{'precision':>11}{'recall':>9}")
    for i, name in enumerate(names):
        c = conf_slot["classes"][i]
        denom = c["tp"] + c["fp"]
        prec = c["tp"] / denom if denom > 0 else 0.0
        rec = c["tp"] / n_gt_class[i] if n_gt_class[i] > 0 else 0.0
        print(
            f"{name:<12}{int(n_gt_class[i]):>6}{c['tp']:>6}{c['tn']:>6}{c['fp']:>6}{c['fn']:>6}"
            f"{prec:>11.4f}{rec:>9.4f}"
        )


def main():
    args = parse_args()
    cfg, solver, model = build(args)

    out_root = Path(cfg.output_dir) / "analysis" / "conf_fp_fn"
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"output: {out_root}")

    loader = cfg.val_dataloader
    names = [c["name"] for c in loader.dataset.categories]
    n_classes = len(names)
    print(f"classes({n_classes}): {names}")
    cfg_num = cfg.yaml_cfg.get("num_classes")
    if cfg_num is not None and int(cfg_num) != n_classes:
        print(f"[warning] 配置 num_classes={cfg_num} 与当前标注类别数 {n_classes} 不一致!")

    from analyze_miss_false import infer

    records = infer(loader, model, solver.postprocessor, solver.device, limit=args.limit)
    print(f"inference done, {len(records)} images")

    dets, n_gt_class, has_gt = compute_per_class_dets(records, n_classes, args.iou)
    confs = np.round(np.arange(args.conf_min, args.conf_max + 1e-9, args.conf_step), 6)
    print(f"conf sweep: {confs}")

    rows = sweep_counts(dets, n_gt_class, has_gt, confs)

    with (out_root / "table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        f.write("conf,class_id,class_name,tp,tn,fp,fn,precision,recall\n")
        for row in rows:
            for i, name in enumerate(names):
                c = row["classes"][i]
                denom = c["tp"] + c["fp"]
                f.write(
                    f"{row['conf']},{i},{name},{c['tp']},{c['tn']},{c['fp']},{c['fn']},"
                    f"{c['tp'] / denom if denom > 0 else 0.0:g},"
                    f"{c['tp'] / n_gt_class[i] if n_gt_class[i] > 0 else 0.0:g}\n"
                )
            tot_tp = sum(c["tp"] for c in row["classes"])
            tot_tn = sum(c["tn"] for c in row["classes"])
            tot_fp = sum(c["fp"] for c in row["classes"])
            tot_fn = sum(c["fn"] for c in row["classes"])
            tot_denom = tot_tp + tot_fp
            tot_gt = int(n_gt_class.sum())
            f.write(
                f"{row['conf']},-1,all,{tot_tp},{tot_tn},{tot_fp},{tot_fn},"
                f"{tot_tp / tot_denom if tot_denom > 0 else 0.0:g},"
                f"{tot_tp / tot_gt if tot_gt > 0 else 0.0:g}\n"
            )
    print(f"save {out_root / 'table.csv'}")

    fp_series, fn_series, prec_series, rec_series = [], [], [], []
    for i in range(n_classes):
        if n_gt_class[i] == 0 and not dets[i]["scores"]:
            fp_series.append(None)
            fn_series.append(None)
            prec_series.append(None)
            rec_series.append(None)
            continue
        fp_series.append([r["classes"][i]["fp"] for r in rows])
        fn_series.append([r["classes"][i]["fn"] for r in rows])
        tp = np.array([r["classes"][i]["tp"] for r in rows], dtype=np.float64)
        fp = np.array([r["classes"][i]["fp"] for r in rows], dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
            rec = np.divide(tp, n_gt_class[i], out=np.zeros_like(tp), where=n_gt_class[i] > 0)
        prec_series.append(prec.tolist())
        rec_series.append(rec.tolist())

    def overall_counts(key):
        vals = None
        for i, s in enumerate(fp_series):
            if s is None:
                continue
            arr = np.array([r["classes"][i][key] for r in rows], dtype=np.float64)
            vals = arr if vals is None else vals + arr
        return vals

    total_tp = np.array([sum(c["tp"] for c in r["classes"]) for r in rows], dtype=np.float64)
    total_fp = np.array([sum(c["fp"] for c in r["classes"]) for r in rows], dtype=np.float64)
    total_gt = float(n_gt_class.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        overall_prec = np.divide(total_tp, total_tp + total_fp, out=np.ones_like(total_tp), where=(total_tp + total_fp) > 0)
        overall_rec = np.divide(total_tp, total_gt, out=np.zeros_like(total_tp), where=total_gt > 0)

    plot_curve(confs, fp_series, names, "False Positive count", "FP vs conf (per class)", out_root / "conf_vs_fp.png", overall=overall_counts("fp"))
    plot_curve(confs, fn_series, names, "False Negative count", "FN vs conf (per class)", out_root / "conf_vs_fn.png", overall=overall_counts("fn"))
    plot_curve(confs, prec_series, names, "Precision", "Precision vs conf (per class)", out_root / "conf_vs_precision.png", ylim=(0, 1), overall=overall_prec)
    plot_curve(confs, rec_series, names, "Recall", "Recall vs conf (per class)", out_root / "conf_vs_recall.png", ylim=(0, 1), overall=overall_rec)

    nearest = min(rows, key=lambda r: abs(r["conf"] - args.summary_conf))
    print_table(nearest, names, n_gt_class)

    with (out_root / "summary.json").open("w", encoding="utf-8") as f:
        import json

        json.dump(
            {
                "iou_thresh": args.iou,
                "names": names,
                "n_gt_class": n_gt_class.tolist(),
                "rows": rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"save {out_root / 'summary.json'}")
    print("\nDone.")


if __name__ == "__main__":
    main()