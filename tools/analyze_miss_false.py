"""
统计训练集/验证集(测试集)上的漏检(FN)与误检(FP)

判定规则(与 COCO 标准一致, 类别感知):
    - 置信度 >= --conf 且 IoU >= --iou 且类别一致的预测框 -> 正确检出(TP)
    - 未匹配到预测框的 GT          -> 漏检(FN)
    - 未匹配到 GT 的预测框         -> 误检(FP)

用法示例:
    python tools/analyze_miss_false.py \\
        -c configs/dfine/custom/dfine_hgnetv2_n_custom.yml \\
        -r output/dfine_hgnetv2_n_custom/best_stg2.pth \\
        --data both --conf 0.5 --iou 0.5 --save-images

输出(默认 <output_dir>/analysis/conf0.5_iou0.5/):
    summary.json                汇总结果
    per_class_<split>.csv       每类 GT/TP/FN/FP/recall/precision
    per_image_<split>.csv       每张图 漏检/误检 明细
    images_<split>/             有漏检/误检的图片(绿框GT, 红框预测, --save-images 时)
"""

import argparse
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from PIL import Image, ImageDraw, ImageFont

from src.core import YAMLConfig
from src.data.dataset.coco_dataset import CocoDetection
from src.misc import dist_utils
from src.solver import TASKS
from src.solver.validator import scale_boxes


def parse_args():
    parser = argparse.ArgumentParser(description="统计训练集/测试集上的漏检(FN)与误检(FP)")
    parser.add_argument("-c", "--config", type=str, required=True, help="训练使用的 yaml 配置")
    parser.add_argument("-r", "--resume", type=str, required=True, help="模型权重 *.pth")
    parser.add_argument(
        "--data",
        type=str,
        choices=["train", "val", "both"],
        default="both",
        help="统计范围: train / val / both(默认 both)",
    )
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值(默认 0.5)")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU 阈值(默认 0.5)")
    parser.add_argument("--device", type=str, default=None, help="device, 默认自动选择 cuda")
    parser.add_argument("--num-workers", type=int, default=4, help="dataloader workers")
    parser.add_argument("--save-images", action="store_true", help="保存有漏检/误检的标注图")
    parser.add_argument("--limit", type=int, default=None, help="每份数据集最多处理的图片数(调试用)")
    parser.add_argument("-o", "--output-dir", type=str, default=None, help="输出目录")
    return parser.parse_args()


def build_model(args):
    update = {
        "resume": args.resume,
        "device": args.device,
        "use_ema": True,
        "use_wandb": False,
    }
    if args.output_dir is not None:
        update["output_dir"] = args.output_dir
    cfg = YAMLConfig(args.config, **update)
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver._setup()
    if cfg.resume:
        solver.load_resume_state(cfg.resume)
    model = solver.ema.module if solver.ema else solver.model
    model.eval()
    print(f"use_ema: {solver.ema is not None}, last_epoch: {solver.last_epoch}")
    return cfg, solver, model


def make_loader(split, cfg, args):
    if split == "val":
        return cfg.val_dataloader
    val_ds = cfg.val_dataloader.dataset
    train_cfg = cfg.yaml_cfg["train_dataloader"]
    ds = CocoDetection(
        img_folder=train_cfg["dataset"]["img_folder"],
        ann_file=train_cfg["dataset"]["ann_file"],
        transforms=val_ds._transforms,
        return_masks=False,
    )
    bs = train_cfg.get("total_batch_size", None) or train_cfg.get("batch_size", 8)
    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        collate_fn=cfg.val_dataloader.collate_fn,
        pin_memory=False,
    )


@torch.no_grad()
def infer(loader, model, postprocessor, device, limit=None):
    model.eval()
    records = []
    for i, (samples, targets) in enumerate(loader):
        if limit is not None and len(records) >= limit:
            break
        samples = samples.to(device)
        targets = [
            {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()}
            for t in targets
        ]
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        outputs = model(samples)
        results = postprocessor(outputs, orig_target_sizes)
        for idx, (target, result) in enumerate(zip(targets, results)):
            ow, oh = [int(v) for v in target["orig_size"].tolist()]
            gt_boxes = scale_boxes(
                target["boxes"].float().clone().cpu(),
                (oh, ow),
                (samples.shape[-1], samples.shape[-2]),
            )
            records.append(
                {
                    "image_id": target["image_id"].item(),
                    "image_path": target["image_path"],
                    "gt_boxes": gt_boxes,
                    "gt_labels": target["labels"].clone().cpu(),
                    "pred_boxes": result["boxes"].cpu(),
                    "pred_labels": result["labels"].cpu(),
                    "pred_scores": result["scores"].cpu(),
                    "full_pred_boxes": result["boxes"].cpu(),
                    "full_pred_labels": result["labels"].cpu(),
                    "full_pred_scores": result["scores"].cpu(),
                }
            )
        if (i + 1) % 20 == 0 or (i + 1) == len(loader):
            print(f"  {i + 1}/{len(loader)} batches, {len(records)} images")
    return records


def match_agnostic(p_boxes, p_labels, g_boxes, g_labels, iou_thresh):
    """Class-agnostic greedy matching (IoU only) for building the confusion matrix.

    Returns:
        pairs: list of (gt_label, pred_label) for every matched pair
        fn_labels: labels of unmatched GT boxes
        fp_labels: labels of unmatched predicted boxes
    """
    n_pred, n_gt = len(p_boxes), len(g_boxes)
    matched_p, matched_g = set(), set()
    pairs = []
    if n_pred > 0 and n_gt > 0:
        ious = box_iou(p_boxes, g_boxes)
        p_idx, g_idx = torch.nonzero(ious >= iou_thresh, as_tuple=True)
        if len(p_idx):
            vals = ious[p_idx, g_idx]
            order = torch.argsort(-vals)
            for pi, gi in zip(p_idx[order].tolist(), g_idx[order].tolist()):
                if pi in matched_p or gi in matched_g:
                    continue
                matched_p.add(pi)
                matched_g.add(gi)
                pairs.append((int(g_labels[gi]), int(p_labels[pi])))
    fn_labels = [int(g_labels[i]) for i in range(n_gt) if i not in matched_g]
    fp_labels = [int(p_labels[i]) for i in range(n_pred) if i not in matched_p]
    return pairs, fn_labels, fp_labels


def match(rec, conf_thresh, iou_thresh):
    keep = rec["pred_scores"] >= conf_thresh
    p_boxes = rec["pred_boxes"][keep]
    p_labels = rec["pred_labels"][keep]
    p_scores = rec["pred_scores"][keep]
    g_boxes = rec["gt_boxes"]
    g_labels = rec["gt_labels"]

    n_pred, n_gt = len(p_boxes), len(g_boxes)
    matched_p, matched_g = set(), set()
    if n_pred > 0 and n_gt > 0:
        ious = box_iou(p_boxes, g_boxes)
        cand = (ious >= iou_thresh) & (p_labels[:, None] == g_labels[None, :])
        p_idx, g_idx = torch.nonzero(cand, as_tuple=True)
        if len(p_idx):
            vals = ious[p_idx, g_idx]
            order = torch.argsort(-vals)
            for pi, gi in zip(p_idx[order].tolist(), g_idx[order].tolist()):
                if pi in matched_p or gi in matched_g:
                    continue
                matched_p.add(pi)
                matched_g.add(gi)

    conf_pairs, conf_fn, conf_fp = match_agnostic(p_boxes, p_labels, g_boxes, g_labels, iou_thresh)
    rec["conf_pairs"] = conf_pairs
    rec["conf_fn_labels"] = conf_fn
    rec["conf_fp_labels"] = conf_fp

    fn_idx = [i for i in range(n_gt) if i not in matched_g]
    fp_idx = [i for i in range(n_pred) if i not in matched_p]
    rec["pred_boxes"] = p_boxes
    rec["pred_labels"] = p_labels
    rec["pred_scores"] = p_scores
    rec["n_gt"] = n_gt
    rec["n_pred"] = n_pred
    rec["n_tp"] = len(matched_g)
    rec["n_fn"] = len(fn_idx)
    rec["n_fp"] = len(fp_idx)
    rec["fn_labels"] = [int(g_labels[i]) for i in fn_idx]
    rec["fp_labels"] = [int(p_labels[i]) for i in fp_idx]
    return rec


def summarize(records, names):
    n_images = len(records)
    n_gt = n_tp = n_fn = n_fp = 0
    img_fn = img_fp = 0
    gt_cnt, fn_cnt, fp_cnt = Counter(), Counter(), Counter()
    for rec in records:
        n_gt += rec["n_gt"]
        n_tp += rec["n_tp"]
        n_fn += rec["n_fn"]
        n_fp += rec["n_fp"]
        img_fn += 1 if rec["n_fn"] > 0 else 0
        img_fp += 1 if rec["n_fp"] > 0 else 0
        gt_cnt.update(rec["gt_labels"].tolist())
        fn_cnt.update(rec["fn_labels"])
        fp_cnt.update(rec["fp_labels"])

    per_class = []
    for i in sorted(set(gt_cnt) | set(fn_cnt) | set(fp_cnt)):
        tp = gt_cnt[i] - fn_cnt[i]
        fp = fp_cnt[i]
        per_class.append(
            {
                "class_id": i,
                "class_name": names[i] if i < len(names) else str(i),
                "gt": gt_cnt[i],
                "tp": tp,
                "fn": fn_cnt[i],
                "fp": fp,
                "recall": round(tp / gt_cnt[i], 4) if gt_cnt[i] else 0.0,
                "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
            }
        )

    return {
        "n_images": n_images,
        "n_gt": n_gt,
        "n_tp": n_tp,
        "n_fn": n_fn,
        "n_fp": n_fp,
        "recall": round(n_tp / n_gt, 4) if n_gt else 0.0,
        "precision": round(n_tp / (n_tp + n_fp), 4) if (n_tp + n_fp) else 0.0,
        "images_with_fn": img_fn,
        "images_with_fp": img_fp,
        "per_class": per_class,
    }


def print_summary(split, s):
    print(f"\n===== {split.upper()} =====")
    print(f"images        : {s['n_images']}")
    print(f"GT boxes      : {s['n_gt']}")
    print(f"TP (检出)      : {s['n_tp']}")
    print(f"漏检 FN        : {s['n_fn']}   ({s['n_fn'] / s['n_gt'] * 100:.2f}%)" if s["n_gt"] else "漏检 FN : 0")
    print(f"误检 FP        : {s['n_fp']}")
    print(f"Recall        : {s['recall']}")
    print(f"Precision     : {s['precision']}")
    print(f"含漏检的图片数   : {s['images_with_fn']}")
    print(f"含误检的图片数   : {s['images_with_fp']}")
    print("--- 按类别 ---")
    print(f"{'class':<12}{'gt':>6}{'tp':>6}{'fn':>6}{'fp':>6}{'recall':>9}{'precision':>11}")
    for r in s["per_class"]:
        print(
            f"{r['class_name']:<12}{r['gt']:>6}{r['tp']:>6}{r['fn']:>6}{r['fp']:>6}"
            f"{r['recall']:>9.4f}{r['precision']:>11.4f}"
        )


def build_confusion_matrix(records, names):
    """Build a (n_classes + 1) x (n_classes + 1) confusion matrix.

    Rows = true label, columns = predicted label, last row/col = background
    (FP row / FN column), from the class-agnostic matching recorded in match().
    """
    n_classes = len(names)
    class_to_idx = {i: i for i in range(n_classes)}
    matrix = np.zeros((n_classes + 1, n_classes + 1), dtype=int)
    for rec in records:
        for g, p in rec["conf_pairs"]:
            matrix[class_to_idx[g], class_to_idx[p]] += 1
        for g in rec["conf_fn_labels"]:
            matrix[class_to_idx[g], n_classes] += 1
        for p in rec["conf_fp_labels"]:
            matrix[n_classes, class_to_idx[p]] += 1
    labels = list(names) + ["background"]
    return matrix, labels


def plot_confusion_matrix(matrix, labels, title, save_path):
    size = matrix.shape[0]
    fig, ax = plt.subplots(figsize=(max(10, size * 0.9), max(8, size * 0.8)))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(size)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    row_sum = matrix.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        row_pct = np.where(row_sum > 0, matrix / np.where(row_sum > 0, row_sum, 1), 0)
    thresh = matrix.max() / 2.0
    fontsize = max(6, min(10, 320 // size))
    for i in range(size):
        for j in range(size):
            cnt = int(matrix[i, j])
            if cnt == 0:
                continue
            pct = row_pct[i, j] * 100
            ax.text(
                j,
                i,
                f"{cnt}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cnt > thresh else "black",
                fontsize=fontsize,
            )

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def compute_curves(records, names, iou_thresh):
    """按 COCO 方式(每类分数降序贪心匹配)统计所有预测框的 TP/FP, 用于 PR/F1 曲线。

    返回:
        all_dets:       全类别合并的 [(score, is_tp), ...]
        per_class_dets: 每个类别各自的 [(score, is_tp), ...]
        n_gt_per_class: 每类 GT 数量
    """
    n_classes = len(names)
    all_dets = []
    per_class_dets = [[] for _ in range(n_classes)]
    n_gt_per_class = [0] * n_classes
    for rec in records:
        g_boxes = rec["gt_boxes"]
        g_labels = rec["gt_labels"]
        p_boxes = rec["full_pred_boxes"]
        p_labels = rec["full_pred_labels"]
        p_scores = rec["full_pred_scores"]
        n_p, n_g = len(p_boxes), len(g_boxes)
        for i in range(n_classes):
            gt_idx = (g_labels == i).nonzero(as_tuple=True)[0]
            n_gt_per_class[i] += len(gt_idx)
            p_idx = (p_labels == i).nonzero(as_tuple=True)[0]
            if len(p_idx) == 0:
                continue
            scores = p_scores[p_idx]
            order = torch.argsort(-scores)
            p_idx_s = p_idx[order].tolist()
            scores_s = scores[order].tolist()
            if n_g == 0 or len(gt_idx) == 0:
                for s in scores_s:
                    all_dets.append((s, False))
                    per_class_dets[i].append((s, False))
                continue
            sub = box_iou(p_boxes, g_boxes)[p_idx_s][:, gt_idx].numpy()
            gt_order = np.argsort(-sub, axis=1)
            matched = np.zeros(len(gt_idx), dtype=bool)
            for k, s in enumerate(scores_s):
                is_tp = False
                for gi in gt_order[k]:
                    if sub[k, gi] >= iou_thresh and not matched[gi]:
                        matched[gi] = True
                        is_tp = True
                        break
                all_dets.append((s, is_tp))
                per_class_dets[i].append((s, is_tp))
    return all_dets, per_class_dets, n_gt_per_class


def build_curve(dets, n_gt):
    """由 (score, is_tp) 列表构造精确率/召回率/F1 曲线(按分数降序累积)。"""
    if not dets:
        return {"scores": [], "precision": [], "recall": [], "f1": []}
    dets = sorted(dets, key=lambda d: -d[0])
    scores = [d[0] for d in dets]
    tp = np.cumsum([1 if d[1] else 0 for d in dets])
    fp = np.cumsum([0 if d[1] else 1 for d in dets])
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_gt if n_gt > 0 else np.zeros_like(tp)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return {"scores": scores, "precision": precision, "recall": recall, "f1": f1}


def plot_pr_curve(split, overall, per_class, names, out_root, iou_thresh):
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, curve in enumerate(per_class):
        if not curve["recall"]:
            continue
        ax.plot(curve["recall"], curve["precision"], label=names[i], lw=1.5)
    if overall["recall"]:
        ax.plot(
            overall["recall"], overall["precision"],
            label="all classes", color="k", lw=2.5,
        )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="best")
    ax.set_title(f"Precision-Recall Curve - {split} (iou={iou_thresh})")
    save_path = out_root / f"pr_curve_{split}.png"
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"save {save_path}")


def plot_f1_curve(split, overall, per_class, names, out_root, iou_thresh):
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, curve in enumerate(per_class):
        if not curve["f1"]:
            continue
        ax.plot(curve["scores"], curve["f1"], label=names[i], lw=1.5)
    if overall["f1"]:
        ax.plot(
            overall["scores"], overall["f1"],
            label="all classes", color="k", lw=2.5,
        )
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("F1 score")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="best")
    ax.set_title(f"F1 Curve - {split} (iou={iou_thresh})")
    save_path = out_root / f"f1_curve_{split}.png"
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"save {save_path}")


def save_curves(split, records, names, out_root, iou_thresh):
    all_dets, per_class_dets, n_gt_per_class = compute_curves(records, names, iou_thresh)
    overall = build_curve(all_dets, int(sum(n_gt_per_class)))
    per_class = [
        build_curve(dets, int(n_gt_per_class[i]))
        for i, dets in enumerate(per_class_dets)
    ]
    plot_pr_curve(split, overall, per_class, names, out_root, iou_thresh)
    plot_f1_curve(split, overall, per_class, names, out_root, iou_thresh)

    data_path = out_root / f"curves_{split}.json"
    with data_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "split": split,
                "iou_thresh": iou_thresh,
                "overall": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in overall.items()},
                "per_class": [
                    {
                        "class_id": i,
                        "class_name": names[i],
                        **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in curve.items()},
                    }
                    for i, curve in enumerate(per_class)
                ],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"save {data_path}")


def save_predictions(split, records, out_root):
    """保存未做阈值过滤的原始预测, 便于后续重新绘制曲线而无需重新推理。"""
    data = []
    for rec in records:
        data.append(
            {
                "image_id": rec["image_id"],
                "image_path": rec["image_path"],
                "gt_boxes": rec["gt_boxes"].numpy(),
                "gt_labels": rec["gt_labels"].numpy(),
                "pred_boxes": rec["full_pred_boxes"].numpy(),
                "pred_labels": rec["full_pred_labels"].numpy(),
                "pred_scores": rec["full_pred_scores"].numpy(),
            }
        )
    save_path = out_root / f"predictions_{split}.pkl"
    with save_path.open("wb") as f:
        pickle.dump(data, f)
    print(f"save {save_path}")


def save_outputs(split, records, summary, names, out_root, conf_thresh=0.5, iou_thresh=0.5):
    out_root.mkdir(parents=True, exist_ok=True)

    per_class_path = out_root / f"per_class_{split}.csv"
    with per_class_path.open("w", encoding="utf-8", newline="") as f:
        f.write("class_id,class_name,gt,tp,fn,fp,recall,precision\n")
        for r in summary["per_class"]:
            f.write(
                f"{r['class_id']},{r['class_name']},{r['gt']},{r['tp']},{r['fn']},"
                f"{r['fp']},{r['recall']},{r['precision']}\n"
            )
    print(f"save {per_class_path}")

    ordered = sorted(records, key=lambda r: (r["n_fn"] + r["n_fp"], r["image_id"]), reverse=True)
    per_image_path = out_root / f"per_image_{split}.csv"
    with per_image_path.open("w", encoding="utf-8", newline="") as f:
        f.write("image_id,file_name,n_gt,n_pred,n_tp,n_fn,n_fp,missed_classes,false_classes\n")
        for r in ordered:
            missed = ";".join(names[int(l)] for l in r["fn_labels"])
            false_d = ";".join(names[int(l)] for l in r["fp_labels"])
            f.write(
                f"{r['image_id']},{os.path.basename(r['image_path'])},{r['n_gt']},{r['n_pred']},"
                f"{r['n_tp']},{r['n_fn']},{r['n_fp']},{missed},{false_d}\n"
            )
    print(f"save {per_image_path}")

    matrix, labels = build_confusion_matrix(records, names)
    conf_json_path = out_root / f"confusion_{split}.json"
    with conf_json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "split": split,
                "conf_thresh": conf_thresh,
                "iou_thresh": iou_thresh,
                "labels": labels,
                "matrix": matrix.tolist(),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"save {conf_json_path}")

    png_path = out_root / f"confusion_matrix_{split}.png"
    plot_confusion_matrix(
        matrix,
        labels,
        f"Confusion Matrix - {split} (conf={conf_thresh}, iou={iou_thresh})",
        png_path,
    )
    print(f"save {png_path}")


def draw_image(rec, names, conf_thresh, save_path):
    img = Image.open(rec["image_path"]).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    lw = max(2, int(min(w, h) / 300))
    fs = max(14, int(min(w, h) / 50))
    try:
        font = ImageFont.load_default(size=fs)
    except TypeError:
        font = ImageFont.load_default()

    for box, lab in zip(rec["gt_boxes"], rec["gt_labels"]):
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=lw)
        draw.text((x1, max(0, y1 - fs)), names[int(lab)], fill="lime", font=font)

    for box, lab, score in zip(rec["pred_boxes"], rec["pred_labels"], rec["pred_scores"]):
        if score < conf_thresh:
            continue
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        draw.rectangle([x1, y1, x2, y2], outline="red", width=lw)
        draw.text((x1, max(0, y2)), f"{names[int(lab)]} {score:.2f}", fill="red", font=font)

    img.save(save_path)


def save_images(split, records, names, out_root, conf_thresh):
    img_dir = out_root / f"images_{split}"
    img_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for rec in records:
        if rec["n_fn"] == 0 and rec["n_fp"] == 0:
            continue
        save_path = img_dir / f"{rec['image_id']}_fn{rec['n_fn']}_fp{rec['n_fp']}.png"
        draw_image(rec, names, conf_thresh, save_path)
        count += 1
    print(f"save {count} images to {img_dir}")


def main():
    args = parse_args()
    cfg, solver, model = build_model(args)

    out_root = Path(cfg.output_dir) / "analysis" / f"conf{args.conf}_iou{args.iou}"
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"output: {out_root}")

    names = [c["name"] for c in cfg.val_dataloader.dataset.categories]
    print(f"classes({len(names)}): {names}")
    postprocessor = solver.postprocessor
    device = solver.device

    splits = ["train", "val"] if args.data == "both" else [args.data]
    summaries = {}
    for split in splits:
        print(f"\n=== inference on {split} ===")
        loader = make_loader(split, cfg, args)
        records = infer(loader, model, postprocessor, device, limit=args.limit)
        save_predictions(split, records, out_root)
        for rec in records:
            match(rec, args.conf, args.iou)
        summary = summarize(records, names)
        print_summary(split, summary)
        summaries[split] = summary
        save_outputs(split, records, summary, names, out_root, args.conf, args.iou)
        save_curves(split, records, names, out_root, args.iou)
        if args.save_images:
            save_images(split, records, names, out_root, args.conf)

    with (out_root / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"save {out_root / 'summary.json'}")

    print("\nDone.")


if __name__ == "__main__":
    main()
