"""
输出训练集 / 验证集上各 class 在指定置信度(默认 0.5)下的 Precision / Recall 到 CSV, 保存到桌面。

用法示例:
    python tools/export_pr_csv.py \\
        -c configs/dfine/custom/dfine_hgnetv2_n_custom.yml \\
        -r output/dfine_hgnetv2_n_custom/best_stg2.pth

输出(默认桌面):
    per_class_pr_train_conf0.5.csv
    per_class_pr_val_conf0.5.csv
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from analyze_miss_false import build_model, infer, make_loader, match, print_summary, summarize


def parse_args():
    parser = argparse.ArgumentParser(description="输出各 class 在 conf 阈值下的 P/R 到桌面 CSV")
    parser.add_argument("-c", "--config", type=str, required=True, help="训练使用的 yaml 配置")
    parser.add_argument("-r", "--resume", type=str, required=True, help="模型权重 *.pth")
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值(默认 0.5)")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU 阈值(默认 0.5)")
    parser.add_argument("--device", type=str, default=None, help="device, 默认自动选择 cuda")
    parser.add_argument("--num-workers", type=int, default=4, help="dataloader workers")
    parser.add_argument("--desktop", type=str, default=None, help="桌面目录, 默认自动检测")
    parser.add_argument("--output-dir", type=str, default=None, help="仅用于 build_model 兼容")
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val", "both"],
        default="both",
        help="统计范围: train / val / both(默认 both)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg, solver, model = build_model(args)

    names = [c["name"] for c in cfg.val_dataloader.dataset.categories]
    print(f"classes({len(names)}): {names}")
    postprocessor = solver.postprocessor
    device = solver.device

    desktop = Path(args.desktop) if args.desktop else Path.home() / "Desktop"
    desktop.mkdir(parents=True, exist_ok=True)
    print(f"desktop: {desktop}")

    splits = ("train", "val") if args.split == "both" else (args.split,)
    for split in splits:
        print(f"\n=== inference on {split} ===")
        loader = make_loader(split, cfg, args)
        records = infer(loader, model, postprocessor, device)
        for rec in records:
            match(rec, args.conf, args.iou)
        summary = summarize(records, names)
        print_summary(split, summary)

        out_path = desktop / f"per_class_pr_{split}_conf{args.conf}.csv"
        with out_path.open("w", encoding="utf-8-sig", newline="") as f:
            f.write("class_id,class_name,gt,tp,fn,fp,recall,precision\n")
            for r in summary["per_class"]:
                f.write(
                    f"{r['class_id']},{r['class_name']},{r['gt']},{r['tp']},"
                    f"{r['fn']},{r['fp']},{r['recall']},{r['precision']}\n"
                )
        print(f"save {out_path}")


if __name__ == "__main__":
    main()
