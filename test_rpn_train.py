"""
D-FINE Training Test Script
Tests the training pipeline with single GPU support.
Uses D-FINE-N (smallest model) for quick verification.

Usage:
    # Test with COCO dataset
    python test_rpn_train.py -c configs/dfine/dfine_hgnetv2_n_coco.yml --epochs 2 --batch-size 4

    # Test with custom dataset
    python test_rpn_train.py -c configs/dfine/custom/dfine_hgnetv2_n_custom.yml --epochs 2 --batch-size 4

    # Override dataset paths
    python test_rpn_train.py -c configs/dfine/dfine_hgnetv2_n_coco.yml \
        --train-img-folder /path/to/train/images \
        --train-ann-file /path/to/train.json \
        --val-img-folder /path/to/val/images \
        --val-ann-file /path/to/val.json \
        --epochs 2 --batch-size 4
"""

import os
import sys
import argparse
import time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig, yaml_utils
from src.misc import dist_utils
from src.solver import TASKS


def safe_get_rank():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    else:
        return 0


def main(args):
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)

    update_dict = yaml_utils.parse_cli(args.update) if args.update else {}

    cfg_updates = {
        k: v
        for k, v in args.__dict__.items()
        if k not in ["update"] and v is not None
    }
    update_dict.update(cfg_updates)

    # Override dataset paths if provided
    if args.train_img_folder:
        update_dict.setdefault("train_dataloader", {})
        update_dict["train_dataloader"].setdefault("dataset", {})
        update_dict["train_dataloader"]["dataset"]["img_folder"] = args.train_img_folder

    if args.train_ann_file:
        update_dict.setdefault("train_dataloader", {})
        update_dict["train_dataloader"].setdefault("dataset", {})
        update_dict["train_dataloader"]["dataset"]["ann_file"] = args.train_ann_file

    if args.val_img_folder:
        update_dict.setdefault("val_dataloader", {})
        update_dict["val_dataloader"].setdefault("dataset", {})
        update_dict["val_dataloader"]["dataset"]["img_folder"] = args.val_img_folder

    if args.val_ann_file:
        update_dict.setdefault("val_dataloader", {})
        update_dict["val_dataloader"].setdefault("dataset", {})
        update_dict["val_dataloader"]["dataset"]["ann_file"] = args.val_ann_file

    # Override epochs and batch size for quick testing
    if args.epochs:
        update_dict["epochs"] = args.epochs

    if args.batch_size:
        update_dict.setdefault("train_dataloader", {})
        update_dict["train_dataloader"]["total_batch_size"] = args.batch_size
        update_dict.setdefault("val_dataloader", {})
        update_dict["val_dataloader"]["total_batch_size"] = args.batch_size

    if args.num_classes is not None:
        update_dict["num_classes"] = args.num_classes

    if args.remap_mscoco_category is not None:
        update_dict["remap_mscoco_category"] = args.remap_mscoco_category

    # Disable AMP and EMA for quick testing if requested
    if args.no_amp:
        update_dict["use_amp"] = False

    if args.no_ema:
        update_dict["use_ema"] = False

    cfg = YAMLConfig(args.config, **update_dict)

    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    if safe_get_rank() == 0:
        from pprint import pprint
        print("=" * 60)
        print("D-FINE Training Test")
        print("=" * 60)
        print(f"Config: {args.config}")
        print(f"Epochs: {cfg.yaml_cfg.get('epochs', 'N/A')}")
        print(f"Device: {args.device or 'auto'}")
        print(f"AMP: {cfg.yaml_cfg.get('use_amp', False)}")
        print(f"EMA: {cfg.yaml_cfg.get('use_ema', False)}")
        print("=" * 60)

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)

    if args.resume:
        solver.cfg.resume = args.resume

    start_time = time.time()
    solver.fit()
    total_time = time.time() - start_time

    if safe_get_rank() == 0:
        import datetime
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print("=" * 60)
        print(f"Training completed in {total_time_str}")
        print("=" * 60)

    dist_utils.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D-FINE Training Test")

    # Required
    parser.add_argument("-c", "--config", type=str, required=True,
                        help="Path to YAML config file")

    # Resume/Tuning
    parser.add_argument("-r", "--resume", type=str, default=None,
                        help="Resume from checkpoint")
    parser.add_argument("-t", "--tuning", type=str, default=None,
                        help="Tuning from checkpoint")

    # Training overrides for quick testing
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--num-classes", type=int, default=None,
                        help="Override number of classes")
    parser.add_argument("--remap-mscoco-category", type=bool, default=None,
                        help="Override remap_mscoco_category")
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable automatic mixed precision")
    parser.add_argument("--no-ema", action="store_true",
                        help="Disable exponential moving average")

    # Dataset path overrides
    parser.add_argument("--train-img-folder", type=str, default=None,
                        help="Override training image folder path")
    parser.add_argument("--train-ann-file", type=str, default=None,
                        help="Override training annotation file path")
    parser.add_argument("--val-img-folder", type=str, default=None,
                        help="Override validation image folder path")
    parser.add_argument("--val-ann-file", type=str, default=None,
                        help="Override validation annotation file path")

    # General
    parser.add_argument("-d", "--device", type=str, default=None,
                        help="Device (cuda:0, cpu, etc.)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("-u", "--update", nargs="+", default=None,
                        help="Update YAML config values")

    # Environment
    parser.add_argument("--print-method", type=str, default="builtin")
    parser.add_argument("--print-rank", type=int, default=0)

    args = parser.parse_args()
    main(args)
