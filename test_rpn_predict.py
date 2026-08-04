"""
D-FINE Prediction/Inference Test Script
Tests the inference pipeline with a trained model.
Supports single image and video input.

Usage:
    # Predict on a single image
    python test_rpn_predict.py -c configs/dfine/dfine_hgnetv2_n_coco.yml \
        -r path/to/model.pth -i path/to/image.jpg

    # Predict on a video
    python test_rpn_predict.py -c configs/dfine/dfine_hgnetv2_n_coco.yml \
        -r path/to/model.pth -i path/to/video.mp4

    # Predict on a directory of images
    python test_rpn_predict.py -c configs/dfine/dfine_hgnetv2_n_coco.yml \
        -r path/to/model.pth -i path/to/image_dir/ --output-dir results/

    # Run on CPU
    python test_rpn_predict.py -c configs/dfine/dfine_hgnetv2_n_coco.yml \
        -r path/to/model.pth -i path/to/image.jpg --device cpu

    # Custom confidence threshold
    python test_rpn_predict.py -c configs/dfine/dfine_hgnetv2_n_coco.yml \
        -r path/to/model.pth -i path/to/image.jpg --threshold 0.5
"""

import os
import sys
import argparse
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig

COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
    'stop sign', 'parking meter', 'bench', 'wild bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
    'backpack', 'umbrella', 'handbag/satchel', 'tie', 'luggage', 'frisbee',
    'skating and skiing shoes', 'snowboard', 'baseball', 'kite', 'baseball bat',
    'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl/basin',
    'banana', 'apple', 'sandwich', 'orange/tangerine', 'broccoli', 'carrot',
    'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dinning table', 'toilet', 'moniter/tv', 'laptop',
    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock',
    'vase', 'scissors', 'stuffed toy', 'hair dryer', 'toothbrush'
]


def get_class_name(class_id, num_classes):
    if num_classes == 80 and class_id < len(COCO_CLASSES):
        return COCO_CLASSES[class_id]
    return f"class_{class_id}"


def draw_boxes(image, labels, boxes, scores, thrh=0.4, num_classes=80):
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except (IOError, OSError):
        font = ImageFont.load_default()

    scr = scores
    lab = labels[scr > thrh]
    box = boxes[scr > thrh]
    scrs = scr[scr > thrh]

    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
        (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
    ]

    for j, b in enumerate(box):
        class_id = lab[j].item()
        color = colors[class_id % len(colors)]
        class_name = get_class_name(class_id, num_classes)
        label_text = f"{class_name} {scrs[j].item():.2f}"

        draw.rectangle(list(b), outline=color, width=2)

        bbox = font.getbbox(label_text)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        text_y = max(0, b[1] - text_h - 4)
        draw.rectangle([b[0], text_y, b[0] + text_w + 4, text_y + text_h + 4], fill=color)
        draw.text((b[0] + 2, text_y), text=label_text, fill="white", font=font)

    return image


def process_image(model, device, file_path, output_dir, threshold, num_classes):
    im_pil = Image.open(file_path).convert("RGB")
    w, h = im_pil.size
    orig_size = torch.tensor([[w, h]]).to(device)

    transforms = T.Compose([
        T.Resize((640, 640)),
        T.ToTensor(),
    ])
    im_data = transforms(im_pil).unsqueeze(0).to(device)

    output = model(im_data, orig_size)
    labels, boxes, scores = output

    result_image = draw_boxes(im_pil.copy(), labels[0], boxes[0], scores[0], threshold, num_classes)

    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}_result.jpg")
    result_image.save(output_path)
    print(f"  Saved: {output_path}")

    det_count = (scores[0] > threshold).sum().item()
    return det_count


def process_video(model, device, file_path, output_dir, threshold, num_classes):
    cap = cv2.VideoCapture(file_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}_result.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (orig_w, orig_h))

    transforms = T.Compose([
        T.Resize((640, 640)),
        T.ToTensor(),
    ])

    frame_count = 0
    total_detections = 0
    print(f"  Processing {total_frames} frames...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        w, h = frame_pil.size
        orig_size = torch.tensor([[w, h]]).to(device)
        im_data = transforms(frame_pil).unsqueeze(0).to(device)

        output = model(im_data, orig_size)
        labels, boxes, scores = output

        det_count = (scores[0] > threshold).sum().item()
        total_detections += det_count

        result_image = draw_boxes(frame_pil, labels[0], boxes[0], scores[0], threshold, num_classes)
        frame = cv2.cvtColor(np.array(result_image), cv2.COLOR_RGB2BGR)
        out.write(frame)
        frame_count += 1

        if frame_count % 50 == 0:
            print(f"  Processed {frame_count}/{total_frames} frames...")

    cap.release()
    out.release()
    print(f"  Saved: {output_path}")
    print(f"  Total detections: {total_detections} across {frame_count} frames")


def main(args):
    print("=" * 60)
    print("D-FINE Prediction Test")
    print("=" * 60)

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading config: {args.config}")
    cfg = YAMLConfig(args.config, resume=args.resume)

    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    print(f"Loading checkpoint: {args.resume}")
    checkpoint = torch.load(args.resume, map_location="cpu")
    if "ema" in checkpoint:
        state = checkpoint["ema"]["module"]
        print("  Loaded EMA state")
    else:
        state = checkpoint["model"]
        print("  Loaded model state")

    cfg.model.load_state_dict(state)

    num_classes = cfg.yaml_cfg.get("num_classes", 80)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    model = Model().to(device)
    model.eval()
    print("Model loaded successfully")

    input_path = args.input
    os.makedirs(args.output_dir, exist_ok=True)

    start_time = time.time()

    if os.path.isdir(input_path):
        print(f"\nProcessing directory: {input_path}")
        image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        files = [f for f in os.listdir(input_path)
                 if os.path.splitext(f)[1].lower() in image_exts]
        files.sort()
        print(f"Found {len(files)} images")

        total_dets = 0
        for i, fname in enumerate(files):
            fpath = os.path.join(input_path, fname)
            dets = process_image(model, device, fpath, args.output_dir, args.threshold, num_classes)
            total_dets += dets
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{len(files)}")

        print(f"\nProcessed {len(files)} images, {total_dets} total detections")

    elif os.path.splitext(input_path)[-1].lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
        print(f"\nProcessing image: {input_path}")
        dets = process_image(model, device, input_path, args.output_dir, args.threshold, num_classes)
        print(f"Detections: {dets}")

    elif os.path.splitext(input_path)[-1].lower() in [".mp4", ".avi", ".mov", ".mkv"]:
        print(f"\nProcessing video: {input_path}")
        process_video(model, device, input_path, args.output_dir, args.threshold, num_classes)

    else:
        print(f"Unsupported file type: {input_path}")
        sys.exit(1)

    total_time = time.time() - start_time
    print(f"\nInference completed in {total_time:.2f}s")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D-FINE Prediction Test")

    parser.add_argument("-c", "--config", type=str, required=True,
                        help="Path to YAML config file")
    parser.add_argument("-r", "--resume", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("-i", "--input", type=str, required=True,
                        help="Input image, video, or directory")
    parser.add_argument("-o", "--output-dir", type=str, default="./test_results",
                        help="Output directory for results")
    parser.add_argument("-d", "--device", type=str, default=None,
                        help="Device (cuda:0, cpu)")
    parser.add_argument("--threshold", type=float, default=0.4,
                        help="Confidence threshold for filtering detections")

    args = parser.parse_args()
    main(args)
