"""
Segmentation Test / Evaluation Script
Runs inference on dataset, evaluates metrics and saves predictions
"""

import argparse
import os
import sys

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch import nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import cv2
from tqdm import tqdm

from dataset_contract import (
    CLASS_NAMES as class_names,
    COLOR_PALETTE as color_palette,
    N_CLASSES as n_classes,
    VALUE_MAP as value_map,
    convert_mask,
    discover_paired_files,
    mask_to_color,
    resolve_dataset_paths,
)
from verify_dataset import (
    DatasetVerificationError,
    add_dataset_cli_args,
    parse_script_args,
    run_preflight_gate,
)


# =========================================================
# LABELING FUNCTION
# =========================================================

def draw_labels(image, mask):

    overlay = image.copy()

    for class_id in range(1, n_classes):

        class_mask = (mask == class_id).astype(np.uint8)

        contours,_ = cv2.findContours(
            class_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:

            area = cv2.contourArea(cnt)

            if area < 800:
                continue

            x,y,w,h = cv2.boundingRect(cnt)

            label = class_names[class_id]

            cv2.rectangle(
                overlay,
                (x,y),
                (x+w,y+h),
                (255,255,255),
                1
            )

            (tw,th),_ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                1
            )

            cv2.rectangle(
                overlay,
                (x,y-th-4),
                (x+tw+4,y),
                (0,0,0),
                -1
            )

            cv2.putText(
                overlay,
                label,
                (x+2,y-2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255,255,255),
                1,
                cv2.LINE_AA
            )

    return overlay


# =========================================================
# DASHBOARD VISUALIZATION
# =========================================================

def build_dashboard(camera, segmentation, perception):

    h,w,_ = camera.shape

    dashboard = np.zeros((h, w*3, 3), dtype=np.uint8)

    dashboard[:,0:w] = camera
    dashboard[:,w:w*2] = segmentation
    dashboard[:,w*2:w*3] = perception

    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(dashboard,"Camera",(20,40),font,1,(255,255,255),2)
    cv2.putText(dashboard,"Segmentation",(w+20,40),font,1,(255,255,255),2)
    cv2.putText(dashboard,"Terrain Perception",(w*2+20,40),font,1,(255,255,255),2)

    return dashboard


# =========================================================
# DATASET
# =========================================================

class MaskDataset(Dataset):

    def __init__(self,data_dir,transform=None,mask_transform=None):

        self.image_dir = os.path.join(data_dir,"Color_Images")
        self.mask_dir = os.path.join(data_dir,"Segmentation")

        self.transform = transform
        self.mask_transform = mask_transform

        self.ids = discover_paired_files(data_dir)
        self.data_ids = self.ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,idx):

        name = self.ids[idx]

        img_path = os.path.join(self.image_dir,name)
        mask_path = os.path.join(self.mask_dir,name)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        mask = convert_mask(mask)

        if self.transform:
            image = self.transform(image)

        if self.mask_transform:
            mask = self.mask_transform(mask)*255

        return image,mask,name


# =========================================================
# MODEL
# =========================================================

class SegmentationHeadConvNeXt(nn.Module):

    def __init__(self,in_channels,out_channels,tokenW,tokenH):

        super().__init__()

        self.H = tokenH
        self.W = tokenW

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels,128,7,padding=3),
            nn.GELU()
        )

        self.block = nn.Sequential(
            nn.Conv2d(128,128,7,padding=3,groups=128),
            nn.GELU(),
            nn.Conv2d(128,128,1),
            nn.GELU()
        )

        self.classifier = nn.Conv2d(128,out_channels,1)

    def forward(self,x):

        B,N,C = x.shape

        x = x.reshape(B,self.H,self.W,C).permute(0,3,1,2)

        x = self.stem(x)
        x = self.block(x)

        return self.classifier(x)


# =========================================================
# METRICS
# =========================================================

def compute_iou(pred,target):

    pred = torch.argmax(pred,dim=1)
    pred = pred.view(-1)
    target = target.view(-1)

    ious = []

    for c in range(n_classes):

        p = pred==c
        t = target==c

        intersection = (p & t).sum().float()
        union = (p | t).sum().float()

        if union==0:
            ious.append(float("nan"))
        else:
            ious.append((intersection/union).cpu().numpy())

    return np.nanmean(ious),ious


def compute_pixel_accuracy(pred,target):

    pred = torch.argmax(pred,dim=1)

    return (pred==target).float().mean().cpu().numpy()


# =========================================================
# MAIN
# =========================================================

def main(argv=None):

    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(
        description="Segmentation Test / Evaluation Script"
    )
    add_dataset_cli_args(parser)
    parser.add_argument(
        "--model-path",
        type=str,
        default=os.path.join(script_dir, "segmentation_head.pth"),
        help="Path to trained segmentation head checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(script_dir, "predictions"),
        help="Directory to save predicted masks and overlays.",
    )
    args = parse_script_args(parser, argv=argv)

    dataset_paths = resolve_dataset_paths(dataset_root=args.dataset_root)
    run_preflight_gate(
        required_splits=("test",),
        dataset_root=dataset_paths["root"],
        allow_custom_counts=args.allow_custom_counts,
        manifest_path=args.manifest_path,
        check_binaries=args.check_binaries,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:",device)

    model_path = args.model_path
    data_dir = str(dataset_paths["test"])
    output_dir = args.output_dir

    masks_dir = os.path.join(output_dir,"masks")
    masks_color_dir = os.path.join(output_dir,"masks_color")
    overlay_dir = os.path.join(output_dir,"overlay")

    os.makedirs(masks_dir,exist_ok=True)
    os.makedirs(masks_color_dir,exist_ok=True)
    os.makedirs(overlay_dir,exist_ok=True)

    w = int(((960/2)//14)*14)
    h = int(((540/2)//14)*14)

    transform = transforms.Compose([
        transforms.Resize((h,w)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    mask_transform = transforms.Compose([
        transforms.Resize((h,w),interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor()
    ])

    dataset = MaskDataset(data_dir,transform,mask_transform)
    loader = DataLoader(dataset,batch_size=2,shuffle=False)

    print("Dataset size:",len(dataset))

    print("Loading DINOv2")

    backbone = torch.hub.load("facebookresearch/dinov2","dinov2_vits14")

    backbone.eval()
    backbone.to(device)

    dummy = torch.randn(1,3,h,w).to(device)

    with torch.no_grad():
        tokens = backbone.forward_features(dummy)["x_norm_patchtokens"]

    embed_dim = tokens.shape[2]

    model = SegmentationHeadConvNeXt(embed_dim,n_classes,w//14,h//14).to(device)

    model.load_state_dict(torch.load(model_path,map_location=device))

    model.eval()

    print("Model loaded")

    ious = []
    accs = []

    with torch.no_grad():

        pbar = tqdm(loader)

        for imgs,masks,names in pbar:

            imgs = imgs.to(device)
            masks = masks.to(device)

            tokens = backbone.forward_features(imgs)["x_norm_patchtokens"]

            logits = model(tokens)

            logits = F.interpolate(
                logits,
                size=imgs.shape[2:],
                mode="bilinear",
                align_corners=False
            )

            masks_gt = masks.squeeze(1).long()

            iou,_ = compute_iou(logits,masks_gt)
            acc = compute_pixel_accuracy(logits,masks_gt)

            ious.append(iou)
            accs.append(acc)

            preds = torch.argmax(logits,1)

            for i in range(imgs.shape[0]):

                name = names[i]
                base = os.path.splitext(name)[0]

                pred_mask = preds[i].cpu().numpy().astype(np.uint8)

                Image.fromarray(pred_mask).save(
                    os.path.join(masks_dir,f"{base}.png")
                )

                color_mask = mask_to_color(pred_mask)

                cv2.imwrite(
                    os.path.join(masks_color_dir,f"{base}.png"),
                    cv2.cvtColor(color_mask,cv2.COLOR_RGB2BGR)
                )

                img = imgs[i].cpu().numpy()

                mean = np.array([0.485,0.456,0.406])
                std = np.array([0.229,0.224,0.225])

                img = np.moveaxis(img,0,-1)
                img = img*std+mean
                img = np.clip(img,0,1)
                img = (img*255).astype(np.uint8)

                overlay = cv2.addWeighted(img,0.45,color_mask,0.65,0)
                overlay = draw_labels(overlay,pred_mask)

                dashboard = build_dashboard(img,color_mask,overlay)

                cv2.imwrite(
                    os.path.join(overlay_dir,f"{base}.png"),
                    cv2.cvtColor(dashboard,cv2.COLOR_RGB2BGR)
                )

    print("\nEvaluation Results")
    print("Mean IoU:",np.nanmean(ious))
    print("Mean Accuracy:",np.mean(accs))

    print("\nOutputs saved in predictions/")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except DatasetVerificationError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)