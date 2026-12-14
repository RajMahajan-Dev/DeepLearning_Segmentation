import spaces

import glob
import json
import os

import cv2
import gradio as gr
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLOURS = {
    "defect_a": (255, 59, 48),
    "defect_b": (255, 170, 0),
    "defect_c": (0, 122, 255),
    "defect_d": (191, 90, 242),
}
IMG_H, IMG_W = 128, 800
IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class UpscaleWrapper(nn.Module):

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x):
        seg, cls = self.base(
            F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        )
        return F.avg_pool2d(seg, 2), cls

def make_segmenter():
    network = smp.Unet(
        "tu-efficientnet_b3",
        encoder_weights=None,
        in_channels=3,
        classes=4,
        aux_params=dict(classes=4, dropout=0.2),
    )
    return UpscaleWrapper(network).to(DEVICE)

class SimpleUNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.e1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
        )
        self.e2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        )
        self.b = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        )
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.d2 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        )
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.d1 = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
        )
        self.out = nn.Conv2d(16, 4, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.b(self.pool(x2))
        y2 = self.d2(torch.cat([self.up2(x3), x2], 1))
        y1 = self.d1(torch.cat([self.up1(y2), x1], 1))
        return self.out(y1)

def peak_component(prob, floor=0.05):
    peak = prob.max()
    binary = (prob > max(0.5 * peak, floor)).astype(np.uint8)
    _, labels, _, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    row, col = np.unravel_index(prob.argmax(), prob.shape)
    label = labels[row, col]
    return (labels == label) if label > 0 else None

def apply_thresholds(prob, cls_prob, setting):
    mask = np.zeros(prob.shape, dtype=np.uint8)
    if cls_prob >= setting["cls_thr"]:
        binary = (prob > setting["tau"]).astype(np.uint8)
        if binary.any():
            _, labels, stats, _ = cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )
            keep = stats[:, cv2.CC_STAT_AREA] >= setting["min_area"]
            keep[0] = False
            mask = keep[labels].astype(np.uint8)
    if mask.sum() == 0 and setting["fb_thr"] is not None and cls_prob >= setting["fb_thr"]:
        component = peak_component(prob)
        if component is not None:
            mask = component.astype(np.uint8)
    return mask

def load_params():
    if os.path.exists("params_v2.json"):
        with open("params_v2.json") as handle:
            return json.load(handle)
    return {
        "defect_a": {"tau": 0.3, "min_area": 100, "cls_thr": 0.02, "fb_thr": 0.2},
        "defect_b": {"tau": 0.1, "min_area": 0, "cls_thr": 0.0, "fb_thr": None},
        "defect_c": {"tau": 0.4, "min_area": 50, "cls_thr": 0.2, "fb_thr": None},
        "defect_d": {"tau": 0.2, "min_area": 30, "cls_thr": 0.05, "fb_thr": None},
    }

PARAMS = load_params()

def load_pretrained_models():
    models, loaded = [], []
    for path in sorted(glob.glob("v2_fold*.pt")):
        try:
            model = make_segmenter()
            model.load_state_dict(torch.load(path, map_location="cpu"))
            model.eval()
            models.append(model)
            loaded.append(path)
        except Exception as error:
            print(f"Could not load {path}: {error}")
    return models, loaded

def load_scratch_model():
    if not os.path.exists("scratch_unet3_best.pt"):
        return None
    try:
        model = SimpleUNet().to(DEVICE)
        model.load_state_dict(
            torch.load("scratch_unet3_best.pt", map_location="cpu")
        )
        model.eval()
        return model
    except Exception as error:
        print(f"Could not load scratch model: {error}")
        return None

PRETRAINED_MODELS, LOADED_FOLDS = load_pretrained_models()
SCRATCH_MODEL = load_scratch_model()

@torch.no_grad()
def predict_pretrained(batch):
    seg_sum, cls_sum = 0, 0
    for model in PRETRAINED_MODELS:
        seg_a, cls_a = model(batch)
        seg_b, cls_b = model(torch.flip(batch, [3]))
        seg = (torch.sigmoid(seg_a.float())
               + torch.flip(torch.sigmoid(seg_b.float()), [3])) / 2
        cls = (torch.sigmoid(cls_a.float()) + torch.sigmoid(cls_b.float())) / 2
        seg_sum = seg_sum + seg / len(PRETRAINED_MODELS)
        cls_sum = cls_sum + cls / len(PRETRAINED_MODELS)
    return seg_sum[0].cpu().numpy(), cls_sum[0].cpu().numpy()

@torch.no_grad()
def predict_scratch(batch):
    seg = torch.sigmoid(SCRATCH_MODEL(batch).float())
    seg_flip = torch.sigmoid(SCRATCH_MODEL(torch.flip(batch, [3])).float())
    seg = (seg + torch.flip(seg_flip, [3])) / 2
    return seg[0].cpu().numpy()

def render(image_rgb, masks):
    overlay = image_rgb.copy()
    for name in DEFECTS:
        colour = np.array(COLOURS[name], dtype=np.float32)
        mask = masks[name].astype(bool)
        if mask.any():
            overlay[mask] = (0.25 * overlay[mask] + 0.75 * colour).astype(np.uint8)
            contours, _ = cv2.findContours(
                masks[name], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, COLOURS[name], 1)
    return Image.fromarray(overlay)

@spaces.GPU(duration=60)
def run(image, model_choice):
    if image is None:
        return None, "Upload a surface image to run the model."
    if not PRETRAINED_MODELS and SCRATCH_MODEL is None:
        return None, (
            "Model weights are not uploaded yet. "
            "Add `v2_fold0.pt` to this Space and restart it."
        )

    resized = image.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
    image_rgb = np.asarray(resized)
    use_scratch = model_choice.startswith("Scratch") and SCRATCH_MODEL is not None

    if use_scratch:
        array = image_rgb.astype(np.float32) / 255.0
        batch = torch.from_numpy(
            np.ascontiguousarray(array.transpose(2, 0, 1))[None]
        ).to(DEVICE)
        probs = predict_scratch(batch)
        cls_probs = np.ones(len(DEFECTS), dtype=np.float32)
    else:
        array = image_rgb.astype(np.float32) / 255.0
        array = ((array - IMG_MEAN) / IMG_STD).astype(np.float32)
        batch = torch.from_numpy(
            np.ascontiguousarray(array.transpose(2, 0, 1))[None]
        ).to(DEVICE)
        probs, cls_probs = predict_pretrained(batch)

    masks, rows, detected = {}, [], []
    for index, name in enumerate(DEFECTS):
        setting = dict(PARAMS[name])
        if use_scratch:
            setting["fb_thr"] = None
        mask = apply_thresholds(probs[index], float(cls_probs[index]), setting)
        masks[name] = mask
        pixels = int(mask.sum())
        found = pixels > 0
        if found:
            detected.append(name)
        rows.append(
            f"| {name} | {'**Detected**' if found else 'Not detected'} "
            f"| {float(cls_probs[index]):.3f} | {pixels} "
            f"| {100.0 * pixels / mask.size:.2f}% |"
        )

    overlay = render(image_rgb, masks)
    verdict = (
        "Defects found: " + ", ".join(detected)
        if detected else "Clean surface, no defect passed its tuned threshold."
    )
    table = (
        f"### {verdict}\n\n"
        "| Defect | Verdict | Classifier prob. | Mask pixels | Coverage |\n"
        "|---|---|---|---|---|\n" + "\n".join(rows)
    )
    return overlay, table

STATUS = (
    "Loaded weights: "
    + (", ".join(LOADED_FOLDS) if LOADED_FOLDS else "none yet")
    + (" + scratch_unet3_best.pt" if SCRATCH_MODEL is not None else "")
)

CHOICES = ["Pretrained EfficientNet-B3 U-Net"]
if SCRATCH_MODEL is not None:
    CHOICES.append("Scratch SimpleUNet (baseline)")

with gr.Blocks(title="Surface Anomaly Segmentation") as demo:
    gr.Markdown(
        "# Surface Anomaly Segmentation\n"
        "Upload an industrial surface image. The model segments four defect "
        "types (`defect_a` to `defect_d`) and paints each one in its own "
        "colour: red is defect_a, orange is defect_b, blue is defect_c, "
        "purple is defect_d. Images are resized to 128x800, the size the "
        "model was trained on.\n\n"
        "Model: EfficientNet-B3 U-Net with a classifier head and a 2x "
        "upscale wrapper, flip test-time augmentation, per-defect thresholds "
        "tuned on out-of-fold predictions. Kaggle leaderboard score 0.69, "
        "out-of-fold official score 0.7516. "
        "Code: [github.com/RajMahajan-Dev/DeepLearning_Segmentation]"
        "(https://github.com/RajMahajan-Dev/DeepLearning_Segmentation)\n\n"
        f"_{STATUS}_"
    )
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Surface image")
            model_choice = gr.Radio(
                choices=CHOICES, value=CHOICES[0], label="Model",
                visible=len(CHOICES) > 1,
            )
            run_button = gr.Button("Detect defects", variant="primary")
        with gr.Column():
            overlay_image = gr.Image(type="pil", label="Defects painted on image")
            result_table = gr.Markdown()
    run_button.click(
        run,
        inputs=[input_image, model_choice],
        outputs=[overlay_image, result_table],
    )
    example_files = sorted(
        path for path in glob.glob("*.jpg") + glob.glob("*.png")
        if not os.path.basename(path).startswith(("input_", "output_"))
    )
    preferred = ["07ZFJM4GTO.jpg", "01FU5RJWWL.jpg", "01AOH74AT9.jpg"]
    example_files.sort(
        key=lambda path: preferred.index(path) if path in preferred else len(preferred)
    )
    if example_files:
        gr.Examples(
            examples=[[path] for path in example_files],
            inputs=[input_image],
            outputs=[overlay_image, result_table],
            fn=lambda image: run(image, CHOICES[0]),
            cache_examples=False,
            run_on_click=True,
            label="Try an example, detection runs on click",
        )
    threshold_rows = []
    for name in DEFECTS:
        setting = PARAMS[name]
        fallback = setting["fb_thr"] if setting["fb_thr"] is not None else "-"
        threshold_rows.append(
            f"| {name} | {setting['tau']} | {setting['min_area']} "
            f"| {setting['cls_thr']} | {fallback} |"
        )
    gr.Markdown(
        "## Parameters used\n\n"
        "| Setting | Value |\n"
        "|---|---|\n"
        "| Architecture | U-Net with EfficientNet-B3 encoder (ImageNet pretrained), classifier head, 2x upscale wrapper |\n"
        "| Input size | 128x800, ImageNet mean/std normalisation |\n"
        "| Loss | BCE + Dice + 0.5 x classifier BCE |\n"
        "| Optimizer | AdamW, learning rate 3e-4, weight decay 1e-4, cosine schedule |\n"
        "| Training | 20 epochs, batch size 8, mixed precision, EMA 0.998 |\n"
        "| Validation | 5-fold stratified cross-validation by defect combination, seed 42 |\n"
        "| Augmentation | Horizontal flip, brightness/contrast jitter, weighted sampling for class imbalance |\n"
        "| Inference | Flip test-time augmentation, per-defect tuned thresholds below |\n\n"
        "Per-defect thresholds tuned on out-of-fold predictions:\n\n"
        "| Defect | Probability threshold (tau) | Minimum component area | Classifier gate | Fallback gate |\n"
        "|---|---|---|---|---|\n"
        + "\n".join(threshold_rows)
    )
    showcase_pairs = []
    for number in range(1, 4):
        pair = (f"input_{number}.jpg", f"output_{number}.jpg")
        if os.path.exists(pair[0]) and os.path.exists(pair[1]):
            showcase_pairs.append(pair)
    if showcase_pairs:
        gr.Markdown(
            "## Sample results\n"
            "Input surface image and the defects the model painted on it."
        )
        for input_path, output_path in showcase_pairs:
            with gr.Row():
                gr.Image(value=input_path, label="Input", interactive=False)
                gr.Image(value=output_path, label="Model output", interactive=False)

if __name__ == "__main__":
    demo.launch()
