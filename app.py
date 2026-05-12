import os
import io
import base64
import numpy as np
from PIL import Image

import torch
from torch import nn
from torchvision import transforms, models

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH  = "/home/yami/Desktop/ChestXray-Project/models/best_model_v2.pth"
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

def load_model():
    model = models.resnet50(weights=None)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer3.parameters():
        param.requires_grad = True
    for param in model.layer4.parameters():
        param.requires_grad = True
    model.fc = nn.Sequential(
        nn.Linear(2048, 512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, 2)
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()
print(f"✅ Model loaded on {DEVICE}")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def predict(image_pil):
    img_tensor = transform(image_pil).unsqueeze(0).to(DEVICE)

    for param in model.parameters():
        param.requires_grad = True
    model.eval()

    with torch.enable_grad():
        output = model(img_tensor)
        prob   = torch.softmax(output, dim=1)
        pred   = torch.argmax(prob, dim=1).item()
        conf   = prob[0][pred].item()

        target_layer  = model.layer4[-1]
        cam           = GradCAM(model=model, target_layers=[target_layer])
        targets       = [ClassifierOutputTarget(pred)]
        grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0]

    img_np = np.array(image_pil.resize((224, 224))).astype(np.float32) / 255.0
    if img_np.ndim == 2:
        img_np = np.stack([img_np]*3, axis=-1)
    img_np = np.clip(img_np, 0, 1)

    visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

    orig_buf = io.BytesIO()
    image_pil.resize((224, 224)).save(orig_buf, format='JPEG', quality=90)
    orig_b64 = base64.b64encode(orig_buf.getvalue()).decode()

    cam_buf = io.BytesIO()
    Image.fromarray(visualization).save(cam_buf, format='JPEG', quality=90)
    cam_b64 = base64.b64encode(cam_buf.getvalue()).decode()

    return {
        "prediction":  CLASS_NAMES[pred],
        "confidence":  round(conf * 100, 2),
        "normal_prob": round(prob[0][0].item() * 100, 2),
        "pneumo_prob": round(prob[0][1].item() * 100, 2),
        "original":    orig_b64,
        "gradcam":     cam_b64,
        "device":      DEVICE.upper(),
    }

@app.route("/")
def index():
    return render_template("index.html", device=DEVICE.upper())

@app.route("/predict", methods=["POST"])
def predict_route():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    try:
        image  = Image.open(file.stream).convert("RGB")
        result = predict(image)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=7860)