import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

MODEL_PATH = "best_efficientnet_b0_brain_tumor.pth"
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_NAMES))
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, checkpoint

model, checkpoint = load_model()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def predict(image):
    if image is None:
        return {}, "Please upload an MRI image first."
    image = image.convert("RGB")
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
    scores = {name: float(score) for name, score in zip(CLASS_NAMES, probabilities)}
    predicted = max(scores, key=scores.get)
    confidence = scores[predicted] * 100
    readable = {
        "glioma": "Glioma",
        "meningioma": "Meningioma",
        "notumor": "No Tumor",
        "pituitary": "Pituitary"
    }[predicted]
    message = (
        f"Model prediction: {readable}\n"
        f"Model confidence: {confidence:.2f}%\n\n"
        "This is an educational AI demonstration, not a medical diagnosis. "
        "Do not use this result to make healthcare decisions. Please consult a qualified radiologist/doctor."
    )
    return scores, message

with gr.Blocks(title="Brain Tumor MRI Detection") as demo:
    gr.Markdown(
        "# Brain Tumor MRI Detection\n"
        "### EfficientNet-B0 | Four-class image classification\n"
        "Upload an MRI image to view the model's predicted class and confidence."
    )
    with gr.Row():
        image_input = gr.Image(type="pil", label="Upload MRI image")
        with gr.Column():
            result = gr.Label(num_top_classes=4, label="Class probabilities")
            details = gr.Textbox(label="Prediction summary", lines=5)
    submit = gr.Button("Analyse MRI", variant="primary")
    submit.click(predict, inputs=image_input, outputs=[result, details])
    gr.Markdown(
        "**Disclaimer:** Research/educational prototype only. It is not clinically validated "
        "and must not be used for diagnosis, treatment, or medical decisions."
    )

if __name__ == "__main__":
    demo.launch()
