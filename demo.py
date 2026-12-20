import argparse, json
from pathlib import Path
import torch, torch.nn as nn
from torchvision import models, transforms as T
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
CFG = json.load(open(ROOT / "demo_config.json"))
CLASSES = CFG["classes"]
tfm = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                 T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load(ROOT / CFG["weights"], map_location="cpu"))
model.eval()

@torch.no_grad()
def predict(img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    p = torch.softmax(model(tfm(img).unsqueeze(0)) / CFG["T"], 1)[0]
    conf, k = p.max(0)
    top3 = {CLASSES[i]: float(p[i]) for i in p.argsort(descending=True)[:3]}
    label = CLASSES[k] if conf >= CFG["threshold"] else "не уверен"
    return label, float(conf), top3

def gradio_fn(img):
    label, conf, top3 = predict(img)
    return f"{label} (confidence {conf:.2f}, порог {CFG['threshold']:.2f})", top3

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*", help="пути к фото; без аргументов запускается Gradio")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    if a.images:
        for f in a.images:
            label, conf, top3 = predict(Image.open(f))
            print(f"{f}: {label} (confidence {conf:.2f}) top3={ {k: round(v, 2) for k, v in top3.items()} }")
    else:
        import gradio as gr
        gr.Interface(gradio_fn, gr.Image(type="pil"), [gr.Textbox(label="ответ"), gr.Label(num_top_classes=3)],
                     title="Распознавание сладостей по упаковке",
                     description="Порог отказа подобран на validation. На телефонных фото он не гарантирует точность: см. отчёт.").launch(share=a.share)
