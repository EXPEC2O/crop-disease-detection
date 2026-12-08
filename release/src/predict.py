import sys, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
policy = json.load(open(ROOT / "model" / "policy.json"))
classes = policy["classes"]
sess = ort.InferenceSession(str(ROOT / "model" / "crop_classifier_single.onnx"))

def sharpness(im):  # variance of the Laplacian, measured on the 224x224 image
    g = np.asarray(im.convert("L"), dtype=np.float32)
    l = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return l.var()

def predict(path):
    # same preprocessing as training: whole image squashed to 224x224, no cropping
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im = im.resize((224, 224), Image.Resampling.BILINEAR)
    if sharpness(im) < policy["min_sharpness"]:
        return "RETAKE", "Photo is too blurry. Hold the phone steady, get close to one leaf, and retake it in good light."
    a = (np.asarray(im, dtype=np.float32) / 255).transpose(2, 0, 1)[None]
    probs = sess.run(None, {"image": a})[0][0]
    k = int(probs.argmax()); conf = float(probs[k]); label = classes[k]
    if label not in policy["supported"] or conf < policy["min_confidence"]:
        return "UNSURE", "Can't tell reliably from this photo. Please show the plant to an agricultural extension officer."
    crop, cls = label.split("/")
    return "ANSWER", f"{crop}: {cls.replace('_', ' ')} ({conf:.0%} confident). Screening aid only, not a confirmed diagnosis."

for p in sys.argv[1:]:
    status, msg = predict(p)
    print(f"{Path(p).name}: [{status}] {msg}")
