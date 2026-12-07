import json
from pathlib import Path
from urllib import error, request

import onnxruntime as ort
from PIL import Image

from lambda_function import predict_image_url, prepare_image

SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
LAMBDA_URL = "http://localhost:9000/2015-03-31/functions/function/invocations"

# Q1 & Q2: Inspect ONNX graph metadata
session = ort.InferenceSession("hair_classifier_v1.onnx", providers=["CPUExecutionProvider"])
inp = session.get_inputs()[0]
out = session.get_outputs()[0]
print(f"Q1 Output name: {out.name}")
print(f"Q2 Input shape: {inp.shape} -> Target size: {inp.shape[2]}x{inp.shape[3]}")

# Q3: First pixel, R channel after ImageNet normalization
img = Image.open("sample.jpeg").convert("RGB")
tensor = prepare_image(img)
print(f"Q3 First normalized R value (3 dp): {tensor[0, 0, 0, 0]:.3f}")

# Q4: Local ONNX inference via lambda_function
result = predict_image_url(SAMPLE_URL)
print(f"Q4 Local inference probability (3 dp): {result['straight_probability']:.3f}")

# Q5: Base image declared in Dockerfile
base_image = None
for raw_line in Path("Dockerfile").read_text().splitlines():
    line = raw_line.strip()
    if line.upper().startswith("FROM "):
        tokens = [tok for tok in line.split()[1:] if not tok.startswith("--")]
        base_image = tokens[0].split("@")[0]
        break
print(f"Q5 Lambda base image: {base_image}")

# Q6: Query the local Lambda container if it is running
req = request.Request(
    LAMBDA_URL,
    data=json.dumps({"image_url": SAMPLE_URL}).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with request.urlopen(req, timeout=30) as resp:
        outer = json.loads(resp.read().decode("utf-8"))
    body = json.loads(outer["body"]) if isinstance(outer.get("body"), str) else outer
    print(f"Q6 Container inference probability (3 dp): {body['straight_probability']:.3f}")
except error.URLError:
    print("Q6 Container not running (start Docker on port 9000 to verify live)")
