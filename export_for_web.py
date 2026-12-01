# ===== Export trained models for the website =====
# Paste this into a new cell at the END of the Colab notebook (after the training cell).
# It relies on the notebook's globals: MODEL_DIR, build_model, collect, eval_tf, torch, os, json, random, Image.
#
# For every best_model_<id>.pt it:
#   1. exports an fp32 ONNX model
#   2. makes an int8 copy (~4x smaller, ~25 MB) calibrated on validation images
#   3. checks both on the test split so the website shows the deployed model's real recall
#   4. writes models.json, which index.html reads to fill the dropdown
# Output: <MODEL_DIR>/web/  -> copy *.int8.onnx and models.json into the repo's models/ folder.

!pip install -q onnx onnxruntime onnxscript
import numpy as np, onnx, onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
from onnxruntime.quantization.shape_inference import quant_pre_process

WEB_DIR = os.path.join(MODEL_DIR, "web")
os.makedirs(WEB_DIR, exist_ok=True)
N_CALIB = 200       # validation images used to calibrate int8 quantization
N_NEG_CHECK = 500   # random test images of other people, used to estimate the false-positive rate
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # must match `norm` in the notebook

def as_input(path):
    return eval_tf(Image.open(path).convert("RGB")).unsqueeze(0).numpy()

class CalibReader(CalibrationDataReader):
    def __init__(self, arrays, input_name):
        self.it = iter({input_name: a} for a in arrays)
    def get_next(self):
        return next(self.it, None)

def onnx_rates(path, pos_arrays, neg_arrays, threshold=0.5):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    def hit(a):
        logit = float(sess.run(None, {name: a})[0].ravel()[0])
        return 1 / (1 + np.exp(-logit)) > threshold
    recall = sum(map(hit, pos_arrays)) / max(len(pos_arrays), 1)
    fpr = sum(map(hit, neg_arrays)) / max(len(neg_arrays), 1)
    return recall, fpr

def export_target(tid):
    fp32 = os.path.join(WEB_DIR, f"{tid}.fp32.onnx")
    pre = os.path.join(WEB_DIR, f"{tid}.pre.onnx")
    int8 = os.path.join(WEB_DIR, f"{tid}.int8.onnx")

    # 1. fp32 export
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"best_model_{tid}.pt"), map_location="cpu"))
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)
    kwargs = dict(input_names=["input"], output_names=["logit"], opset_version=17)
    try:
        torch.onnx.export(model, dummy, fp32, dynamo=False, **kwargs)
    except TypeError:                     # older torch without the `dynamo` argument
        torch.onnx.export(model, dummy, fp32, **kwargs)
    onnx.save(onnx.load(fp32), fp32)      # pull any external weight file into the single .onnx
    if os.path.exists(fp32 + ".data"):
        os.remove(fp32 + ".data")
    input_name = onnx.load(fp32).graph.input[0].name

    # 2. int8 quantization, calibrated on a mix of target / other validation images
    rng = random.Random(0)
    va = collect(tid, "validate")
    pos_va = [p for p, l in va if l == 1][: N_CALIB // 2]
    neg_va = [p for p, l in va if l == 0]
    calib = pos_va + rng.sample(neg_va, min(len(neg_va), N_CALIB - len(pos_va)))
    quant_pre_process(fp32, pre)
    quantize_static(pre, int8, CalibReader([as_input(p) for p in calib], input_name),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    os.remove(pre)

    # 3. check on the test split: every target image + a random sample of others
    te = collect(tid, "test")
    pos = [as_input(p) for p, l in te if l == 1]
    neg_paths = [p for p, l in te if l == 0]
    neg = [as_input(p) for p in rng.sample(neg_paths, min(N_NEG_CHECK, len(neg_paths)))]
    r32, f32 = onnx_rates(fp32, pos, neg)
    r8, f8 = onnx_rates(int8, pos, neg)
    mb = lambda f: os.path.getsize(f) / 1e6
    print(f"{tid}: fp32 {mb(fp32):.0f} MB recall {r32:.3f} FPR {f32:.3f} | "
          f"int8 {mb(int8):.0f} MB recall {r8:.3f} FPR {f8:.3f}")
    if r32 - r8 > 0.03:
        print(f"  ! int8 lost more than 3 points of recall for {tid}; consider hosting the fp32 file instead")
    return {"id": tid, "file": f"models/{tid}.int8.onnx",
            "recall": f"{r8 * 100:.0f}%", "fpr": f"{f8 * 100:.1f}%"}

targets = [export_target(t) for t in AVAILABLE]
manifest = {"input_size": 224, "mean": MEAN, "std": STD, "threshold": 0.5, "targets": targets}
json.dump(manifest, open(os.path.join(WEB_DIR, "models.json"), "w"), indent=2)
print("\nDone. Copy these into the repo's models/ folder:")
for f in sorted(os.listdir(WEB_DIR)):
    if f.endswith(".int8.onnx") or f == "models.json":
        print("  ", f)
