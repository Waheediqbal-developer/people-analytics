"""Export YOLO26n as a small, person-only ONNX model for the browser.

1. Export YOLO26n (COCO-pretrained) at 384x640, the shape of a 16:9 CCTV frame.
2. Keep only the box and the 'person' score: output [1, 5, 5040] instead of [1, 84, 5040].
3. Store large weights as float16 with a Cast back to float32 at load time. The file
   halves in size while every computation stays float32, so results match the original.

Usage: python scripts/export_model.py   (writes models/people-yolo26n.onnx)
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1] / "models"
IMG_H, IMG_W = 384, 640


def export_fp32() -> Path:
    from ultralytics import YOLO
    return Path(YOLO(str(ROOT / "yolo26n.pt")).export(format="onnx", imgsz=(IMG_H, IMG_W), opset=17, simplify=True))


def person_only(m: onnx.ModelProto) -> None:
    g = m.graph
    out = g.output[0].name
    for name, val in [("p_start", [0]), ("p_end", [5]), ("p_axes", [1])]:
        g.initializer.append(helper.make_tensor(name, TensorProto.INT64, [1], val))
    g.node.append(helper.make_node("Slice", [out, "p_start", "p_end", "p_axes"], ["person"]))
    n = g.output[0].type.tensor_type.shape.dim[2].dim_value
    del g.output[:]
    g.output.append(helper.make_tensor_value_info("person", TensorProto.FLOAT, [1, 5, n]))


def fp16_weights(m: onnx.ModelProto, min_size: int = 256) -> None:
    g = m.graph
    casts = []
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_size:
            continue
        half = numpy_helper.from_array(arr.astype(np.float16), init.name + "_fp16")
        g.initializer.remove(init)
        g.initializer.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT))
    for c in reversed(casts):
        g.node.insert(0, c)


if __name__ == "__main__":
    src = export_fp32()
    m = onnx.load(str(src))
    person_only(m)
    fp16_weights(m)
    onnx.checker.check_model(m)
    dst = ROOT / "people-yolo26n.onnx"
    onnx.save(m, str(dst))
    print(f"saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
