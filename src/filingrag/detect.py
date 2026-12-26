"""Find tables and figures on a page with a detection transformer (DETR)."""

import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from .boxes import suppress
from .config import settings


def load_detr(name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForObjectDetection.from_pretrained(name).to(device).eval()
    return AutoImageProcessor.from_pretrained(name), model


@torch.inference_mode()
def run_detr(processor, model, image, size, threshold):
    """Detections as dicts with label, score and box in image pixels."""
    inputs = processor(images=image, size=size, return_tensors="pt").to(model.device)
    outputs = model(**inputs)
    result = processor.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=[image.size[::-1]]
    )[0]
    return [
        {"label": model.config.id2label[int(label)], "score": float(score), "box": box.tolist()}
        for label, score, box in zip(result["labels"], result["scores"], result["boxes"])
    ]


class LayoutDetector:
    """Deformable DETR trained on DocLayNet; its Table and Picture classes are used."""

    KINDS = {"Table": "table", "Picture": "figure"}

    def __init__(self, name=None, threshold=0.5, short_edge=600):
        self.processor, self.model = load_detr(name or settings.layout_model)
        self.threshold = threshold
        # 600 px runs about twice as fast on a CPU as the model's default of 800 px
        self.size = {"shortest_edge": short_edge, "longest_edge": short_edge * 5 // 3}

    def __call__(self, image):
        dets = run_detr(self.processor, self.model, image, self.size, self.threshold)
        dets = [{**d, "kind": self.KINDS[d["label"]]} for d in dets if d["label"] in self.KINDS]
        return suppress(dets)
