from transformers import pipeline

REPO = "NYUAD-ComNets/NYUAD_AI-generated_images_detector"


def load_nyuad(device):
    pipe = pipeline("image-classification", model=REPO,
                    device=0 if str(device).startswith("cuda") else -1)
    labels = list(pipe.model.config.id2label.values())      # ['dalle', 'real', 'sd']
    real = [l for l in labels if l.lower() == "real"]
    if len(real) != 1:
        raise ValueError(f"Expected exactly one 'real' label, got {labels}")
    return pipe, real[0]


def nyuad_predict(model, img, device):
    """Returns the AI score for a PIL image: 1 - P(real), as used in the evaluation."""
    pipe, real_label = model
    res = pipe(img.convert("RGB"), top_k=None)
    return 1.0 - float(next(r["score"] for r in res if r["label"] == real_label))