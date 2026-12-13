"""YZ görüntüsü fotoğrafa mı, çizime mi benziyor? CLIP ile sıfır atış (§8.38; yalnız rapor, seçimde kullanılmaz).

    python -I experiments/g3w/photo_likeness.py embed            # Reddit geliştirme görüntülerinin CLIP gömmesi
    python -I experiments/g3w/photo_likeness.py score reddit_dev reddit_train modern_train phone_train
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.g3w.paths import FEATURES, RESULTS  # noqa: E402

PHOTO = ("a photo", "a realistic photograph", "a candid photo taken with a phone", "a portrait photograph",
         "a landscape photograph")
OTHER = ("a digital painting", "an anime illustration", "a cartoon", "a 3D render", "a drawing", "a fantasy artwork",
         "a poster with text", "a screenshot", "a comic book page", "an abstract artwork")
TEMPERATURE = 100.


def embed():
    import torch
    from experiments.g3w.extract_features import iter_images
    from src.features.backbones import Backbone
    from src.features.transforms import rc256
    import io
    from PIL import Image
    rows = pd.read_csv(RESULTS / "reddit_dev.csv")
    clip, Z, batch, index = Backbone("clip_l14"), np.zeros((len(rows), 768), np.float16), [], []

    def run():
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to("cuda").float()
        x = torch.nn.functional.interpolate(x, 224, mode="bicubic", antialias=True).clamp(0, 255).byte()
        Z[index] = clip.safe_call(x)["proj"].cpu().numpy()
        batch.clear()
        index.clear()

    for i, data, _ in iter_images("reddit_dev", rows, np.zeros(len(rows), bool)):
        with Image.open(io.BytesIO(data)) as im:
            batch.append(np.asarray(rc256(im.convert("RGB"))))
        index.append(i)
        if len(batch) == 32:
            run()
    if batch:
        run()
    np.save(FEATURES / "reddit_dev_clip.npy", Z)


def photo_probability(Z):
    import torch
    from src.config import load_config
    from transformers import CLIPModel, CLIPTokenizer
    cache = str(load_config()["paths"]["hf_cache"])
    name = "openai/clip-vit-large-patch14"
    model = CLIPModel.from_pretrained(name, cache_dir=cache, local_files_only=True).eval()
    tokens = CLIPTokenizer.from_pretrained(name, cache_dir=cache, local_files_only=True)(
        list(PHOTO + OTHER), return_tensors="pt", padding=True)
    with torch.inference_mode():
        text = model.text_projection(model.text_model(**tokens).pooler_output).numpy()
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    Z = Z.astype(np.float32)
    logits = TEMPERATURE * (Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-6)) @ text.T
    p = np.exp(logits - logits.max(1, keepdims=True))
    return (p / p.sum(1, keepdims=True))[:, :len(PHOTO)].sum(1)


def score(names):
    for name in names:
        rows = pd.read_csv(RESULTS / f"{name}.csv")
        rows["photo"] = photo_probability(np.load(FEATURES / f"{name}_clip.npy"))
        rows[["key", "photo"]].to_csv(FEATURES / f"{name}_photo.csv", index=False)
        share = rows.assign(is_photo=rows.photo >= .5).groupby(["source", "y"]).is_photo.agg(["mean", "size"])
        print(name, share.round(3).to_string(), sep="\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    embed() if sys.argv[1] == "embed" else score(sys.argv[2:])
