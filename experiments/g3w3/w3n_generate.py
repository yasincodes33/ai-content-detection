"""Yeni T2: gerçek fotoğrafı Stable Diffusion 1.5'e yeniden ürettirir (görüntüden görüntüye). Dedektör çalıştırmaz.

Fotoğraf 512 × 512'ye küçültülüp kırpılır, gürültü eklenir ve model görüntüyü o gürültüden üretir. Güç, gürültü yolunun ne
kadarına gidildiğidir: %50 = 50 adımın 25'i; %0 = yalnız kodla ve geri çiz; %100 = neredeyse sıfırdan üretim. Gerçek kare
ile üretimler aynı boyutta ve aynı JPEG ayarıyla kaydedilir; fark yalnız üretimden gelir.

    python experiments/g3w3/w3n_generate.py pilot     # 8 fotoğraf
    python experiments/g3w3/w3n_generate.py full      # 300 fotoğraf; yarıda kalırsa sürer
Çıktı: <veri kökü>/T2_img2img/{R,F0,F30,F50,F70,F100}/<ad>.jpg, configs/splits/w3n_sample.csv
"""
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.g3w.paths import DATA  # noqa: E402
from src.features import transforms as T  # noqa: E402
from src.features.preprocess import read_rgb  # noqa: E402

SAMPLE = REPO / "configs/splits/w3n_sample.csv"
OUT = DATA / "T2_img2img"
MODEL = (DATA / "modeller/hf_hub/models--stable-diffusion-v1-5--stable-diffusion-v1-5/snapshots"
         / "451f4fe16113bff5a5d2269ed5ad43b0592e9a14")             # yalnız fp16 ağırlıkları indirildi (2,1 GB)
STRENGTHS = {"F0": 0, "F30": .3, "F50": .5, "F70": .7, "F100": 1}
SIZE, STEPS, GUIDANCE, SEED = 512, 50, 7.5, 42
PILOT, FULL = 8, 300
JPEG = dict(format="JPEG", quality=96, subsampling=0)


def choose_sample():
    """GenImage resmî testinin renkli, kısa kenarı en az 512 gerçekleri; sekiz klasörden eşit sayıda."""
    rows = pd.read_csv(REPO / "configs/splits/v2_g1.csv", low_memory=False)
    short, long = rows[["width", "height"]].min(axis=1), rows[["width", "height"]].max(axis=1)
    rows = rows[rows.split.eq("test_official") & rows.label.eq(0) & short.ge(SIZE) & long.le(1600)
                & ~rows.k6_gray_file.astype(bool) & ~rows.k6_cmyk_rgba.astype(bool)]
    rows = rows.drop_duplicates("md5").sample(frac=1, random_state=SEED)
    order = rows.groupby("generator").cumcount()                        # klasörler sırayla birer fotoğraf verir
    rows = rows.assign(order=order).sort_values(["order", "generator"]).head(PILOT + FULL)
    classes = pd.read_csv(REPO / "results/g3w3/w3c/imagenet_classes.csv").label
    prompt = "a photo of a " + classes.loc[rows.imagenet_class.astype(int)].str.replace("_", " ").to_numpy()
    return rows[["generator", "stem", "pool_path", "width", "height"]].assign(
        prompt=prompt, pilot=np.arange(len(rows)) < PILOT).reset_index(drop=True)


def load_pipeline():
    sys.modules["onnxruntime"] = None                                   # kullanılmıyor; torch ile aynı süreçte çöküyor
    import torch
    from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL, variant="fp16", torch_dtype=torch.float16, local_files_only=True,
        safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to("cuda")


def regenerate(pipe, real, prompt, strength, seed):
    """Fotoğrafı verilen güçte yeniden üretir; %0'da yalnız özetleyip geri çizer."""
    import torch
    generator = torch.Generator("cuda").manual_seed(seed)
    if strength:
        return pipe(prompt, image=real, strength=strength, num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=generator).images[0]
    with torch.no_grad():
        pixels = pipe.image_processor.preprocess(real).to("cuda", pipe.vae.dtype)
        return pipe.image_processor.postprocess(pipe.vae.decode(pipe.vae.encode(pixels).latent_dist.sample(generator)).sample)[0]


def save(image, path):
    """Yarım dosya kalmasın diye önce geçici adla yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    image.save(temporary, **JPEG)
    temporary.replace(path)


def main():
    if sys.argv[1:] not in (["pilot"], ["full"]):
        raise SystemExit("Kullanım: w3n_generate.py pilot | full")
    if not SAMPLE.exists():
        choose_sample().to_csv(SAMPLE, index=False, lineterminator="\n")
    sample = pd.read_csv(SAMPLE)
    rows = sample[sample.pilot.eq(sys.argv[1] == "pilot")]
    rows = rows[[not all((OUT / view / f"{stem}.jpg").exists() for view in ("R", *STRENGTHS)) for stem in rows.stem]]
    print(f"{len(rows)} fotoğraf üretilecek.", flush=True)
    if rows.empty:
        return
    import torch
    pipe, started = load_pipeline(), time.monotonic()
    for done, (index, row) in enumerate(rows.iterrows(), start=1):
        real = T.center_crop(T.resize_short(read_rgb(DATA / "GenImage" / row.pool_path), SIZE), SIZE)
        save(real, OUT / "R" / f"{row.stem}.jpg")
        for view, strength in STRENGTHS.items():
            path = OUT / view / f"{row.stem}.jpg"
            if not path.exists():
                save(regenerate(pipe, real, row.prompt, strength, SEED + int(index)), path)
        if done % 10 == 0 or done == len(rows):
            print(f"   {done} / {len(rows)} ({(time.monotonic() - started) / done:.1f} sn / fotoğraf)", flush=True)
    print(f"GPU tepe bellek: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
