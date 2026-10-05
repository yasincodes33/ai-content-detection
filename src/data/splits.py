"""Kalıcı fit/dev bölümü: GenImage train'inden, ImageNet sınıfına göre tabakalı.

- Her jeneratörde gerçek ve sahte sayısı her ImageNet sınıfında eşittir (içerik dengesi).
- fit ve dev çakışmaz; ikisi de GenImage train'inden gelir. GenImage val yalnızca testtir.
- Seçilen dosyalar havuzdan ayrı bir klasöre byte byte kopyalanır; havuza dokunulmaz.
- Manifest (CSV) hangi dosyanın hangi bölümde olduğunu sabitler; G1–G3 eğitiminde dev dışlanır.
"""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, generators, family_of
from src.data.jpeg_info import jpeg_info
from src.data.listing import list_images
from src.utils import Progress

META_NAME = {"midjourney": "Midjourney", "sd14": "stable_diffusion_v_1_4", "sd15": "stable_diffusion_v_1_5",
             "wukong": "wukong", "vqdm": "VQDM", "adm": "ADM", "glide": "glide", "biggan": "BigGAN"}


def load_metadata() -> pd.DataFrame:
    """Grommelt vd. (2024) GenImage metadata'sı; jeneratör kısa adı, bölüm, sınıf ve dosya gövdesiyle."""
    cfg = load_config()
    md = pd.read_csv(cfg["paths"]["genimage_pool"] / "genimage_metadata.csv")
    parts = md["path"].str.split("/", expand=True)
    md["gen"] = parts[1].map({v: k for k, v in META_NAME.items()})
    md["split"], md["cls"] = parts[2], parts[3]
    md["stem"] = parts[4].str.rsplit(".", n=1).str[0]
    return md.rename(columns={"class": "imagenet_class", "compression_rate": "orijinal_kalite"})


def allocate(caps: pd.Series, total: int, rng: np.random.Generator) -> pd.Series:
    """Su doldurma: her sınıfa eşit pay; kapasitesi dolan sınıfın payı diğerlerine dağılır."""
    alloc = pd.Series(0, index=caps.index)
    remaining = total
    while remaining > 0:
        free = caps - alloc
        active = free[free > 0].index
        if len(active) == 0:
            raise ValueError(f"Yetersiz kapasite: {remaining} örnek dağıtılamadı")
        per = remaining // len(active)
        if per == 0:  # artanı rastgele sınıflara birer birer
            alloc[rng.choice(active, size=remaining, replace=False)] += 1
            break
        add = free[active].clip(upper=per)
        alloc[active] += add
        remaining -= int(add.sum())
    return alloc


def build_manifest(fit_per_cls: int = 4000, dev_per_cls: int = 1000, seed: int | None = None) -> pd.DataFrame:
    """Jeneratör başına fit: fit_per_cls gerçek + fit_per_cls sahte; dev: dev_per_cls + dev_per_cls."""
    cfg = load_config()
    seed = cfg["seed"] if seed is None else seed
    md = load_metadata()
    md = md[md["split"] == "train"]
    rows = []
    for gi, gen in enumerate(generators()):
        rng = np.random.default_rng([seed, gi])
        g = md[md["gen"] == gen]
        # Havuzdaki gerçek dosya adları (uzantı .jpg ya da .jpeg olabilir)
        pool = {cls: {p.stem: p for p in list_images(gen, "train", cls)} for cls in ("ai", "nature")}
        by_cls = {cls: g[g["cls"] == cls].groupby("imagenet_class")["stem"].apply(sorted)
                  for cls in ("ai", "nature")}
        classes = range(1000)
        caps = pd.Series({c: min(len(by_cls["ai"].get(c, [])), len(by_cls["nature"].get(c, [])))
                          for c in classes})
        dev_n = allocate(caps, dev_per_cls, rng)
        fit_n = allocate(caps - dev_n, fit_per_cls, rng)
        for cls in ("ai", "nature"):
            for c in classes:
                k_dev, k_fit = int(dev_n[c]), int(fit_n[c])
                if k_dev + k_fit == 0:
                    continue
                chosen = rng.permutation(by_cls[cls][c])[: k_dev + k_fit]
                for i, stem in enumerate(chosen):
                    rows.append(dict(split="dev" if i < k_dev else "fit", generator=gen, family=family_of(gen),
                                     cls=cls, label=int(cls == "ai"), imagenet_class=c, stem=stem,
                                     pool_path=pool[cls][stem].relative_to(cfg["paths"]["genimage_pool"]).as_posix()))
    man = pd.DataFrame(rows)
    man = man.merge(md[["gen", "cls", "stem", "width", "height", "orijinal_kalite"]]
                    .rename(columns={"gen": "generator"}), on=["generator", "cls", "stem"], how="left")
    man["path"] = (man["split"] + "/" + man["generator"] + "/" + man["cls"] + "/"
                   + man["pool_path"].str.rsplit("/", n=1).str[1])
    return man.sort_values(["split", "generator", "cls", "imagenet_class", "stem"]).reset_index(drop=True)


def _copy_one(src: Path, dst: Path) -> dict:
    data = src.read_bytes()
    if not (dst.exists() and dst.stat().st_size == len(data)):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dst)
    fmt, q, sub, mode = jpeg_info(dst)
    return dict(bytes=len(data), md5=hashlib.md5(data).hexdigest(),
                format=fmt, quality=q, subsampling=sub, mode=mode)


def copy_split(man: pd.DataFrame, workers: int | None = None) -> pd.DataFrame:
    """Manifestteki dosyaları ayrı klasöre kopyalar (kaldığı yerden devam eder); MD5 ve JPEG profilini ekler."""
    cfg = load_config()
    src_root, dst_root = cfg["paths"]["genimage_pool"], cfg["paths"]["fitdev"]
    assert src_root.resolve() not in dst_root.resolve().parents, "Hedef klasör havuzun içinde olamaz"
    info = [None] * len(man)
    prog = Progress(len(man), "Kopyalama")
    with ThreadPoolExecutor(workers or os.cpu_count()) as ex:
        futs = {ex.submit(_copy_one, src_root / r.pool_path, dst_root / r.path): i
                for i, r in enumerate(man.itertuples())}
        for f in as_completed(futs):
            info[futs[f]] = f.result()
            prog.update()
    return pd.concat([man.reset_index(drop=True), pd.DataFrame(info)], axis=1)