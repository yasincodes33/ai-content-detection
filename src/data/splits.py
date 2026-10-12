"""Kalıcı bölümler: GenImage train'inden, ImageNet sınıfına göre tabakalı.

- Her jeneratörde gerçek ve sahte sayısı her ImageNet sınıfında eşittir (içerik dengesi).
- Bütün bölümler GenImage train'inden gelir. GenImage val (resmî test) yalnızca G1–G7'de kullanılır.
- Seçilen dosyalar havuzdan ayrı bir klasöre byte byte kopyalanır; havuza dokunulmaz.

fitdev_v1 (build_manifest): gürültü analizinden önceki bölüm; yalnızca yeniden üretilebilirlik için duruyor.
mini_v2 (build_mini_manifest): gürültü bayraklarıyla temizlenmiş fit / dev / test.
  - K1, K2 (karantinada), K3 (test sızıntısı) ve K5 (train içi tekrar) aday olamaz.
  - Her görüntüye (SD ikizlerinde ikiz anahtarına) [0, 1) aralığında sabit bir u sayısı atanır:
    u < 1/9 → dev havuzu, 1/9 ≤ u < 2/9 → test havuzu, u ≥ 2/9 → fit havuzu.
    İkizlerin u'su aynı olduğundan hep aynı bölüme düşerler (K4). Tam v2'de val = u < 1/9, train = u ≥ 1/9
    olacağından mini dev v2-val'in, mini fit ve test v2-train'in içinde kalır.
"""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, load_config, generators, family_of
from src.data.jpeg_info import jpeg_info
from src.data.listing import list_images
from src.utils import Progress

META_NAME = {"midjourney": "Midjourney", "sd14": "stable_diffusion_v_1_4", "sd15": "stable_diffusion_v_1_5",
             "wukong": "wukong", "vqdm": "VQDM", "adm": "ADM", "glide": "glide", "biggan": "BigGAN"}
FLAGS_PATH = ROOT / "data" / "noise" / "flags_v2.parquet"
VAL_FRAC = 1 / 9          # 80/10/10'da val / (train + val) = 10 / 90; mini test havuzu da aynı genişlikte
EXCLUDE = ["k1_label_error", "k2_degenerate", "k3_leak", "k5_train_duplicate"]
K6 = ["k6_exif", "k6_icc", "k6_gray_file", "k6_cmyk_rgba", "k6_jpeg_profile_mismatch", "k6_short_side_224"]


def load_metadata() -> pd.DataFrame:
    """Grommelt vd. (2024) GenImage metadata'sı; jeneratör kısa adı, bölüm, sınıf ve dosya gövdesiyle."""
    cfg = load_config()
    md = pd.read_csv(cfg["paths"]["genimage_pool"] / "genimage_metadata.csv")
    parts = md["path"].str.split("/", expand=True)
    md["gen"] = parts[1].map({v: k for k, v in META_NAME.items()})
    md["split"], md["cls"] = parts[2], parts[3]
    md["stem"] = parts[4].str.rsplit(".", n=1).str[0]
    return md.rename(columns={"class": "imagenet_class", "compression_rate": "original_quality"})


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
    """fitdev_v1. Jeneratör başına fit: fit_per_cls gerçek + fit_per_cls sahte; dev: dev_per_cls + dev_per_cls."""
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
    man = man.merge(md[["gen", "cls", "stem", "width", "height", "original_quality"]]
                    .rename(columns={"gen": "generator"}), on=["generator", "cls", "stem"], how="left")
    man["path"] = (man["split"] + "/" + man["generator"] + "/" + man["cls"] + "/"
                   + man["pool_path"].str.rsplit("/", n=1).str[1])
    return man.sort_values(["split", "generator", "cls", "imagenet_class", "stem"]).reset_index(drop=True)


# ---------- mini_v2 ----------

def stable_u(key: pd.Series, seed: int) -> np.ndarray:
    """Anahtardan [0, 1) aralığında sabit sayı (sıradan ve örneklemeden bağımsız)."""
    return np.array([int(hashlib.md5(f"{seed}:{k}".encode()).hexdigest()[:8], 16) / 2**32 for k in key])


def candidates(seed: int | None = None) -> pd.DataFrame:
    """GenImage train'inde temiz görüntüler: bayraklar + ImageNet sınıfı + u."""
    cfg = load_config()
    seed = cfg["seed"] if seed is None else seed
    b = pd.read_parquet(FLAGS_PATH)
    b = b[(b["split"] == "train") & ~b[EXCLUDE].any(axis=1)].copy()
    b["stem"] = b["file"].str.rsplit(".", n=1).str[0]
    md = load_metadata()
    md = md.loc[md["split"] == "train", ["gen", "cls", "stem", "imagenet_class", "width", "height", "original_quality"]]
    b = b.merge(md.rename(columns={"gen": "generator"}), on=["generator", "cls", "stem"], how="left", validate="one_to_one")
    assert b["imagenet_class"].notna().all(), "metadata'da sınıfı bulunamayan dosya var"
    pool = {g: v["pool"] for g, v in cfg["generators"].items()}
    b["pool_path"] = b["generator"].map(pool) + "/train/" + b["cls"] + "/" + b["file"]
    key = b["k4_sd_twin"].where(b["k4_sd_twin"] != "", b["generator"] + "/" + b["cls"] + "/" + b["stem"])
    b["u"] = stable_u(key, seed)
    return b


def pool_mask(u: pd.Series, split: str) -> pd.Series:
    return {"dev": u < VAL_FRAC, "test": (u >= VAL_FRAC) & (u < 2 * VAL_FRAC), "fit": u >= 2 * VAL_FRAC}[split]


def build_mini_manifest(fit_per_cls: int = 4000, dev_per_cls: int = 1000, test_per_cls: int = 1000,
                        seed: int | None = None) -> pd.DataFrame:
    """Jeneratör başına fit / dev / test: her biri ..._per_cls gerçek + ..._per_cls sahte."""
    cfg = load_config()
    seed = cfg["seed"] if seed is None else seed
    b = candidates(seed)
    rows = []
    for gi, gen in enumerate(generators()):
        rng = np.random.default_rng([seed, gi])
        g = b[b["generator"] == gen]
        for name, n in (("dev", dev_per_cls), ("test", test_per_cls), ("fit", fit_per_cls)):
            t = g[pool_mask(g["u"], name)]
            by_cls = {cls: t[t["cls"] == cls].groupby("imagenet_class")["stem"].apply(sorted) for cls in ("ai", "nature")}
            caps = pd.Series({c: min(len(by_cls["ai"].get(c, [])), len(by_cls["nature"].get(c, []))) for c in range(1000)})
            k = allocate(caps, n, rng)
            for cls in ("ai", "nature"):
                for c in k[k > 0].index:
                    for stem in rng.permutation(by_cls[cls][c])[: int(k[c])]:
                        rows.append((name, gen, cls, stem))
    man = pd.DataFrame(rows, columns=["split", "generator", "cls", "stem"])
    man = man.merge(b.drop(columns="split"), on=["generator", "cls", "stem"], how="left", validate="one_to_one")
    man["family"] = man["generator"].map(family_of)
    man["label"] = (man["cls"] == "ai").astype(int)
    man["path"] = man["split"] + "/" + man["generator"] + "/" + man["cls"] + "/" + man["file"]
    cols = ["split", "generator", "family", "cls", "label", "imagenet_class", "stem", "pool_path", "path", "u",
            "k4_sd_twin", "md5", "width", "height", "original_quality"] + K6
    return man[cols].sort_values(["split", "generator", "cls", "imagenet_class", "stem"]).reset_index(drop=True)


def validate_mini(man: pd.DataFrame, fit_per_cls: int = 4000, dev_per_cls: int = 1000, test_per_cls: int = 1000):
    """Bölümün kurallara uyduğunu doğrular; hata varsa AssertionError verir."""
    expected = {"fit": fit_per_cls, "dev": dev_per_cls, "test": test_per_cls}
    n = man.groupby(["split", "generator", "cls"]).size()
    for (s, g, c), k in n.items():
        assert k == expected[s], f"{s}/{g}/{c}: {k} ≠ {expected[s]}"
    assert len(n) == 3 * len(generators()) * 2, "eksik bölüm/jeneratör/sınıf"
    balance = man.groupby(["split", "generator", "imagenet_class", "cls"]).size().unstack(fill_value=0)
    assert (balance["ai"] == balance["nature"]).all(), "bir sınıfta gerçek ve sahte sayısı eşit değil"
    assert not man["md5"].duplicated().any(), "aynı MD5 iki kez seçilmiş"
    for s in expected:
        assert pool_mask(man.loc[man["split"] == s, "u"], s).all(), f"{s} kendi havuzunun dışından seçilmiş"
    twins = man[man["k4_sd_twin"] != ""]
    assert (twins.groupby("k4_sd_twin")["split"].nunique() == 1).all(), "SD ikizi iki bölüme bölünmüş"
    print("Doğrulama geçti:", len(man), "görüntü")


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


def copy_split(man: pd.DataFrame, dst_root: Path | None = None, workers: int | None = None) -> pd.DataFrame:
    """Manifestteki dosyaları ayrı klasöre kopyalar (kaldığı yerden devam eder); MD5 ve JPEG profilini ekler.
    Manifestte md5 sütunu varsa kopyaların MD5'i onunla karşılaştırılır."""
    cfg = load_config()
    src_root = cfg["paths"]["genimage_pool"]
    dst_root = Path(dst_root) if dst_root is not None else cfg["paths"]["fitdev"]
    assert src_root.resolve() not in dst_root.resolve().parents, "Hedef klasör havuzun içinde olamaz"
    info = [None] * len(man)
    prog = Progress(len(man), "Kopyalama")
    with ThreadPoolExecutor(workers or os.cpu_count()) as ex:
        futs = {ex.submit(_copy_one, src_root / r.pool_path, dst_root / r.path): i
                for i, r in enumerate(man.itertuples())}
        for f in as_completed(futs):
            info[futs[f]] = f.result()
            prog.update()
    info = pd.DataFrame(info)
    if "md5" in man:
        mismatched = int((man["md5"].values != info["md5"].values).sum())
        assert mismatched == 0, f"{mismatched} kopyanın MD5'i bayrak tablosuyla uyuşmuyor"
        info = info.drop(columns="md5")
    return pd.concat([man.reset_index(drop=True), info], axis=1)
