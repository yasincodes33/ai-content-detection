import base64
import io
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from src.config import ROOT
from src.data.listing import image_dir

FP_DIR = ROOT / "data" / "fingerprints_v1"
TOPLU_KOPYA_ESIGI = 10   # aynı MD5'e sahip bu kadar sahte = sabit yer tutucu görsel (etiket hatası)
NCC_ESIGI = 0.9          # pHash adayını "neredeyse aynı" saymak için piksel korelasyonu eşiği


# ---------- yükleme ve yardımcılar ----------

def load_fingerprints(fp_dir=FP_DIR) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(f, dtype={"phash": str, "md5": str}) for f in sorted(Path(fp_dir).glob("*.csv"))],
                   ignore_index=True)
    df["h"] = np.array([int(x, 16) for x in df["phash"]], dtype=np.uint64)
    return df


def path_of(r) -> Path:
    return image_dir(r.generator, r.split, r.cls) / r.file


def popcount64(x: np.ndarray) -> np.ndarray:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def _gray64(path) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("L").resize((64, 64)), np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)


def piksel_korelasyonu(df, pairs, a="vi", b="ti", workers=12) -> np.ndarray:
    """İki görüntünün 64x64 gri hallerinin normalize çapraz korelasyonu (1 = aynı)."""
    def one(k):
        i, j = pairs[a].iat[k], pairs[b].iat[k]
        return float((_gray64(path_of(df.loc[i])) * _gray64(path_of(df.loc[j]))).mean())
    with ThreadPoolExecutor(workers) as ex:
        return np.array(list(ex.map(one, range(len(pairs)))))


# ---------- tespitler ----------

def md5_gruplari(df) -> pd.DataFrame:
    d = df[df.duplicated("md5", keep=False)]
    return d.groupby("md5").agg(
        n=("file", "size"),
        siniflar=("cls", lambda s: ",".join(sorted(set(s)))),
        bolumler=("split", lambda s: ",".join(sorted(set(s)))),
        jeneratorler=("generator", lambda s: ",".join(sorted(set(s)))),
    ).reset_index()


def sd_ikizleri(df) -> pd.DataFrame:
    """SD V1.4 ve V1.5 sahteleri aynı sınıf ve sıra numarasıyla üretilmiş: <sınıf>_sdv4_<i> ↔ <sınıf>_sdv5_<i>."""
    a = df[(df.cls == "ai") & df.generator.isin(["sd14", "sd15"])]
    a = a.assign(anahtar=a.file.str.replace(r"_sdv[45]_", "_", regex=True))
    p = a.reset_index().pivot_table(index="anahtar", columns="generator", values=["index", "split"], aggfunc="first").dropna()
    p.columns = [f"{x}_{y}" for x, y in p.columns]
    p = p.astype({"index_sd14": int, "index_sd15": int}).reset_index()
    p["d"] = popcount64(df.h.values[p.index_sd14.values] ^ df.h.values[p.index_sd15.values])
    return p


def phash_adaylari(df, max_d=4) -> pd.DataFrame:
    """Test (val) görüntüsü ile herhangi bir train görüntüsü arasında Hamming ≤ max_d olan çiftler.
    64 bit 4 bloğa bölünür; d ≤ 3 için en az bir blok birebir eşleşir (güvercin yuvası). Tek renkliler hariç."""
    ok = df["std"] >= 3
    tr, va = df[ok & (df.split == "train")], df[ok & (df.split == "val")]
    out = []
    for b in range(4):
        sh, mask = np.uint64(16 * b), np.uint64(0xFFFF)
        m = pd.DataFrame({"blk": (va.h.values >> sh) & mask, "vi": va.index}).merge(
            pd.DataFrame({"blk": (tr.h.values >> sh) & mask, "ti": tr.index}), on="blk")
        d = popcount64(df.h.values[m.vi.values] ^ df.h.values[m.ti.values])
        out.append(m.assign(d=d)[d <= max_d][["vi", "ti", "d"]])
    p = pd.concat(out).drop_duplicates(["vi", "ti"])
    return p[df.md5.values[p.vi.values] != df.md5.values[p.ti.values]].reset_index(drop=True)


def bayraklar(df, ikizler, teyitli) -> pd.DataFrame:
    """Dosya başına bayraklar (K1–K6). Dosya silinmez; kurallar eğitim/test seçiminde uygulanır."""
    f = pd.DataFrame(index=df.index)
    sahte = df.cls == "ai"
    n_md5 = df.groupby("md5")["md5"].transform("size")
    # K1: aynı MD5'in sahtelerde toplu tekrarı = jeneratörün sabit yer tutucu görseli (etiket hatası)
    f["k1_etiket_hatasi"] = sahte & (n_md5 >= TOPLU_KOPYA_ESIGI)
    # K2: düşük kontrast / çok karanlık → elle incelenecek aday
    f["k2_dejenere_aday"] = (df["std"] < 3) | (df["siyah_orani"] > 0.95)
    # K3: test görüntüsünün train'deki birebir kopyası, teyitli neredeyse-aynısı ya da SD ikizi → eğitimden dışla
    val_md5 = set(df.loc[df.split == "val", "md5"])
    k3 = (df.split == "train") & df.md5.isin(val_md5)
    k3 |= df.index.isin(teyitli.ti)
    for a, b in (("sd14", "sd15"), ("sd15", "sd14")):
        s = ikizler[(ikizler[f"split_{a}"] == "val") & (ikizler[f"split_{b}"] == "train")]
        k3 |= df.index.isin(s[f"index_{b}"])
    f["k3_sizinti"] = k3
    # K4: SD ikiz anahtarı (bölmede çift birlikte tutulur)
    f["k4_sd_ikiz"] = ""
    for g in ("sd14", "sd15"):
        f.loc[ikizler[f"index_{g}"].values, "k4_sd_ikiz"] = ikizler["anahtar"].values
    # K5: train içinde aynı MD5'in ikinci ve sonraki kopyaları
    tr = df.split == "train"
    f["k5_train_ici_kopya"] = tr & df[tr].duplicated("md5", keep="first").reindex(df.index, fill_value=False)
    # K6: analiz bayrakları (tutulur)
    f["k6_exif"], f["k6_icc"] = df.exif.astype(bool), df.icc.astype(bool)
    f["k6_gri_dosya"] = df["mode"] == "L"
    f["k6_cmyk_rgba"] = df["mode"].isin(["CMYK", "RGBA"])
    # Sahtelerin hepsi Q96 4:4:4; bu profilde olmayan gerçekler sıkıştırma kısayolu taşıyabilir (Grommelt vd. 2024)
    f["k6_jpeg_profil_farkli"] = (df.cls == "nature") & ~((df.kalite == 96) & (df.ornekleme == "4:4:4"))
    f["k6_kisa_kenar_224"] = df[["width", "height"]].min(axis=1) < 224
    return pd.concat([df[["generator", "split", "cls", "file", "md5"]], f], axis=1)


# ---------- görselleştirme ve arşiv ----------

def temas_sayfasi(df, idx, path, baslik, etiket=None, cols=8, T=128, n=48):
    """Tez için örnek görüntü ızgarası (PNG)."""
    idx = list(idx)[:n]
    rows = max(1, (len(idx) + cols - 1) // cols)
    W = Image.new("RGB", (cols * T, 28 + rows * (T + 16)), "white")
    d = ImageDraw.Draw(W)
    d.text((6, 6), f"{baslik}  (n={len(idx)})", fill="black")
    for k, i in enumerate(idx):
        r = df.loc[i]
        x, y = (k % cols) * T, 28 + (k // cols) * (T + 16)
        W.paste(Image.open(path_of(r)).convert("RGB").resize((T - 4, T - 4)), (x + 2, y))
        d.text((x + 3, y + T - 2), (etiket(r) if etiket else f"{r.generator}/{r.split}/{r.cls}")[:22], fill="black")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    W.save(path)


def cift_sayfasi(df, pairs, path, baslik, a="vi", b="ti", n=16, T=128):
    """Yan yana çiftler (test ↔ train) ızgarası (PNG)."""
    pairs = pairs.head(n)
    W = Image.new("RGB", (4 * (T + 8), 28 + ((len(pairs) + 1) // 2) * (T + 16)), "white")
    d = ImageDraw.Draw(W)
    d.text((6, 6), baslik, fill="black")
    for k, p in enumerate(pairs.itertuples()):
        x0, y = (k % 2) * 2 * (T + 8), 28 + (k // 2) * (T + 16)
        for j, i in enumerate((getattr(p, a), getattr(p, b))):
            r = df.loc[i]
            W.paste(Image.open(path_of(r)).convert("RGB").resize((T, T)), (x0 + j * (T + 4), y))
            d.text((x0 + j * (T + 4) + 2, y + T), f"{r.generator}/{r.split}/{r.cls}"[:22], fill="black")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    W.save(path)

def _b64(im):
    im = im.copy()
    im.thumbnail((192, 192))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()
def inceleme_sayfasi(df, idx, path, baslik, iyilestir=False, dosya="inceleme_kararlari.csv", isaretli=()):  
    """Tarayıcıda açılan inceleme sayfası: her görüntü için işaret kutusu, sonunda kararlar CSV olarak indirilir.
    iyilestir=True: görüntünün yanında kontrastı açılmış hali de gösterilir (yalnızca bakmak için; dosyaya dokunulmaz)."""
    kartlar = []
    for i in idx:
        r = df.loc[i]
        im = Image.open(path_of(r)).convert("RGB")
        img = f'<img src="data:image/jpeg;base64,{_b64(im)}">'
        if iyilestir:
            img += f'<img src="data:image/jpeg;base64,{_b64(ImageOps.autocontrast(im, cutoff=1))}">'
        kartlar.append(
            f'<label class="k"><div class="i">{img}</div><input type="checkbox" data-id="{i}"{" checked" if i in isaretli else ""}>'
            f'<span>{r.generator}/{r.split}/{r.cls}<br>{r.file}<br>std={r["std"]:.1f}</span></label>')
    w = 392 if iyilestir else 200
    html = f"""<!doctype html><html lang="tr"><meta charset="utf-8"><title>{baslik}</title>
<style>body{{font-family:Segoe UI,Arial;margin:16px;background:#fafafa}}.g{{display:flex;flex-wrap:wrap;gap:8px}}
.k{{width:{w}px;background:#fff;border:2px solid #ddd;padding:4px;font-size:11px;cursor:pointer}}.i{{display:flex;gap:4px}}
.k:has(input:checked){{border-color:#d33;background:#fee}}img{{width:192px;height:192px;object-fit:contain;background:#eee}}
button{{position:sticky;top:0;font-size:16px;padding:8px 16px;margin-bottom:12px}}</style>
<h2>{baslik}</h2><p>İşaretlenenler kırmızı olur. Bitince CSV'yi indir.</p>
<button onclick="indir()">Kararları CSV olarak indir</button><div class="g">{''.join(kartlar)}</div>
<script>function indir(){{const s=[...document.querySelectorAll('input[data-id]')].map(c=>c.dataset.id+','+(c.checked?1:0));
const b=new Blob(['index,bozuk\\n'+s.join('\\n')],{{type:'text/csv'}});const a=document.createElement('a');
a.href=URL.createObjectURL(b);a.download='{dosya}';a.click();}}</script></html>"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(html, encoding="utf-8")


def arsivle(df, idx, dst_dir):
    """Dosyaların kopyasını (silmeden önce) kategori klasörüne alır; dizin CSV'si yazar."""
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    kayit = []
    for i in idx:
        r = df.loc[i]
        hedef = dst_dir / f"{r.generator}__{r.split}__{r.cls}__{r.file}"
        if not hedef.exists():
            shutil.copy2(path_of(r), hedef)
        kayit.append({"index": i, "generator": r.generator, "split": r.split, "cls": r.cls, "file": r.file, "arsiv": hedef.name})
    pd.DataFrame(kayit).to_csv(dst_dir / "_dizin.csv", index=False, encoding="utf-8-sig")
    return len(kayit)