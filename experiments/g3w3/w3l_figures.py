"""G3-W3'ün kayıtlı sonuçlarını çizer. Model çalıştırmaz; sayılar results/g3w3 altındaki dosyalardan okunur.

    python experiments/g3w3/w3l_figures.py            # hepsi
    python experiments/g3w3/w3l_figures.py roc site   # adı verilenler
Çıktı: results/g3w3/figures/*.png (01–07 geliştirme, 08–21 kilitli sınav, 22–27 jüri testleri, 28–30 ek ölçümler)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results/g3w3"
OUT = RESULTS / "figures"
INK, MUTED, GRID, NEUTRAL, PALE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#dddcd4"
LIGHT, MIDDLE, DARK = "#9ec5f4", "#5598e7", "#104281"
REAL, AI = "#1baf7a", "#eb6834"                       # gerçek / yapay zekâ
MODELS = {"g3w2": ("G3-W2 (önceki)", "#6da7ec", "o"), "g3w3": ("G3-W3 (yeni)", DARK, "D")}
PAIRS = {"Qwen testi": ("qwen_clean_ai", "qwen_clean_real", "qwen_clean"),
         "Frontier (2026 araçları)": ("frontier_ai", "frontier_real", "frontier"),
         "OpenFake": ("openfake_still", "docci", "openfake_still"),
         "WildAIGC (internet)": ("wildaigc_ai", "wildaigc_real", "wildaigc"),
         "COCOAI": ("cocoai_ai", "coco", "cocoai"),
         "GenImage resmî test": ("genimage_ai", "genimage_real", "genimage")}
ANSWERS = (("site_real", "“Gerçek”", REAL), ("site_unsure", "“Kararsız”", PALE), ("site_ai", "“Yapay zekâ”", AI))
DEGRADED_VIEWS = {
    "jpeg95": "JPEG 95", "jpeg75": "JPEG 75", "jpeg50": "JPEG 50", "jpeg40": "JPEG 40", "webp90": "WebP 90", "webp50": "WebP 50",
    "scale0p75": "Küçültme ×0,75", "scale0p5": "Küçültme ×0,5", "scale0p25": "Küçültme ×0,25", "blur1": "Bulanıklık σ 1",
    "blur2": "Bulanıklık σ 2", "blur3": "Bulanıklık σ 3", "blur5": "Bulanıklık σ 5", "noise0p001": "Gürültü 0,001",
    "noise0p005": "Gürültü 0,005", "noise0p01": "Gürültü 0,01", "bright0p2": "Parlaklık +0,2", "contrast0p3": "Kontrast +0,3",
    "sat1p5": "Doygunluk ×1,5", "web": "Web zinciri", "chain5": "Karışık zincir 5"}


# --- Ortak parçalar ---

def setup():
    for name in ("segoeui.ttf", "segoeuib.ttf"):
        if (path := Path(r"C:\Windows\Fonts") / name).exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": NEUTRAL, "axes.linewidth": .8,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
        "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": .12})


def number(value, digits=1):
    """Türkçe ondalık virgül; −0,0 yerine 0,0."""
    return f"{round(value, digits) + 0:.{digits}f}".replace(".", ",").replace("-", "−")


def signed(value):
    return ("+" if round(value, 1) > 0 else "") + number(value)


def read(path, **options):
    return pd.read_csv(RESULTS / path, **options)


def read_json(path):
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def frozen():
    return read_json("w3i/w3i_frozen.json")["models"]


def predictions():
    return read("w3j/w3j_predictions.csv.gz", low_memory=False)


def exam_rates():
    return read("w3j/w3j_rates.csv").set_index(["group", "detector"])


def probability(score, fit):
    return 1 / (1 + np.exp(-(fit["slope"] * score + fit["intercept"])))


def clean(ax, grid="x"):
    for side in ("top", "right", *(["left"] if grid == "x" else [])):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=.7)


def turkish_ticks(fig):
    """Sayı eksenlerinde ondalık virgül."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ",").replace("-", "−"))


def markers(styles):
    return [plt.Line2D([], [], ls="", marker=m, ms=7, mfc=c, mec="white", label=label) for label, c, m in styles]


def patches(styles):
    return [plt.Rectangle((0, 0), 1, 1, color=color, label=label) for label, color in styles]


def legend(fig, handles, y, x=.5):
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(x, y), handlelength=1.2)


def model_legend(fig, y):
    legend(fig, markers(MODELS.values()), y)


def set_rows(ax, labels):
    """Satırları yukarıdan aşağıya dizer; her satırın yüksekliğini döndürür."""
    rows = np.arange(len(labels))[::-1]
    ax.set(yticks=rows, yticklabels=list(labels), ylim=(-.6, len(labels) - .4))
    return rows


def dumbbells(ax, labels, before, after, limits, title, xlabel):
    """Her satırda eski ve yeni modelin değeri; iki değer de yazılır."""
    gap = (limits[1] - limits[0]) * .032
    for y, old, new in zip(set_rows(ax, labels), before, after):
        ax.plot([old, new], [y, y], color=NEUTRAL, lw=2, zorder=1)
        for key, value, left in (("g3w2", old, old <= new), ("g3w3", new, new < old)):
            _, color, marker = MODELS[key]
            latest = key == "g3w3"
            ax.scatter(value, y, s=44, color=color, marker=marker, edgecolor="white", linewidth=1, zorder=3 + latest)
            ax.text(value + (-gap if left else gap), y, number(value), va="center", ha="right" if left else "left", fontsize=8,
                    color=INK if latest else MUTED, fontweight="bold" if latest else "normal")
    ax.set(xlim=limits, xlabel=xlabel)
    ax.set_title(title, pad=8)
    clean(ax)


def stacked(ax, labels, parts, colors, inks, minimum=4):
    """Toplamı 100 olan yatay çubuklar; dar dilime sayı yazılmaz."""
    rows, left = set_rows(ax, labels), np.zeros(len(labels))
    for values, color, ink in zip(parts, colors, inks):
        ax.barh(rows, values, left=left, height=.68, color=color, edgecolor="white", linewidth=1.6)
        for y, start, value in zip(rows, left, values):
            if value >= minimum:
                ax.text(start + value / 2, y, number(value), ha="center", va="center", fontsize=8, color=ink)
        left = left + values
    ax.set_xlim(0, 100)
    clean(ax)


# --- Geliştirme (01–07) ---

def data():
    """Qwen bölmesi; eğitimde satır sayısı ile ağırlık payı."""
    split, training = read_json("w3c/split_summary.json")["ai_counts"], read_json("w3i/w3i_training.json")
    genimage = 512_000                                # 256.000 görüntü × 2 görünüm (docs/w3i_results.md)
    rows = np.array([genimage, training["old_rows"] - genimage, training["qwen_rows"]])
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 3.8), gridspec_kw=dict(height_ratios=(1, 2), hspace=.95))
    left, total = 0, sum(split.values())
    for key, name, color in (("train", "Eğitim", DARK), ("select", "Seçim", MIDDLE), ("calibration", "Kalibrasyon", LIGHT),
                             ("test", "Kilitli sınav", AI)):
        share = 100 * split[key] / total
        a.barh(0, share, left=left, height=.6, color=color, edgecolor="white", linewidth=1.6)
        a.text(left + share / 2, .4, f"{name}\n{split[key]:,}\n%{share:.0f}".replace(",", "."), ha="center", va="bottom", fontsize=8)
        left += share
    a.set(xlim=(0, 100), ylim=(-.35, .5), yticks=[], xticks=[])
    a.spines[:].set_visible(False)
    a.set_title("Qwen-Image-Bench: 18.000 yapay zekâ görüntüsünün bölünmesi", pad=44)
    weights = [100 * training["shares"][k] for k in ("genimage", "extra", "qwen")]
    colors = (LIGHT, MIDDLE, DARK)
    stacked(b, ["Satır sayısı", "Eğitimdeki ağırlık"], np.array([100 * rows / rows.sum(), weights]).T, colors, (INK, INK, "white"))
    b.set_title("Eğitimde her kaynağın payı (%)", pad=26)
    b.legend(handles=patches(zip(("GenImage", "Eski ek kaynaklar", "Qwen ve eşleri"), colors)), ncol=3, loc="lower left",
             bbox_to_anchor=(-.01, .97), borderpad=0, handlelength=1)
    return fig


def matching():
    """Eşleştirme yolları: ölçülen içerik benzerliği ve kör görsel inceleme (tek değerlendirici)."""
    labels = {"M0": "M0: aynı sınıftan rastgele", "M1": "M1: CLIP'e göre en benzer", "M2": "M2: DINOv3'e göre (seçilen)",
              "M3_soft": "M3: DINOv3 + sınıf puanı"}
    similarity = read("w3c_m3/m3_metrics_overall.csv").set_index("method").b32_mean[list(labels)]
    eyes = read("w3c_m3/m3_blind_summary.csv").set_index("method").loc[list(labels), ["0", "1", "2"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.8, 2.6), gridspec_kw=dict(wspace=.12))
    rows = set_rows(a, labels.values())
    a.barh(rows, similarity, height=.62, color=[DARK if m == "M2" else LIGHT for m in labels])
    for y, value in zip(rows, similarity):
        a.text(value + .012, y, number(value, 3), va="center", fontsize=8.5)
    a.set(xlim=(0, .75), xlabel="Ortalama CLIP benzerliği (1.800 çift)")
    a.set_title("Ölçülen içerik benzerliği", pad=26)
    clean(a)
    colors = (GRID, LIGHT, DARK)
    stacked(b, [""] * len(labels), (100 * eyes.div(eyes.sum(axis=1), axis=0)).to_numpy().T, colors, (INK, INK, "white"))
    b.set_xlabel("36 çiftin yüzdesi")
    b.set_title("Kör görsel inceleme", pad=26)
    b.legend(handles=patches(zip(("Uyumsuz", "Kısmen uyumlu", "Uyumlu"), colors)), ncol=3, loc="lower left",
             bbox_to_anchor=(-.02, .97), borderpad=0, handlelength=1, columnspacing=1.2)
    return fig


def shortcuts():
    """D1'den önce ve sonra: Yalnız dosya özellikleriyle gerçek ve yapay zekâ ayrılabiliyor mu?"""
    probes = {"format_only": "Dosya biçimi (PNG / JPEG)", "codec_only": "Sıkıştırma ayarları",
              "codec_bpp": "Sıkıştırma ayarları + dosya boyu", "geometry_only": "En ve boy",
              "rc256_pixels": "Modelin gördüğü kare (basit ölçüler)"}
    table = read("w3d/technical_probe_metrics.csv").query("method == 'M2'").pivot(index="probe", columns="stage", values="auc")
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for y, key in zip(set_rows(ax, probes.values()), probes):
        before, after = table.loc[key, ["D0", "D1"]]
        ax.plot([before, after], [y, y], color=NEUTRAL, lw=2, zorder=1)
        ax.scatter(before, y, s=46, color=LIGHT, edgecolor="white", zorder=3)
        ax.scatter(after, y, s=46, color=DARK, marker="D", edgecolor="white", zorder=4)
        ax.text(max(before, after) + .014, y, number(before, 3) + " → " + number(after, 3), va="center", fontsize=8)
    ax.axvline(.5, color=MUTED, lw=.9, ls=(0, (3, 3)), zorder=0)
    ax.text(.5, len(probes) - .42, "Yazı tura", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set(xlim=(.46, 1.16), xticks=[.5, .6, .7, .8, .9, 1], xlabel="Ayırma gücü (AUC). Sola kayması iyi: Kısayol zayıflıyor")
    legend(fig, markers((("Özgün dosyalar (D0)", LIGHT, "o"), ("Biçimi eşitlenmiş dosyalar (D1)", DARK, "D"))), .95)
    clean(ax)
    return fig


def choices():
    """Her aşamadaki seçimin yakalamaya etkisi ve %95 aralığı."""
    rows = (("Eşleştirme: M2 − M0", "w3f/w3f_d1_paired_bootstrap.csv", "M2_D1", "M0_D1"),
            ("Eşleştirme: M3 − M2", "w3f/w3f_d1_paired_bootstrap.csv", "M3_D1", "M2_D1"),
            ("Biçim eşitleme: D2 − D1", "w3f/w3f_d2_paired_bootstrap.csv", "M2_D2", "M2_D1"),
            ("Veri artırma: A2 − A0", "w3g/w3g_clean_paired_bootstrap.csv", "A2", "A0"),
            ("Qwen payı: %15 − %7", "w3h/weights/weight_bootstrap.csv", "R1", "R0"),
            ("Qwen payı: %35 − %7", "w3h/weights/weight_bootstrap.csv", "R3", "R0"),
            ("Karar katmanı: MLP − doğrusal", "w3h/wide/wide_bootstrap.csv", "dino_MLP", "dino_LR"))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for y, (_, path, new, old) in zip(set_rows(ax, [r[0] for r in rows]), rows):
        table = read(path).set_index(["arm_a", "arm_b"])[["delta", "ci_low", "ci_high"]]
        flipped = (new, old) not in table.index
        values = 100 * (-table.loc[(old, new)] if flipped else table.loc[(new, old)])
        low, high = sorted((values.ci_low, values.ci_high))
        color = DARK if low > 0 else "#898781"
        ax.plot([low, high], [y, y], color=color, lw=2.2, solid_capstyle="round")
        ax.scatter(values.delta, y, s=50, color=color, edgecolor="white", zorder=3)
        ax.text(high + .12, y, signed(values.delta), va="center", fontsize=8.5, fontweight="bold")
    ax.axvline(0, color=MUTED, lw=.9)
    ax.set(xlim=(-1, 6), xlabel="Qwen seçim kümesinde yakalama farkı (yüzde puan, çizgi %95 aralık)")
    clean(ax)
    return fig


def qwen_share():
    """Qwen'e verilen pay arttıkça kazanç ve bedel."""
    table = read("w3h/weights/weight_ranking.csv").set_index("arm")
    shares = {"R0": 7.25, "R1": 15, "R2": 25, "R3": 35}       # w3h_weights.py
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw=dict(wspace=.25))
    for ax, column, title, limits in zip(axes, ("macro_ai_recall", "old_reddit_fpr"), ("Kazanç: Qwen'de yakalama (%)", "Bedel: Reddit'te yanlış alarm (%)"),
                                         ((93.8, 96.8), (5.8, 9.8))):
        values = 100 * table.loc[list(shares), column]
        ax.plot(list(shares.values()), values, color=DARK, lw=2, marker="o", ms=8, mec="white")
        for share, value in zip(shares.values(), values):
            ax.annotate(number(value), (share, value), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5)
        ax.set(xticks=list(shares.values()), xticklabels=[f"%{number(v, 0)}" for v in shares.values()], xlim=(3, 39), ylim=limits,
               xlabel="Eğitimde Qwen'in payı")
        ax.set_title(title)
        clean(ax, "y")
    return fig


def encoders():
    """CLIP mi DINOv3 mü: Yeni araçlardaki kazanç, eski gerçeklerdeki bedelle birlikte."""
    table = 100 * read("w3h/wide/wide_summary.csv").set_index("arm")[["old_reddit_real_fpr", "macro_ai_recall"]]
    points = {"G3W2": ("G3-W2", "#6da7ec", "o", (9, 0)), "R3_reference": ("DINOv3, MLP, daha geniş eski veri (seçilen)", DARK, "D", (0, -22)),
              "dino_MLP": ("DINOv3, MLP", "#898781", "o", (0, 20)), "dino_LR": ("DINOv3, doğrusal", "#898781", "o", (9, 0)),
              "clip_MLP": ("CLIP, MLP", AI, "s", (-9, 0)), "clip_LR": ("CLIP, doğrusal", AI, "s", (0, -22))}
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for arm, (label, color, marker, offset) in points.items():
        x, y = table.loc[arm]
        ax.scatter(x, y, s=70, color=color, marker=marker, edgecolor="white", zorder=3)
        ax.annotate(f"{label}\nYakalama %{number(y)} · Alarm %{number(x)}", (x, y), xytext=offset, textcoords="offset points", fontsize=8,
                    ha={0: "center", 9: "left", -9: "right"}[offset[0]], va="center")
    ax.set(xlim=(0, 37), ylim=(87, 100.5), xlabel="Reddit'teki gerçek fotoğraflarda yanlış alarm (%). Sol daha iyi", ylabel="Qwen'de yakalama (%)")
    clean(ax, "both")
    return fig


def family_out():
    """Bir şirketin bütün görüntüleri eğitimden çıkarılınca yakalama ne oluyor?"""
    names = {"BlackForestLabs": "Black Forest Labs (FLUX)", "ByteDance": "ByteDance (Seedream)", "Google": "Google", "Alibaba": "Alibaba (Qwen)",
             "Kuaishou": "Kuaishou (Kling)", "OpenAI": "OpenAI", "Zhipu": "Zhipu (GLM)", "Tencent": "Tencent (Hunyuan)"}
    arms = {"without_qwen": ("Qwen verisi hiç yok", LIGHT, "o"), "family_out": ("Yalnız bu şirket yok", AI, "s"), "r3": ("Hepsi var", DARK, "D")}
    table = 100 * read("w3i_prep/family_out_metrics.csv").groupby(["family", "arm"]).recall.mean().unstack()
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for y, family in zip(set_rows(ax, names.values()), names):
        values = table.loc[family, list(arms)]
        ax.plot([values.min(), values.max()], [y, y], color=NEUTRAL, lw=2, zorder=1)
        for arm, (_, color, marker) in arms.items():
            ax.scatter(values[arm], y, s=46, color=color, marker=marker, edgecolor="white", zorder=3)
        ax.text(101.2, y, " → ".join(number(v) for v in values), va="center", fontsize=8)
    ax.set(xlim=(68, 100.8), xlabel="Seçim kümesinde yakalama (%)")
    legend(fig, markers(arms.values()), .92)
    clean(ax)
    return fig


# --- Kilitli sınav (08–21) ---

def expectations():
    """Aralığı olan beklentiler: ölçülen fark, %95 aralık ve önceden yazılan sınır."""
    table = read("w3j/w3j_expectations.csv", dtype={"no": str}).set_index("no")
    rows = {"1": ("Qwen'de yakalama", 5, 1), "2": ("Yanlış alarm (8 gerçek kaynak)", 1, -1), "4": ("Beş eski kaynakta yakalama", -2, 1),
            "6": ("Hiç görülmemiş 5 araçta yakalama", 0, 1)}
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for y, (no, (_, limit, direction)) in zip(set_rows(ax, [r[0] for r in rows.values()]), rows.items()):
        change, low, high = table.loc[no, ["change", "ci_low", "ci_high"]].astype(float)
        ax.plot([low, high], [y, y], color=DARK, lw=2.2, solid_capstyle="round")
        ax.scatter(change, y, s=52, color=DARK, edgecolor="white", zorder=3)
        ax.plot([limit, limit], [y - .3, y + .3], color=AI, lw=2.2)
        ax.annotate("", (limit + 1.2 * direction, y + .3), (limit, y + .3), arrowprops=dict(arrowstyle="->", color=AI, lw=1.3))
        ax.text(high + .4, y, signed(change), va="center", fontsize=8.5, fontweight="bold")
    ax.axvline(0, color=MUTED, lw=.9, zorder=0)
    ax.set(xlim=(-3.5, 23.5), xlabel="G3-W3 − G3-W2 (yüzde puan)")
    legend(fig, [plt.Line2D([], [], color=DARK, marker="o", lw=2, label="Ölçülen fark ve %95 aralık"),
                 plt.Line2D([], [], color=AI, lw=2, label="Önceden yazılan sınır (ok: istenen yön)")], .93)
    clean(ax)
    return fig


def sources():
    """Ortak eşikte yakalama ve yanlış alarm, küme küme."""
    rates = exam_rates().ai_rate.unstack()
    caught = {"qwen_clean_ai": "Qwen testi", "frontier_ai": "Frontier (2026)", "openfake_still": "OpenFake", "openfake_video": "OpenFake video kareleri",
              "wildaigc_ai": "WildAIGC (internet)", "cocoai_ai": "COCOAI", "genimage_ai": "GenImage"}
    false = {"qwen_clean_real": "Qwen eşleri (ImageNet)", "frontier_real": "Frontier gerçekleri", "docci": "DOCCI",
             "openfake_imagenet": "ImageNet (OpenFake)", "fodb": "FODB telefonları", "wildaigc_real": "WildAIGC (internet)",
             "coco": "MS COCO", "genimage_real": "GenImage gerçekleri", "own_photos": "Kendi 60 fotoğraf"}
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), gridspec_kw=dict(wspace=.62))
    for ax, names, limits, title, label in zip(axes, (caught, false), ((52, 107), (-3, 21)), ("Yapay zekâyı yakalama", "Gerçeğe yanlış alarm"),
                                               ("% (yüksek iyi)", "% (düşük iyi)")):
        dumbbells(ax, names.values(), *(rates.loc[list(names), m] for m in MODELS), limits, title, label)
    model_legend(fig, .95)
    return fig


def small_multiples(height, sharey=True):
    """Altı kümenin 2 × 3 paneli."""
    fig, axes = plt.subplots(2, 3, figsize=(8.4, height), sharex=True, sharey=sharey, gridspec_kw=dict(wspace=.12, hspace=.36))
    for ax, title in zip(axes.flat, PAIRS):
        ax.set_title(title, fontsize=9)
    return fig, zip(axes.flat, PAIRS.values())


def roc():
    """Altı kümede ROC eğrileri, düşük yanlış alarm bölgesi."""
    table, auc, limits = predictions(), read("w3j/w3j_auc.csv").set_index("pair"), frozen()
    fig, panels = small_multiples(5.2)
    for ax, (ai, real, pair) in panels:
        part = table[table.group.isin((ai, real))]
        for key, (_, color, marker) in MODELS.items():
            fpr, tpr, _ = roc_curve(part.y, part[key])
            ax.plot(100 * fpr, 100 * tpr, color=color, lw=2)
            hit = 100 * (part[key] >= limits[key]["comparison_threshold"]).groupby(part.y).mean()
            ax.scatter(hit[0], hit[1], s=42, color=color, marker=marker, edgecolor="white", zorder=4)
        ax.text(19.5, 4, f"AUC {number(auc.loc[pair, 'g3w2'], 2)} → {number(auc.loc[pair, 'g3w3'], 2)}", ha="right", fontsize=8.5)
        ax.set(xlim=(0, 20), ylim=(0, 102))
        clean(ax, "y")
    fig.supxlabel("Gerçeğe yanlış alarm (%), yalnız 0–20 arası", fontsize=9, color=MUTED, y=.02)
    fig.supylabel("Yapay zekâyı yakalama (%)", fontsize=9, color=MUTED, x=.06)
    model_legend(fig, .93)
    return fig


def scores():
    """G3-W3'ün olasılık dağılımı ve sitenin kararsız bölgesi."""
    table, limits = predictions(), frozen()["g3w3"]
    edges = np.linspace(0, 100, 21)
    fig, panels = small_multiples(4.8)
    for ax, (ai, real, _) in panels:
        for group, color, sign in ((ai, AI, 1), (real, REAL, -1)):
            count, _ = np.histogram(100 * probability(table.g3w3[table.group.eq(group)], limits["probability"]), edges)
            ax.bar(edges[:-1], sign * 100 * count / count.sum(), width=5, align="edge", color=color, edgecolor="white", linewidth=.6)
        ax.axvspan(*(100 * probability(limits[k], limits["probability"]) for k in ("lower", "upper")), color=GRID, zorder=0)
        ax.axhline(0, color=MUTED, lw=.8)
        ax.set(xlim=(0, 100), ylim=(-105, 105), yticks=[-100, -50, 0, 50, 100], yticklabels=["100", "50", "0", "50", "100"])
        clean(ax, "y")
    fig.supxlabel("Modelin verdiği yapay zekâ olasılığı (%)", fontsize=9, color=MUTED, y=.01)
    fig.supylabel("Kümedeki görüntülerin payı (%)", fontsize=9, color=MUTED, x=.06)
    legend(fig, patches((("Yapay zekâ görüntüleri (yukarı)", AI), ("Gerçekler (aşağı)", REAL), ("Sitenin kararsız bölgesi", GRID))), .93)
    return fig


def generator_rows(exam_set):
    table = read("w3j/w3j_generators.csv")
    return table[table.exam_set.eq(exam_set)].sort_values("g3w3_recall", ascending=False)


def qwen_models():
    """Qwen sınavındaki 18 üretken model."""
    rows = generator_rows("Q")
    fig, ax = plt.subplots(figsize=(7.2, 5))
    dumbbells(ax, rows.generator, rows.g3w2_recall, rows.g3w3_recall, (68, 103), "Qwen sınavı: 18 üretken model (her biri 200 görüntü)", "Yakalama (%)")
    model_legend(fig, .94)
    return fig


def frontier_models():
    """Frontier'deki 19 yeni araç; beklenti 6'nın hiç görülmemiş modelleri yıldızlı."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from w3j_exam import UNSEEN_MODELS                # torch yükler; yalnız bu şekil için gerekli
    rows, table = generator_rows("S9"), predictions()
    images = table[table.group.eq("frontier_ai")].groupby("model").cluster.nunique()
    labels = [f"{'★ ' if g in UNSEEN_MODELS else ''}{g} ({images[g]})" for g in rows.generator]
    fig, ax = plt.subplots(figsize=(7.2, 5.3))
    dumbbells(ax, labels, rows.g3w2_recall, rows.g3w3_recall, (39, 106), "Frontier: 2026'nın 19 aracı (parantezde farklı görüntü sayısı)",
              "Yakalama (%)")
    model_legend(fig, .94)
    return fig


def older_models():
    """OpenFake (en az 30 görüntü) ve COCOAI araçları."""
    openfake, cocoai = generator_rows("S3").query("n >= 30"), generator_rows("S7")
    names = dict(sdxl="SDXL", sd21="SD 2.1", sd3="SD 3", dalle3="DALL·E 3", midjourney_v6="Midjourney v6")
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.8, 4), gridspec_kw=dict(wspace=.45))
    dumbbells(a, [f"{g} ({n})" for g, n in zip(openfake.generator, openfake.n)], openfake.g3w2_recall, openfake.g3w3_recall, (55, 108),
              "OpenFake (en az 30 görüntü)", "Yakalama (%)")
    dumbbells(b, cocoai.generator.map(names), cocoai.g3w2_recall, cocoai.g3w3_recall, (74, 102), "COCOAI (her biri 7.500)", "Yakalama (%)")
    model_legend(fig, .95)
    return fig


def content():
    """Qwen sınavında içerik türüne göre yakalama."""
    names = {"photo": "Fotoğraf", "design": "Tasarım", "render": "3B görsel", "illustration": "Çizim"}
    rows = read("w3j/w3j_content.csv").set_index("content_domain").loc[list(names)]
    fig, ax = plt.subplots(figsize=(7.2, 2.1))
    dumbbells(ax, names.values(), rows.g3w2, rows.g3w3, (81, 102), "Qwen sınavı: içerik türüne göre", "Yakalama (%)")
    model_legend(fig, .97)
    return fig


def site():
    """Sitenin üç cevabı: gerçek / kararsız / yapay zekâ."""
    rates = exam_rates()
    groups = {"Yapay zekâ görüntülerine verilen cevap": {"qwen_clean_ai": "Qwen testi", "frontier_ai": "Frontier", "openfake_still": "OpenFake",
                                                         "wildaigc_ai": "WildAIGC", "cocoai_ai": "COCOAI", "genimage_ai": "GenImage"},
              "Gerçek görüntülere verilen cevap": {"qwen_clean_real": "Qwen eşleri", "frontier_real": "Frontier", "docci": "DOCCI",
                                                   "wildaigc_real": "WildAIGC", "coco": "MS COCO", "fodb": "FODB telefonları"}}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.8), gridspec_kw=dict(wspace=.42))
    for ax, (title, names) in zip(axes, groups.items()):
        rows = [(g, m) for g in names for m in MODELS]
        labels = [f"{names[g]}   W2" if m == "g3w2" else "W3" for g, m in rows]
        parts = rates.loc[rows, [a[0] for a in ANSWERS]].to_numpy().T
        stacked(ax, labels, parts, [a[2] for a in ANSWERS], (INK,) * 3, minimum=7)
        for k in range(1, len(names)):
            ax.axhline(2 * k - .5, color="white", lw=5)
            ax.axhline(2 * k - .5, color=NEUTRAL, lw=.6)
        ax.set_title(title, pad=8)
        ax.set_xlabel("Görüntülerin yüzdesi")
    legend(fig, patches(a[1:] for a in ANSWERS), .94)
    return fig


def calibration():
    """Modelin söylediği olasılık ile gerçekte olan; gerçek ve yapay zekâ eşit ağırlıklı, 10 aralık."""
    table, limits = predictions(), frozen()
    errors = read("w3j/w3j_calibration.csv").pivot(index="pair", columns="detector", values="ece")
    fig, panels = small_multiples(5.4)
    for (ax, (ai, real, _)), pair in zip(panels, ("qwen", "frontier", "openfake", "wildaigc", "cocoai", "genimage")):
        part = table[table.group.isin((ai, real))]
        weight = (.5 / part.groupby("y").y.transform("size")).to_numpy()
        ax.plot([0, 100], [0, 100], color=MUTED, lw=.9, ls=(0, (3, 3)))
        for key, (_, color, marker) in MODELS.items():
            p = probability(part[key].to_numpy(), limits[key]["probability"])
            bins = np.minimum((10 * p).astype(int), 9)
            mass, count = np.bincount(bins, weight, 10), np.bincount(bins, minlength=10)
            shown = count >= 20                       # 20'den az görüntülü aralık çizilmez
            said, seen = (100 * np.bincount(bins, weight * v, 10)[shown] / mass[shown] for v in (p, part.y))
            ax.plot(said, seen, color=color, marker=marker, ms=6, mec="white", mew=.8, lw=1.6)
        ax.text(98, 4, f"Hata {number(errors.loc[pair, 'g3w2'])} → {number(errors.loc[pair, 'g3w3'])}", ha="right", fontsize=8.5)
        ax.set(xlim=(0, 100), ylim=(0, 102))
        clean(ax, "y")
    fig.supxlabel("Modelin söylediği yapay zekâ olasılığı (%)", fontsize=9, color=MUTED, y=.02)
    fig.supylabel("O aralıkta gerçekten yapay zekâ olanlar (%)", fontsize=9, color=MUTED, x=.06)
    model_legend(fig, .93)
    return fig


def degradations():
    """GenImage resmî testinin bozulmuş halleri: yakalama ve yanlış alarm."""
    table = read("w3j/w3j_degradations.csv")
    table["view"] = table.view.str.removeprefix("g6_")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 5.8), gridspec_kw=dict(wspace=.06))
    for ax, column, limits, title in zip(axes, ("recall", "fpr"), ((62, 106), (-5, 34)), ("Yapay zekâyı yakalama (%)", "Gerçeğe yanlış alarm (%)")):
        values = table.pivot(index="view", columns="detector", values=column).loc[list(DEGRADED_VIEWS)]
        dumbbells(ax, DEGRADED_VIEWS.values(), values.g3w2, values.g3w3, limits, title, "")
    axes[1].set_yticklabels([])
    model_legend(fig, .93)
    return fig


def sharing():
    """Paylaşım ve küçültmenin etkisi: Qwen, Frontier ve FODB telefonları."""
    table, limits = predictions(), frozen()
    hits = pd.DataFrame({m: 100 * (table[m] >= limits[m]["comparison_threshold"]) for m in MODELS})
    rates = hits.groupby([table.group, table.variant]).mean()
    panels = (
        ("Qwen: yakalama", {("qwen_clean_ai", "clean"): "Özgün", ("qwen_jpeg50_ai", "jpeg50"): "JPEG 50",
                            ("qwen_scale384_ai", "scale384"): "384 piksele\nküçültme"}, (83, 101)),
        ("Frontier: yakalama", {("frontier_ai", "original"): "Özgün", ("frontier_ai", "reshared"): "Yeniden\npaylaşılmış",
                                ("frontier_ai", "whatsapp"): "WhatsApp", ("frontier_ai", "instagram"): "Instagram"}, (58, 100)),
        ("FODB telefonları: yanlış alarm", {("fodb", f"fodb_{k}"): v for k, v in dict(
            orig="Özgün", whatsapp="WhatsApp", instagram="Instagram", facebook="Facebook", telegram="Telegram", twitter="Twitter").items()}, (-2, 8)))
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.7), gridspec_kw=dict(wspace=.5))
    for ax, (title, names, window) in zip(axes, panels):
        values = rates.loc[list(names)]
        dumbbells(ax, names.values(), values.g3w2, values.g3w3, window, title, "%")
    model_legend(fig, .98)
    return fig


def s2():
    """S2: 78 Seedream görüntüsü ve 40 gerçek fotoğraf, sitenin üç cevabı (görüntü sayısı)."""
    rates = exam_rates()
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 2.7), gridspec_kw=dict(hspace=.6))
    for ax, group, title, total in zip(axes, ("s2_ai", "s2_real"), ("78 Seedream görüntüsü", "40 gerçek fotoğraf"), (78, 40)):
        rows, left = set_rows(ax, [MODELS[m][0] for m in MODELS]), np.zeros(2, int)
        for column, _, color in ANSWERS:
            counts = np.array([round(rates.loc[(group, m), column] * total / 100) for m in MODELS])
            ax.barh(rows, counts, left=left, height=.72, color=color, edgecolor="white", linewidth=1.6)
            for y, start, count in zip(rows, left, counts):
                if count:
                    ax.text(start + count / 2, y, count, ha="center", va="center", fontsize=8.5)
            left = left + counts
        ax.set(xlim=(0, total), xticks=[])
        ax.set_title(title)
        ax.spines[:].set_visible(False)
    legend(fig, patches(a[1:] for a in ANSWERS), 1.0)
    return fig


def flips():
    """Kararı değişen görüntüler: Net farkın içindeki düzelen ve bozulan payı (ortak eşik)."""
    names = {"qwen_clean_ai": "Qwen testi", "frontier_ai": "Frontier", "openfake_still": "OpenFake", "wildaigc_ai": "WildAIGC",
             "cocoai_ai": "COCOAI", "genimage_ai": "GenImage", "qwen_clean_real": "Qwen eşleri", "frontier_real": "Frontier", "docci": "DOCCI",
             "fodb": "FODB telefonları", "wildaigc_real": "WildAIGC", "coco": "MS COCO"}
    table, limits = predictions(), frozen()
    old, new = ((table[m] >= limits[m]["comparison_threshold"]).eq(table.y.eq(1)) for m in MODELS)      # karar doğru mu?
    share = pd.DataFrame(dict(fixed=100 * (new & ~old), broken=100 * (old & ~new))).groupby(table.group).mean().loc[list(names)]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.8), gridspec_kw=dict(wspace=.45))
    for ax, part, title in zip(axes, (share.iloc[:6], share.iloc[6:]), ("Yapay zekâ görüntüleri", "Gerçek görüntüler")):
        rows = set_rows(ax, [names[g] for g in part.index])
        ax.barh(rows, part.fixed, height=.6, color=DARK)
        ax.barh(rows, -part.broken, height=.6, color=AI)
        for y, fixed, broken in zip(rows, part.fixed, part.broken):
            ax.text(fixed + .25, y, number(fixed), va="center", fontsize=8)
            ax.text(-broken - .25, y, number(broken), va="center", ha="right", fontsize=8)
        ax.axvline(0, color=MUTED, lw=.9)
        ax.set(xlim=(-7, 15), xticks=[-5, 0, 5, 10], xticklabels=["5", "0", "5", "10"], xlabel="Görüntülerin yüzdesi")
        ax.set_title(title, pad=8)
        clean(ax)
    legend(fig, patches((("Yanlıştı, doğru oldu", DARK), ("Doğruydu, yanlış oldu", AI))), .97)
    return fig


# --- Jürinin iki testi (22–23, docs/w3m_results.md) ---

def patch_shuffle():
    """T1: Parçalar karıştırılınca sitenin "yapay zekâ" cevabı."""
    table = read("w3m/w3m_t1.csv").set_index(["detector", "y", "view"]).sort_index()
    views = {"clean": "Özgün", "t1_ps128": "128", "t1_ps64": "64", "t1_ps32": "32", "t1_ps16": "16"}
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), gridspec_kw=dict(wspace=.25))
    panels = ((0, "site_ai", "Gerçeğe yanlış alarm (%)", (-4, 100), -1), (1, "site_ai", "Yapay zekâyı yakalama (%)", (-4, 112), 0),
              (1, "auc", "Ayırma gücü (AUC)", (70, 102), 1))
    for ax, (y, column, title, limits, side) in zip(axes, panels):      # side: üstteki sayı çizginin hangi yanında
        values = {m: table.loc[(m, y)].loc[list(views), column] for m in MODELS}
        for key, (_, color, marker) in MODELS.items():
            ax.plot(range(len(views)), values[key], color=color, marker=marker, ms=7, mec="white", lw=2)
        for x in (3, 4):
            for key, other, ink in (("g3w2", "g3w3", MUTED), ("g3w3", "g3w2", INK)):
                value, up = values[key].iloc[x], 1 if values[key].iloc[x] > values[other].iloc[x] else -1
                place = {-1: "right", 0: "center", 1: "left"}[side * up]
                ax.annotate(number(value), (x, value), xytext=(8 * side * up, 8 * up), textcoords="offset points", ha=place, va="center",
                            fontsize=8, color=ink, fontweight="bold" if key == "g3w3" else "normal")
        ax.set(xticks=range(len(views)), xticklabels=views.values(), xlim=(-.35, 4.8), ylim=limits, xlabel="Parça boyu (piksel)")
        ax.set_title(title)
        clean(ax, "y")
    model_legend(fig, .98)
    return fig


def color_match():
    """T2: Aynı görüntünün gerçek, VAE'den geçmiş ve renkleri eşitlenmiş hallerine verilen "yapay zekâ" cevabı."""
    names = {"R": "Gerçek", "R_kanalF": "Gerçek + sahtenin tonları", "R_b16F": "Gerçek + sahtenin renkleri (16 px blok)", "F": "Sahte (VAE)",
             "F_kanal": "Sahte + gerçeğin tonları", "F_b16": "Sahte + gerçeğin renkleri (16 px blok)"}
    table = read("w3m/w3m_t2.csv").pivot(index="view", columns="detector", values="site_ai").loc[list(names)]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    dumbbells(ax, names.values(), table.g3w2, table.g3w3, (-2, 22), "Sitenin “yapay zekâ” dediği pay (1.000 çift)", "%")
    ax.axhline(2.5, color=NEUTRAL, lw=.8)
    model_legend(fig, .96)
    return fig


def regenerated():
    """Yeni T2: Fotoğrafı yeniden üretme gücüne göre, üç renk işleminden önce ve sonra "yapay zekâ" cevabı."""
    rate = read("w3n/w3n_rates.csv").query("detector == 'g3w3'").set_index("view").site_ai
    strengths = (0, 30, 50, 70, 100)
    before = [rate[f"F{s}"] for s in strengths]
    panels = (("tone", "Gerçeğin tonları verilince"), ("block", "Küçük bloklarda gerçeğin\nrenkleri verilince"), ("gray", "Siyah beyaza çevrilince"))
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.3), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, (kind, title) in zip(axes, panels):
        after = [rate[f"F{s}_{kind}"] for s in strengths]
        control = [rate["R_gray"] if kind == "gray" else rate[f"R_{kind}_F{s}"] for s in strengths]
        ax.plot(strengths, control, color=REAL, marker="s", ms=5, mec="white", lw=1.6, ls="--")
        ax.plot(strengths, before, color=LIGHT, marker="o", ms=8, mec="white", lw=2.4)
        ax.plot(strengths, after, color=DARK, marker="D", ms=6.5, mec="white", lw=2)
        for x, old, new in zip(strengths, before, after):
            peak = new > after[-1] + 20                 # tepe noktasının sayısı altına, ötekilerinki sağına
            if x >= 30:
                ax.annotate(number(old), (x, old), xytext=(-4, 7), textcoords="offset points", ha="right", fontsize=8, color=MUTED)
                ax.annotate(number(new), (x, new), xytext=(0, -19) if peak and x == 70 else (5, -13), textcoords="offset points",
                            ha="center" if peak and x == 70 else "left", fontsize=8, color=INK,
                            fontweight="bold" if x == 50 else "normal")
        ax.set(xticks=strengths, xlim=(-6, 116), ylim=(-4, 112), yticks=range(0, 101, 20), xlabel="Yeniden üretme gücü (%)")
        ax.set_title(title)
        clean(ax, "y")
    axes[0].set_ylabel("“Yapay zekâ” cevabı (%)")
    legend(fig, markers((("Üretim", LIGHT, "o"), ("Üretim, işlemden sonra", DARK, "D"), ("Gerçek, aynı işlemden sonra", REAL, "s"))), 1.04)
    return fig


def regenerated_answers():
    """Yeni T2: Sitenin üç cevabı; solda tonlara dokunulmadan, sağda tonlar eşitlenince."""
    rates = read("w3n/w3n_rates.csv").query("detector == 'g3w3'").set_index("view")
    strengths = (0, 30, 50, 70, 100)
    labels = ["Gerçek fotoğraf", *(f"Güç %{s}" for s in strengths)]
    panels = (("Dokunulmamış", ["R", *(f"F{s}" for s in strengths)]),
              ("Tonlar eşitlenince", ["R_tone_F50", *(f"F{s}_tone" for s in strengths)]))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3), sharey=True, gridspec_kw=dict(wspace=.06))
    for ax, (title, views) in zip(axes, panels):
        stacked(ax, labels, rates.loc[views, [a[0] for a in ANSWERS]].to_numpy().T, [a[2] for a in ANSWERS], (INK,) * 3, minimum=7)
        ax.axhline(4.5, color=MUTED, lw=.8)
        ax.set_title(title, pad=8)
        ax.set_xlabel("Görüntülerin yüzdesi (300 fotoğraf)")
    legend(fig, patches(a[1:] for a in ANSWERS), .98)
    return fig


def regenerated_changes():
    """Yeni T2, %50 güç: Her işlemin cevabı ne kadar oynattığı, %95 aralık ve önceden yazılan ±5 puan bandı."""
    table = read("w3n/w3n_differences.csv").query("detector == 'g3w3'").set_index("view")
    rows = {"F50_tone": "Üretim + gerçeğin tonları", "F50_gray": "Üretim, siyah beyaz", "F50_block": "Üretim + gerçeğin renkleri (16 px blok)",
            "R_tone_F50": "Gerçek + üretimin tonları", "R_gray": "Gerçek, siyah beyaz", "R_block_F50": "Gerçek + üretimin renkleri (16 px blok)"}
    fig, ax = plt.subplots(figsize=(7.4, 3.1))
    ax.axvspan(-5, 5, color=GRID, alpha=.6, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=.9, zorder=1)
    for y, view in zip(set_rows(ax, rows.values()), rows):
        change, low, high = table.loc[view, ["change", "low", "high"]].astype(float)
        color = REAL if view.startswith("R") else DARK
        ax.plot([low, high], [y, y], color=color, lw=2.2, solid_capstyle="round", zorder=2)
        ax.scatter(change, y, s=52, color=color, edgecolor="white", zorder=3)
        ax.text(*((low - 1, y) if change < 0 else (high + 1, y)), signed(change), va="center", ha="right" if change < 0 else "left", fontsize=8.5, fontweight="bold")
    ax.axhline(2.5, color=NEUTRAL, lw=.8)
    ax.set(xlim=(-34, 38), xlabel="“Yapay zekâ” cevabındaki değişim (yüzde puan)")
    legend(fig, [plt.Line2D([], [], color=DARK, marker="o", lw=2, label="Üretim"), plt.Line2D([], [], color=REAL, marker="o", lw=2, label="Gerçek"),
                 *patches((("±5 puan bandı (önceden yazıldı)", GRID),))], .93)
    clean(ax)
    return fig


def regenerated_models():
    """Yeni T2: G3-W2 ile G3-W3, tonlara dokunulmadan ve tonlar eşitlenince."""
    table = read("w3n/w3n_rates.csv").pivot(index="view", columns="detector", values="site_ai")
    strengths = (0, 30, 50, 70, 100)
    labels = ["Gerçek fotoğraf", *(f"Güç %{s}" for s in strengths)]
    panels = (("Dokunulmamış", ["R", *(f"F{s}" for s in strengths)]), ("Tonlar eşitlenince", ["R_tone_F50", *(f"F{s}_tone" for s in strengths)]))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, (title, views) in zip(axes, panels):
        dumbbells(ax, labels, table.g3w2[views], table.g3w3[views], (-10, 112), title, "“Yapay zekâ” cevabı (%)")
        ax.set_xticks(range(0, 101, 20))
    model_legend(fig, .98)
    return fig


def damaged_answers():
    """Bozulmuş görüntülerde sitenin "yapay zekâ" cevabı: solda yanlış alarm, sağda yakalama."""
    views = {"clean": "Temiz", "g6_web": "Web zinciri", "g6_jpeg40": "JPEG 40", "g6_webp50": "WebP 50", "g6_scale0p25": "Küçültme ×0,25",
             "g6_blur2": "Bulanıklık σ 2", "g6_blur3": "Bulanıklık σ 3", "g6_blur5": "Bulanıklık σ 5", "g6_noise0p005": "Gürültü 0,005",
             "g6_noise0p01": "Gürültü 0,01", "g6_chain5": "Karışık zincir 5"}
    table = read("w3o/w3o_degradations.csv").pivot(index=["y", "view"], columns="detector", values="site_ai")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True, gridspec_kw=dict(wspace=.06))
    for ax, y, limits, title in zip(axes, (0, 1), ((-4, 32), (54, 106)), ("Gerçeğe yanlış “yapay zekâ”", "Yapay zekâyı yakalama")):
        part = table.loc[y].loc[list(views)]
        dumbbells(ax, views.values(), part.g3w2, part.g3w3, limits, title, "Görüntülerin yüzdesi")
    model_legend(fig, .95)
    return fig


def size_control():
    """WildAIGC: yalnız boyutla, modelle ve boyutu yakın görüntüler içinde modelle ayırma gücü."""
    table = read("w3o/w3o_size.csv").query("detector == 'g3w3'").set_index("side")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.3), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, side, title in zip(axes, ("short", "long"), ("Boyut ölçüsü: Kısa kenar", "Boyut ölçüsü: Uzun kenar")):
        row = table.loc[side]
        names = ("Yalnız boyuta bakan kural", "G3-W3, bütün görüntüler", "G3-W3, boyutu yakın görüntüler")
        for y, value, color in zip(set_rows(ax, names), (row.size_only_auc, row.overall_auc, row.within_auc), (NEUTRAL, MIDDLE, DARK)):
            ax.scatter(value, y, s=62, color=color, edgecolor="white", zorder=3)
            ax.text(value, y + .24, number(value), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.plot([row.within_low, row.within_high], [0, 0], color=DARK, lw=2.2, solid_capstyle="round")
        ax.set(xlim=(48, 92), ylim=(-.5, 2.75), xlabel="AUC (50 = yazı tura)")
        ax.set_title(title, pad=8)
        clean(ax)
    return fig


def shared_copies():
    """Frontier: özgün dosya ve üç paylaşım kopyasında sitenin "yapay zekâ" cevabı."""
    names = {"original": "Özgün dosya", "whatsapp": "WhatsApp", "instagram": "Instagram", "reshared": "Yeniden paylaşım"}
    table = read("w3o/w3o_copies.csv").pivot(index=["y", "copy"], columns="detector", values="site_ai")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.3), sharey=True, gridspec_kw=dict(wspace=.06))
    for ax, y, limits, title in zip(axes, (0, 1), ((-1, 11), (64, 86)), ("Gerçeğe yanlış “yapay zekâ”", "Yapay zekâyı yakalama")):
        part = table.loc[y].loc[list(names)]
        dumbbells(ax, names.values(), part.g3w2, part.g3w3, limits, title, "Görüntülerin yüzdesi")
    model_legend(fig, .98)
    return fig


FIGURES = (data, matching, shortcuts, choices, qwen_share, encoders, family_out,
           expectations, sources, roc, scores, qwen_models, frontier_models, older_models, content, site, calibration, degradations, sharing, s2, flips,
           patch_shuffle, color_match, regenerated, regenerated_answers, regenerated_changes, regenerated_models,
           damaged_answers, size_control, shared_copies)


def main():
    setup()
    OUT.mkdir(exist_ok=True)
    wanted = set(sys.argv[1:])
    if unknown := wanted - {f.__name__ for f in FIGURES}:
        raise SystemExit(f"Böyle bir şekil yok: {', '.join(sorted(unknown))}")
    for order, draw in enumerate(FIGURES, start=1):
        if not wanted or draw.__name__ in wanted:
            fig = draw()
            turkish_ticks(fig)
            path = OUT / f"{order:02d}_{draw.__name__}.png"
            fig.savefig(path)
            plt.close(fig)
            print(f"Yazıldı: {path.name}")


if __name__ == "__main__":
    main()
