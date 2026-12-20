# Sonuçları doğrulama ve yeniden üretim

[Proje](../README.md) · [Deneylerin yorumu](experiments.md) · [Model kartı](model_card_g3w3.md)

## Hangi dosyalara ihtiyacım var?

| Hedef | Gerekli kaynaklar | İşlem |
|---|---|---|
| Raporlanan sayıları kontrol etmek | Git'teki CSV ve JSON dosyaları, Python | Aşağıdaki kısa örnek |
| Tek fotoğrafı incelemek | Realis ortamı, DINOv3 ve G3-W3 ağırlıkları | [Kurulum](setup.md) |
| Üç referans görüntüyü API'den doğrulamak | Yukarıdakilere ek olarak üç GenImage dosyası ve test paketleri | [Test rehberi](testing.md) |
| Hazır özelliklerle sınavı yeniden hesaplamak | G3, G4, G3-W ve G3-W2 ağırlıkları, kalibrasyonlar, ilgili özellik matrisleri ve satır listeleri | [Sınav betiği](../experiments/g3w/final_exam.py) |
| G3-W2'yi yeniden eğitmek | Eğitim ortamı, yerel ve uzak veri kaynakları veya önceden çıkarılmış özellikler, bölme listeleri | Aşağıdaki eğitim sırası |
| G3-W3'ü yeniden eğitmek ve sınavını okumak | Yukarıdakilere ek olarak Qwen-Image-Bench görüntüleri ve GenImage gerçekleri | [Bölüm 4](#4-g3-w3-için-veri-hazırlama-ve-çalışma-sırası) |

**Git kopyasının sınırı.** Depo, kayıtlı sonuçların incelenmesine yeter. Tam eğitim için ham veri, büyük bölme listeleri, model ağırlıkları ve özellik dosyaları ayrıca gerekir. S1 kişisel fotoğrafları dağıtılmadığından farklı bir koleksiyonla elde edilen sonuç yeni bir ölçüm olur. Baştan sona sıfırdan kurulum ve yeniden eğitim doğrulanmış değildir.

## 1. Ağırlık yüklemeden bir tabloyu doğrulama

Aşağıdaki Python kodunu depo kökünde çalıştırın. Yalnız standart kütüphaneyi kullanır. WildAIGC'deki sayıları, raporlanmış oranları örnek sayısıyla çarparak geri hesaplar.

```python
import csv
from pathlib import Path

path = Path("results/g3w3/w3j/w3j_rates.csv")
with path.open(encoding="utf-8", newline="") as stream:
    rows = {row["group"]: row for row in csv.DictReader(stream) if row["detector"] == "g3w3"}

for name in ("wildaigc_real", "wildaigc_ai"):
    row = rows[name]
    count = int(row["n"])
    decisions = [
        round(count * float(row["site_" + key]) / 100)
        for key in ("real", "unsure", "ai")
    ]
    assert sum(decisions) == count
    print(name, decisions)
```

Beklenen sıra gerçek, kararsız ve YZ'dir.

```text
wildaigc_real [453, 112, 73]
wildaigc_ai [155, 121, 324]
```

Bu yöntem bu iki satırdaki yuvarlama hassasiyeti için uygundur. Büyük kümelerde yuvarlanmış yüzdelerden kesin sayılara geri dönmek her zaman mümkün olmaz.

## 2. Hangi notebook ne işe yarıyor?

Numaralar tarihsel çalışma sırasını gösterir. Bütün defterleri peş peşe çalıştırmak gerekmez. Bazı hücreler yerel sürücü yolları, veri indirmeleri ve uzun hesaplamalar içerir. İlk hücredeki `ROOT`, çekirdek ve çıktı klasörlerini inceleyin. `paths.local.yaml` yalnız [merkezî yapılandırmayı](../src/config.py) kullanan kodları etkiler.

| Defterler | Amaç ve beklenen çıktı |
|---|---|
| [01](../notebooks/01_jpeg96_compression.ipynb), [02](../notebooks/02_data_audit.ipynb) | GenImage JPEG Q96 hazırlığı, sayım, boyut ve kalite denetimleri |
| [03](../notebooks/03_build_fitdev.ipynb), [04](../notebooks/04_noise_findings.ipynb), [06](../notebooks/06_build_mini_v2.ipynb) | Eski fit/dev denemesi, gürültü ve kopya incelemesi, mini v2 ayrımı. 03 tarihsel kayıttır. |
| [07](../notebooks/07_s1c_metadata_baseline.ipynb), [08](../notebooks/08_feature_extraction.ipynb), [09](../notebooks/09_first_lr.ipynb), [10](../notebooks/10_selection_protocol.ipynb) | Dosya bilgileriyle başlangıç karşılaştırması, özellik çıkarımı, ilk lojistik regresyon ve seçim protokolü |
| [11](../notebooks/11_watermark_check.ipynb), [12](../notebooks/12_cocoai_metadata.ipynb), [13](../notebooks/13_q96_only.ipynb), [14](../notebooks/14_learning_curve.ipynb) | Filigran, COCOAI bilgileri, sıkıştırma kontrolü ve öğrenme eğrisi |
| [15](../notebooks/15_g8_1_preprocess.ipynb), [16](../notebooks/16_s1_format.ipynb), [17](../notebooks/17_augmentation.ipynb) | Ön işleme, dosya biçimi ve veri artırma karşılaştırmaları |
| [18](../notebooks/18_g1.ipynb), [19](../notebooks/19_learning_curve_v2.ipynb), [20](../notebooks/20_lc_multigen_mini.ipynb), [21](../notebooks/21_g2_preselection.ipynb) | Tek kaynaklı G1, veri miktarının etkisi ve G2 ön seçimi |
| [22](../notebooks/22_g2_g3.ipynb), [23](../notebooks/23_g4.ipynb) | Bir üretken modeli dışarıda bırakma, tüm modellerle eğitim ve kaynak tanıma |
| [24](../notebooks/24_g5.ipynb), [25](../notebooks/25_g6.ipynb), [26](../notebooks/26_t2.ipynb) | COCOAI, bozulma ve parça karıştırma deneyleri, eşleştirilmiş renk incelemesi |
| [27](../notebooks/27_g7.ipynb), [28](../notebooks/28_g7b.ipynb), [29](../notebooks/29_g7c.ipynb), [30](../notebooks/30_g7d.ipynb) | Kalibrasyon, G4 ikinci sinyali, WildAIGC ve çözünürlük incelemesi |
| [31](../notebooks/31_xai.ipynb), [32](../notebooks/32_evidence_card.ipynb) | Katkı haritası denetimleri ve eski kanıt kartı. 32 için uyumlu kod sürümü `157e92d`. |

Güncel web modelinin giriş noktası [Analyzer](../src/app/analyze.py) sınıfıdır. Eski kartı yeniden çalıştırmak güncel tahmini üretmez.

## 3. G3-W2 için veri hazırlama ve çalışma sırası

Aşağıdaki işlemler araştırma ortamı içindir. Komutlar depo kökünde ayrı bir deney kopyasında kullanılmalıdır. Önceden hazırlanmış dosyalarınız varsa üretim adımlarını tekrar çalıştırmadan önce mevcut liste ve özellikleri inceleyin. Bazı hazırlık betikleri aynı adla çıktı yazar.

### A. Kaynakları ve satırları eşleştirin

1. [Kurulumdaki](setup.md) yol kuralına göre veri kökünü seçin. `requirements/train.txt` eğitim paketlerini tanımlar. İlk notebook'lardaki özel ortamlar ve T2 için ek bağımlılıklar bulunabilir.
2. GenImage için 18 ve 22 numaralı defterlerdeki bölme ve seçim adımlarını inceleyin. `configs/splits/v2_g1.csv`, `v2_g2.csv` ve `v2_val.csv` Git dışında kalır. [Seçim listesi](../configs/splits/v2_val_sel.csv) Git'tedir.
3. [Yerel listeler](../experiments/g3w/build_manifests.py) OpenFake, FODB, Reddit geliştirme ve GenImage alt kümelerini tanımlar. [Uzak listeler](../experiments/g3w/build_remote_manifests.py) kaynak deposu, revizyon, dosya ve satır konumlarını taşır. Bunları yeniden oluşturmak ek etiket dosyaları gerektirir.
4. [G3-W listelerini](../results/g3w/) ve [dışlama anahtarlarını](../results/g3w/excluded_keys_g3w2.json) birlikte kullanın. Bir dosya listesi üzerinde sıralama yaparsanız aynı satırdaki özellik ve etiket eşleşmesi bozulabilir.

### B. Görüntüleri özelliklere dönüştürün

Ana hat `features/dinov3_l16/rc256/` altında görünüm ve bölüme göre saklanır. Örneğin `jpeg_only/train_v2` eğitim verisini, `clean/test_official` resmî sınavı taşır. [Ana özellik çıkarımı](../src/features/extract.py) ve [G3-W yükleyicisi](../experiments/g3w/common.py) beklenen dosya biçimlerini gösterir.

Ek kümeler için örnek komutlar aşağıdadır. İlk komut yerel görüntüleri kullanır. İkinci komut uzak kaynağa erişir ve veri aktarır. Bu iki komut tek başına tüm eğitimin girdilerini oluşturmaz.

```powershell
python -I experiments/g3w/extract_features.py openfake_train
python -I experiments/g3w/extract_remote.py reddit_train
```

`features/g3w/` altındaki matrislerin boyutları ve görünüm sıraları yanlarındaki JSON kayıtlarıyla eşleşmelidir. `genimage_64k`, `genimage_rest_crop` ve `genimage_rest_rotate` birlikte 256.000 ikinci görünümü kapsar. `modern_train`, `phone_train` ve `reddit_train` ek kaynaklardır. Geliştirme için `reddit_dev`, `openfake_dev` ve `fodb_dev` ayrıca gerekir.

[Yakın kopya taraması](../experiments/g3w/near_duplicates.py) benzerlik adaylarını belirler. Orijinal S1 koleksiyonunu kullananlar için [yerel fotoğraf kaydı](../experiments/g3w/own_photos.py) yalnız doğrulanmış özgün sırayla bir kez oluşturulur. Bu kayıt Git'e eklenmez.

### C. Model seçimi ve eğitim

[Artırma taraması](../experiments/augmentation_scan/) ve [karşılaştırma betikleri](../experiments/g3w/train_mlp_arms.py) geliştirme kararlarının geçmişini verir. Seçilmiş `B2t` kolunu yeniden eğitmek için [tur sayısı](../results/g3w/mlp_epochs.json), [eğitim matrisi](../experiments/g3w/train_final.py) ve [beş ağın tarifi](../experiments/g3w/train_final_mlp.py) birlikte kullanılır.

```powershell
python -I experiments/g3w/train_final_mlp.py B2t
python -I experiments/g3w/freeze_g3w2.py
```

İlk komut GPU üzerinde eğitim yapar. İkincisi geliştirme skorlarından eşikleri ve kalibrasyonu hesaplar. Mevcut ağırlık veya eşik dosyası varsa ilgili komut durur. Git kopyasında özgün eşik dosyası zaten vardır. Yeni deney için ayrı bir sonuç dizini hazırlayın ve gerekli girdi listelerini oraya alın. Eski ağırlıkların veya eşiklerin üzerine yazmayın. Yeni eğitimden çıkan SHA-256, kullanılan donanım ve ortam nedeniyle farklı olabilir. Özgün eşik dosyası yalnız eşleşen ağırlıkla kullanılmalıdır.

### D. Değerlendirme

Üçlü karşılaştırma için G3 ve G3-W2 yanında G3-W, G4 ve bunların ilgili kalibrasyon dosyaları da gereklidir. `dry_run` geliştirme görüntülerini puanlar ve resmî testin satır sayısını kontrol eder. Resmî test için yeni bir sonuç tablosu üretmez.

```powershell
python -I experiments/g3w/final_exam.py dry_run
```

[Tam sınav](../experiments/g3w/final_exam.py) S1 ve S3–S9 gruplarını kabul eder. S2 bu sürümde yoktur. Hazır sonuçları okumak için sınavı yeniden çalıştırmaya gerek yoktur. [Tamamlayıcı betik](../experiments/g3w/followup_g5_g6_g7.py) G5 ölçek etkisini, G6 kararlarını, T1–T2'yi ve G7 kalibrasyonunu inceler. [Ağ sayısı deneyi](../experiments/g3w/ensemble_size.py) ayrı ağlar kullanır.

## 4. G3-W3 için veri hazırlama ve çalışma sırası

G3-W3, G3-W2'nin eğitim verisine Qwen-Image-Bench görüntülerini ve eşleştirilmiş gerçekleri ekler. Bu yüzden bölüm 3'teki özellikler de gerekir. Aşağıdaki sıra yalnız son modele giden yolu verir; seçim deneyleri kendi belgelerindedir. Bütün komutlar depo kökünde çalışır. `--project`, veri kökünü gösterir. Sıfırdan tam tekrar denenmedi.

| Adım | Ne yapar? | Komutlar |
|---|---|---|
| W3-A | Qwen görüntülerinin envanteri ve denetimi | [w3a_inventory.md](w3a_inventory.md) |
| W3-B | Kullanılmamış GenImage gerçeklerinden aday havuzu, kopya taraması | [w3b_candidate_pool.md](w3b_candidate_pool.md) |
| W3-C | İstem bölmesi (600 / 100 / 100 / 200), DINOv3 ile içerik eşleştirme (M2) | [w3c_matching.md](w3c_matching.md) |
| W3-D | PNG görüntüleri gerçeklerin JPEG profiliyle kaydetme (D1). Test bölümü değişmez. | [w3d_technical_bias.md](w3d_technical_bias.md) |
| W3-E, F, G, H | Artırma, eşleştirme, ağırlık ve omurga seçimi | [Artırma](w3e_augmentation.md) · [Eşleştirme](w3f_results.md) · [Artırma sonuçları](w3g_results.md) · [Ağırlık](w3h_results.md) · [Omurga](w3h_wide_results.md) |
| W3-I | Tam eğitim ve eşiklerin dondurulması | Aşağıda |
| W3-J | Kilitli sınav | Aşağıda |

W3-F'nin 200 istemlik pilot özellikleri W3-I'da yeniden kullanılır. Bu yüzden W3-F'nin çıkarım adımı atlanamaz.

```powershell
python experiments/g3w3/w3i_extract.py --repo . --project "D:/Bitirme Projesi"
python experiments/g3w3/w3i_train.py train
python experiments/g3w3/w3i_train.py validate
```

İlk komut Qwen eğitim bölümünün özelliklerini çıkarır ve yarıda kalırsa sürer. İkincisi beş ağı eğitir. Üçüncüsü eşikleri geliştirme verisinden hesaplayıp `w3i_frozen.json` dosyasına yazar. Bölüm 3'teki uyarı burada da geçerlidir: Var olan ağırlık ve eşik dosyalarının üzerine yazmayın, yeni deney için ayrı bir kopya kullanın.

**Sınav.** G3-W3'ün sınavı 19 Aralık 2026'da bir kez koşuldu. Betik ikinci kez çalışmaz. `dry_run` yalnız kodu denetler ve G3-W3'ü sınav verisinde puanlamaz.

```powershell
python experiments/g3w3/w3j_exam.py dry_run
```

**Sınavdan sonraki ölçümler.** Hepsi betimleyicidir; model ve eşikler bunlara göre değişmedi. Sonuç kaydı (`*_run.json`) varsa ölçüm betikleri yeniden koşmaz.

| Ölçüm | Betik | Sonuç |
|---|---|---|
| Jürinin iki testi (T1, T2) | `w3m_jury_tests.py` | [w3m_results.md](w3m_results.md) |
| Yeni T2, SD 1.5 ile yeniden üretim | `w3n_generate.py full`, `w3n_measure.py views`, `w3n_measure.py` | [w3n_results.md](w3n_results.md) |
| Bozulma, boyut, paylaşım, kalibrasyon | `w3o_missing_parts.py` | [w3o_results.md](w3o_results.md) |
| Kayıtlı sonuçlardan bütün şekiller | `w3l_figures.py` | [Şekiller](../results/g3w3/figures/) |

Betikler `experiments/g3w3/` klasöründedir. Şekil betiği model çalıştırmaz ve yalnız depodaki sonuç dosyalarını okur.

## 5. Sık karşılaşılan durumlar

| Belirti | İlk kontrol |
|---|---|
| Sayfa açılıyor ama analiz başlamıyor | `GET /api/v1/health` yanıtında `ready` ve `failed` alanlarına, ardından terminaldeki model yükleme mesajına bakın. |
| SHA-256 uyuşmuyor | Ağırlıkla aynı sürüme ait eşik dosyasını bulun. Doğrulamayı kapatmayın. |
| Arayüzde örnekler görünmüyor | [Örnek yollarını](../realis/samples.json) ve `genimage_pool` konumunu kontrol edin. |
| Bir test atlandı | `pytest -rs` ile gerekçesini görün. Gerçek model denetimi ayrıca etkinleştirilir. |
| Bir notebook eski bir adla import yapıyor | Önce defterin tarihine ve arşiv notuna bakın. Statik denetim hücreleri çalıştırmaz. |
| Bir oran beklenenden 100 kat farklı | Tablonun yüzde mi yoksa 0–1 arası oran mı yazdığına bakın. |
