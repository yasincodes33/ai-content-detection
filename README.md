# Yapay Zekâ ile Üretilmiş Görüntü ve Videoların Tespiti

Jeneratörler arası genellenebilirlik analizi ve açıklanabilir web tabanlı tespit sistemi
(Bitirme Projesi, 2026–2027).

Yaklaşım: donuk görüntü backbone'larından (DINOv3-L/16 ana, DINOv2-L/14-reg yedek, CLIP-L/14 taban çizgisi)
katman × havuzlama özellikleri çıkarılır, G3 için standartlaştırma ve lojistik regresyon kullanılır. Realis, G3-W2 ile beş küçük sinir ağının skor ortalamasını kullanır.
Genelleme tek kaynak, çapraz tek kaynak ve jeneratör dışarıda bırakma (LOGO) protokolleriyle ölçülür.

## Yapı
- `configs/`  Yol ayarları (`paths.yaml`) ve bölme manifestleri (`splits/mini_v2.csv`, `splits/fitdev_v1.csv`)
- `src/`
  - `data/`      Dosya listeleme, JPEG başlık analizi, parmak izi (`fingerprint.py`), gürültü bayrakları (`noise.py`), bölmeler (`splits.py`)
  - `features/`  Backbone'lar (`backbones.py`), ön işleme (`preprocess.py`), bozulma görünümleri (`degradations.py`), artırma ve sınama dönüşümleri (`transforms.py`), özellik çıkarımı (`extract.py`)
  - `models/`    Başlıklar: `linear.py` (`fit_head`, C taraması), `logistic.py` (büyük veri için ağırlıklı lojistik regresyon), `mlp.py` (küçük sinir ağı)
  - `eval/`      Ölçütler ve tablolar (`metrics.py`), genelleme protokolleri (`protocols.py`)
  - `explain/`   Kanıt kartı (`card.py`), iki dilli anlatım (`wording.py`), katkı haritası (`patch_map.py`, `patches.py`)
  - `app/`       Görüntü → kanıt kartı (`analyze.py`); sitenin modele açılan kapısı
- `experiments/`  Not defteri dışında koşulan deneyler: `augmentation_scan/` (artırma taraması, §8.34) ve `g3w/` (yeni veriyle eğitilen model, §8.35–8.36)
- `realis/`  Web sitesi (ayrıntı: `realis/README.md`)
- `notebooks/`
  - `01_jpeg96_compression`  Havuzun JPEG Q96'ya sıkıştırılması
  - `02_data_audit`          Veri denetimi ve sıkıştırma boyut analizi
  - `03_build_fitdev`        fit/dev v1 bölmesi (emekli, kayıt için)
  - `04_noise_findings`      Kopya, sızıntı, SD ikizi ve etiket hatası bulguları; karantina
  - `06_build_mini_v2`       mini_v2 bölmesi (jeneratör başına fit 4k+4k, dev 1k+1k, test 1k+1k)
  - `07_s1c_metadata_baseline`  Yalnızca dosya bilgisiyle ayırt edilebilirlik (S1-c)
  - `08_feature_extraction`  Mini set özellikleri (3 backbone × fit/dev/test)
  - `09_first_lr`            İlk LR: çok kaynaklı ve SD1.4 tek kaynaklı tablolar, gerçek bayrak analizi
  - `10_selection_protocol`  Katman/havuzlama seçim protokolü (E1 LOGO, E1b çapraz matris, E3 birleşimler)
- `results/`  Tablolar (`first_lr/`, `selection/`, `noise/`, kök dizindeki veri denetimi tabloları) ve tez figürleri (`figures/`); her tablonun yanında deney kartı (`.json`)
- `docs/data_card.md`  Veri kartı
- `tests/`  Duman testleri (`pytest`; site testleri `realis/test_realis.py`, sitenin kendi ortamıyla); her push'ta GitHub Actions ile flake8 sözdizimi kontrolüyle birlikte çalışır (`.github/workflows/ci.yml`, `requirements-ci.txt`; torch ve veri gerektirmez)
- `features/`, `data/`  Git'e girmez (özellikler: `features/<backbone>/<ön işleme>/<görünüm>/<bölüm>/`)

Kodda tanımlayıcılar, dosya ve sütun adları İngilizce; yorumlar, docstring'ler ve ekran mesajları Türkçedir
(`tests/test_naming.py` denetler).

## Web sitesi (Realis)

[Kurulum, model dosyaları ve çevrimdışı kontrol](docs/setup.md)

`realis/Realis.bat` dosyasına çift tıklanır (ilk kurulum: `realis/README.md`); site kendi penceresinde açılır. Yalnız bu bilgisayardan
erişilir, yüklenen fotoğraf diske yazılmaz ve internete gönderilmez. Türkçe ve İngilizce; JPG, PNG, WebP ve HEIC. Model ile sayfa arasında REST API var (`/api/v1`).

## Veri
İşlenmiş GenImage havuzu varsayılan olarak deponun bir üst klasöründe bulunan `GenImage/*_jpeg96` yolundadır
(sahteler JPEG Q=96 4:4:4, gerçekler byte byte kopya). Mini set `GenImage_mini_v2/`, karantinaya alınan
dosyalar `GenImage_quarantine/` altında. Varsayılan yollar `configs/paths.yaml` içinde. Bu bilgisayara özel değişiklikleri `configs/paths.local.yaml` dosyasına yazın.

## Lisans notu
GenImage CC BY-NC-SA 4.0. Proje ticari olmayan akademik çalışmadır.
