# Yapay Zekâ ile Üretilmiş Görüntü ve Videoların Tespiti

Jeneratörler arası genellenebilirlik analizi ve açıklanabilir web tabanlı tespit sistemi
(Bitirme Projesi, 2026–2027).

## Yapı
- `configs/`   Deney ve yol ayarları (`paths.yaml`)
- `src/`       Ortak kod (veri, özellik çıkarımı, modeller, değerlendirme, açıklanabilirlik, web)
- `notebooks/` Keşif ve deney notebook'ları (`src/`'yi çağırır)
- `results/`   `experiments.csv` (her deney bir satır) ve figürler
- `features/`, `data/`  Git'e girmez

## Veri
İşlenmiş GenImage havuzu repo dışında: `D:/Bitirme Projesi/GenImage/*_jpeg96`
(sahteler JPEG Q=96 4:4:4, gerçekler byte byte kopya). Yollar `configs/paths.yaml` içinde.

## Lisans notu
GenImage CC BY-NC-SA 4.0. Proje ticari olmayan akademik çalışmadır.
