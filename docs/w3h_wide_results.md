# W3-H ek deney — DINOv3 / CLIP × sinir ağı / lojistik regresyon

Geniş ortak veride iki omurga ve iki sınıflandırıcı aynı görüntülerle karşılaştırıldı. Kurallar sonuçlardan önce `results/g3w3/w3h/wide/wide_preregistered.json` dosyasına yazıldı. Test ve S2 kullanılmadı, sitedeki model değişmedi.

## Veri

| Bölüm | Görüntü |
|---|---:|
| Eğitim: GenImage 8.000, OpenFake/FODB 4.000, Qwen ve gerçek eşleri 7.200 | 19.200 |
| Doğrulama: GenImage 8.000, Qwen seçim ve kalibrasyon 7.200, Reddit 2.497, OpenFake/FODB 1.230 | 18.927 |

Her eğitim görüntüsünün iki görünümü var. Kaynak payları R3 ile aynı (%32,5 / %32,5 / %35). Sinir ağı üç tohumla, 8 turla eğitildi. Lojistik regresyonda G3'ün C değeri kullanıldı; CLIP için ayrıca aranmadı. Reddit ve GPTtrace eğitim görüntülerinin ham dosyaları yerelde olmadığı için bu deneyin eğitiminde yoklar. R3 ve G3-W2 daha geniş veriyle eğitildiğinden yalnız referanstır.

## Sonuç

İlk üç ölçüde eşik, Qwen kalibrasyon gerçeklerinin %5'ine göre. Son sütunda eşik Reddit ve OpenFake/FODB gerçeklerinin birlikte %5'ine göre yeniden kondu. Bu sütun ön kayıtta yoktu, sonuçlar görüldükten sonra eklendi.

| Model | Qwen yakalama | Reddit yanlış alarm | Eski kaynak M | Qwen yakalama, eski gerçeklere göre eşik |
|---|---:|---:|---:|---:|
| CLIP + sinir ağı | %99,24 | %34,63 | %95,11 | %92,13 |
| DINOv3 + sinir ağı | %96,17 | %16,49 | %94,62 | %90,76 |
| CLIP + lojistik regresyon | %96,50 | %28,47 | %92,81 | %83,06 |
| DINOv3 + lojistik regresyon | %92,83 | %19,05 | %93,05 | %82,83 |
| *R3 (referans)* | *%95,98* | *%8,94* | *%97,72* | *%94,09* |
| *G3-W2 (referans)* | *%88,56* | *%5,82* | *%98,06* | *%87,17* |

- **Sinir ağı iki omurgada da lojistik regresyondan iyi:** DINOv3'te +3,3 puan (%95 aralık 1,3–5,2), CLIP'te +2,7 puan (1,7–4,0).
- **Dört yeni model de ön kayıttaki koruma sınırlarını geçemedi.** CLIP + sinir ağı yalnız geçici birincidir (`guard_passed: false`).
- **CLIP'in üstünlüğü eşiğe bağlı.** Qwen eşiğinde DINOv3'ten 3,1 puan önde (1,1–5,9). Eski gerçeklere göre konan eşikte fark 1,4 puan ve belirsiz (−1,7 ile +4,6). Reddit gerçeklerinin üçte birine YZ demesi, başarısının bir kısmının Qwen setinin içeriğinden geldiğini düşündürüyor.

**Karar:** W3-I'da DINOv3 + sinir ağı kullanılır.

## Yeniden üretim

`wide_roster.py`, `wide_extract.py` (önce `dino`, sonra `clip`) ve `wide_train.py` sırayla çalışır. Betikler `roster.csv` dosyasını ve ham görüntü önbelleğini Git dışındaki bir çalışma klasöründe bekler. Görüntü listesi ve tahminler depoda sıkıştırılmış olarak durur: `roster.csv.gz`, `wide_predictions.csv.gz`.

Depodaki listede yerel klasör yolları önbellek adlarıyla değiştirildi. Bu yüzden özeti, `wide_integrity.json` içindeki özgün listenin özetiyle aynı değildir.
