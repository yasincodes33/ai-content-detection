# W3-F — Eşleştirme yöntemi seçim protokolü

## Karar

W3-C kökenli, D1 JPEG hazırlamalı dört tamamlanmış manifest M0, M1, M2 ve M3 (yumuşak, +0,10) W3-F'te dedektörün ortak doğrulama başarısıyla karşılaştırılacaktır. W3-C içerik deneyleri bir öncelik gösterse de kazananı belirlemez. M3 katı yöntem yalnız W3-C tanısal pilotudur; tamamlanmış dördüncü eğitim manifesti M3 yumuşaktır. G3-W2 kayıtlı model ortak referans olarak değerlendirilir.

| Kol | Eğitim gerçekleri | Manifest |
|---|---|---|
| M0 | ImageNet sınıfı kontrollü seçim | `results/g3w3/w3d/dataset_M0_D1.csv` |
| M1 | CLIP L24 CLS | `results/g3w3/w3d/dataset_M1_D1.csv` |
| M2 | DINOv3 L24 CLS | `results/g3w3/w3d/dataset_M2_D1.csv` |
| M3 | Yumuşak Top-10 sınıf öncelikli DINOv3 | `results/g3w3/w3d/dataset_M3_D1.csv` |

D2 ortak yeniden kodlama pilotu, JPEG profil ayrımını kaldırsa da RC256 teknik ayrımı artırdı; tam veri setine uygulanmadı. W3-E A0 ortak başlangıcı seçildi (L18/L23/L24 AVG, RC256, iki görünüm). A1/A2/A1R kontrollü augmentation adayları W3-G için hazır. Ayrıntılar [D2 pilotu](w3d2_pilot.md) ve [W3-E](w3e_augmentation.md).

## Eş koşullar

- W3-D/E sonrası aynı dönüşüm, özellik çıkarıcı, başlangıç eğitim mimarisi, başlangıç/augmentasyon reçetesi, kaynak ağırlıkları, sınıf dengesi, toplam eğitim adımı, eğitim AI listesi ve eski eğitim kaynakları. Yeni eğitim gerçekleri eşleme koluna göre değişir. Sonraki W3-G/H optimizasyonları W3-F sonucundan sonra yürütülür.
- Üç ortak eğitim tohumu, toplam 12 aday koşu. Aynı tohumda ortak sıra ve kontrollü rastgelelik mümkün olduğunca korunur. Ortak kaynak/özellik önbellekleri tekrar kullanılır; dört model ve koşu kayıtları ayrı saklanır.
- Qwen `select` 1.800 AI + 1.800 gerçek (3.600); ayrı `calibration` 1.800 AI + 1.800 gerçek (3.600). Dört manifestte ikisi de özdeştir. Eski GenImage `val_sel` 64.000; diğer eski doğrulama kaynakları (OpenFake, Reddit, FODB) ortak sabit listelerden gelir.
- Her koşu için %5 yanlış alarm hedefi aynı kalibrasyon listesinden, aynı önceden tanımlı eşik kuralıyla belirlenir. Ardından eşik select listesinde değerlendirilir; select setinde elde edilen gerçek FPR ayrıca gösterilir. Dağıtım kalibrasyonu daha sonra dondurulur.

## Ölçümler ve seçim

Ana ölçüt select üzerinde 18 üreticinin eşit ağırlıklı makro AI yakalama oranıdır. Ayrıca üretici başına AI yakalama, gerçek FPR, ROC-AUC, dengeli doğruluk, içerik türü (photo/render/illustration/design), GenImage ve diğer eski kaynak val regresyonları, üç tohumun ortalama/dağılımı raporlanır. Aynı istemlerin tüm üreticilerle ilişkisi nedeniyle eşleştirilmiş güven aralıklarında istem kümeleri korunur. G3-W2 referansı ile karşılaştırılır. Sonuçlar birlikte değerlendirilir; önemli eski-val gerilemesi veya yüksek yanlış alarm gösteren adayın makro başarısına tek başına göre karar verilmez. Birbirine yakın adaylar için belirsizlik ve eski kaynak performansı kararda açıklanır.

Ortak test (7.200 Qwen temelli satır), resmî GenImage test, diğer dış testler ve S2 pilot seçimine açılmaz. Nihai reçete W3-J testlerinden önce dondurulur. W3-F seçimi, tohum bazlı ham tahminler/ölçümler, veri ve model hashleri, eğitim ayarları ve zaman kayıtları sürümlenir.

## Süre

Önceki üç yöntemli, üç tohumlu 9 koşu planı 12 aday koşuya çıkarılmıştır. Ön tahmin 5–8 saat; W3-D/E hız pilotu ve ortak özellik önbelleği kullanımıyla güncellenir. W3-E GPU hız pilotunda 49,30 görüş/sn ölçüldü; yaklaşık 77.708 yeni görüş için teorik GPU alt sınırı 26,3 dk (IO/CPU/eğitim hariç). W3-F sonuçları henüz üretilmedi.
