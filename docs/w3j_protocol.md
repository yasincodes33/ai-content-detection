# W3-J — Kilitli sınavın protokolü

**Yazıldığı tarih:** 19 Aralık 2026. Bu belge yazılırken G3-W3 hiçbir sınav görüntüsünde puanlanmamıştı. Beklentiler [w3i_expectations.md](w3i_expectations.md) belgesindedir ve değişmez; burada yalnız nasıl hesaplanacakları yazar.

## Ne karşılaştırılır?

| | G3-W2 (sitedeki) | G3-W3 (aday) |
|---|---|---|
| Dosya özeti (SHA-256) | `dfea74d173cb…` | `0786f00bdde4…` |
| Ortak eşik | 0,5792 | 0,5995 |
| Site bölgeleri | −1,4007 / 1,0013 | −0,9291 / 1,9804 |

Eşikler `results/g3w3/w3i/w3i_frozen.json` dosyasından okunur, sınavda değişmez.

## Sınav kümeleri

| Küme | Gerçek | YZ | Durum |
|---|---:|---:|---|
| **Q** Qwen-Image-Bench testi (200 istem) | 3.600 | 3.600 | Hiç puanlanmadı. Özgün hâli, JPEG 50 ve 384 piksel |
| **S1** Kendi 60 fotoğraf | 60 | – | G3-W2 sonucu biliniyor |
| **S2** Kendi test seti | 40 | 78 | Sonuçları görüldü, **yalnız raporlanır** |
| **S3** OpenFake testi (DOCCI, ImageNet, YZ, video karesi) | 3.542 | 3.464 | G3-W2 sonucu biliniyor |
| **S4** FODB sınav telefonları | 864 | – | G3-W2 sonucu biliniyor |
| **S5** WildAIGC-Bench | 638 | 600 | G3-W2 sonucu biliniyor |
| **S6** GenImage resmî test | 50.000 | 49.989 | G3-W2 sonucu biliniyor |
| **S7** COCOAI | 7.500 | 37.500 | G3-W2 sonucu biliniyor |
| **S8** S6'nın 33 bozulması | | | G3-W2 sonucu biliniyor |
| **S9** Frontier (19 üretken model, dört kopya) | 1.932 | 1.044 | G3-W2 sonucu biliniyor |

Eski kümelerde G3-W2'nin zayıf yanlarını biliyorduk ve Qwen verisini bu yüzden ekledik. Bu nedenle tamamen taze olan tek küme Q'dur.

## Beklentilerin hesabı

| No | Hesap |
|---|---|
| 1 | Q özgün YZ'lerinde ortak eşikle yakalama, G3-W3 − G3-W2 |
| 2 | Sekiz gerçek kaynağın yanlış alarm ortalaması (eşit ağırlık): Q eşleri, DOCCI, OpenFake ImageNet, FODB, WildAIGC, GenImage, COCO, Frontier |
| 3 | FODB'nin 864 görüntüsünde ortak eşikle yanlış alarm |
| 4 | Beş eski YZ kaynağının yakalama ortalaması (eşit ağırlık): OpenFake durağan, OpenFake video, WildAIGC, GenImage, COCOAI |
| 5 | GenImage resmî test, havuz AUC |
| 6 | Krea 2, Luma Uni-1, MAI Image 2.5, Recraft 4.1, Grok Imagine 2.0 yakalama ortalaması (dört kopya birlikte) |
| 7 | Q'da dengeli doğruluğun JPEG 50 ve 384 pikseldeki kaybı; G3-W3'ün kaybı eksi G3-W2'nin kaybı, iki koşuldan büyüğü |
| 8 | Site bölgelerinde kararsız payı: 2 ve 4'teki gruplar, Q özgün YZ'leri ve Frontier YZ'leri, eşit ağırlık |

**Görülmemiş modeller:** Beşi de bu sürümleriyle eğitimde yok. Krea ve xAI'ın eski modellerinden örnekler var (FLUX.1 Krea 115, Grok 23). Luma, Microsoft ve Recraft adı bilinen eğitim görüntülerinde hiç yok; bu üçü ayrıca raporlanır (6b). Reddit YZ görüntülerinin modeli bilinmediği için kesin sıfır denemez.

**Belirsizlik:** 1, 2, 4 ve 6 için %95 aralık, 2.000 eşli tekrar. Q'da istem, FODB'de sahne, Frontier'de görüntünün dört kopyası birlikte seçilir. Beklenti nokta değere göre "tuttu / tutmadı" yazılır; aralık yanında verilir.

**Ayrıca yazılır:** Her üretken model ve içerik türü, S2, 33 bozulma, olasılık kalibrasyonu (dondurulan Platt değerleriyle, kayıtlı skorlardan) ve eski +10 hedefi.

## Kurallar

1. Sınav bir kez koşulur. Yalnız teknik nedenle yarıda kalırsa aynı betik ve aynı modelle sürer.
2. Sonuçlardan sonra model, eşik veya beklenti değişmez.
3. Betik; protokol, beklentiler ve dondurulan eşikler push'lanmadan çalışmaz.

## Deneme koşusu

`dry_run` G3-W3'ü sınav verisinde puanlamaz, Q testini açmaz. 19 Aralık sonucu:

| Denetim | Sonuç |
|---|---|
| G3-W2'nin 11 Aralık sınavındaki 24 sonucu | Yeniden üretildi |
| S2'de G3-W2 skorları | Kayıttan en büyük fark 0,0000 |
| Qwen görüntü yolu, 72 geliştirme görüntüsü | Kayıtlı özelliklerden en büyük fark 0,0000 |

**Denemede bulunan fark:** İlk denemede S2 skorları kayıttan 0,61'e kadar saptı. Neden JPEG çözücüsü: site libjpeg-turbo (Pillow 13.0.0), analiz ortamı libjpeg 9 (Pillow 10.4.0) kullanıyor. G3-W2'nin S2'deki 118 site kararından hiçbiri değişmiyor, ortak eşikte bir karar değişiyor. S2 artık sitenin ortamında açılıyor. Diğer kümeler eğitim ve eşiklerle aynı ortamda işlendi.

```powershell
python experiments/g3w3/w3j_exam.py dry_run
python experiments/g3w3/w3j_exam.py exam --confirm <G3-W3 özetinin ilk 12 karakteri>
```
