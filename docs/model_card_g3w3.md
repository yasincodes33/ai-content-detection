# G3-W3 model kartı

[Proje](../README.md) · [Deney rehberi](experiments.md) · [Kurulum](setup.md) · [Testler](testing.md)

**Sürüm** — G3-W3, 19 Aralık 2026'da donduruldu, aynı gün kilitli sınavdan geçti ve Realis'e alındı. Önceki model [G3-W2](model_card_g3w2.md) yedek olarak durur. Okuma yolu, dosya kaydı kuralları ve kullanım sınırları iki modelde aynıdır ve önceki kartta ayrıntılı anlatılır.

## G3-W2'den farkı

Mimari aynıdır: DINOv3-L/16'nın 18, 23 ve 24. katman ortalamaları (3.072 sayı) ve beş küçük sinir ağının ortalama skoru. Değişen, eğitim verisi ve kaynak ağırlıklarıdır.

| | G3-W2 | G3-W3 |
|---|---|---|
| Eğitim görüntüsü | 276.317 | 297.917 |
| Yeni veri | – | Qwen-Image-Bench'ten 10.800 YZ (18 üretken model, 600 istem) ve 10.800 eşleştirilmiş gerçek fotoğraf |
| Kaynak payları | GenImage %50, ek kaynaklar %50 | GenImage %32,5, ek kaynaklar %32,5, Qwen %35 |
| Eğitim satırı (iki görünüm) | 552.634 | 595.834 |
| Ağlar | 5 ağ, 8 tur, tohum 0–4 | Aynı |

Yeni YZ görüntüleri gerçek fotoğraflarla içerik bakımından eşleştirildi (M2), gerçeklerin JPEG profiliyle kaydedildi (D1), eşlerin iki görünümü birlikte üretildi (A2). Amaç, modelin içerik veya dosya biçimi yerine üretim izini öğrenmesidir. Kararların deneyleri: [eşleştirme](w3f_matching_selection.md), [artırma](w3g_results.md), [ağırlık](w3h_results.md), [omurga ve sınıflandırıcı](w3h_wide_results.md), [tam eğitim](w3i_results.md).

| Dosya | Değer |
|---|---|
| Ağırlık | `results/g3w3/w3i/params_g3w3.npz`, Git dışında |
| SHA-256 | `0786f00bdde42506522b2afb16ac18330eadaa11224701a15fde903fd48deaae` |
| Eşikler | [zones_g3w3.json](../results/g3w3/w3i/zones_g3w3.json) |
| DINOv3 revizyonu | `ea8dc2863c51be0a264bab82070e3e8836b02d51` |

## Bir puan nasıl karara dönüşür?

| Ham skor | Model kararı | Örnek |
|---|---|---|
| `s ≤ −0,929095` | Gerçek | Göl kenarı, −10,5161 |
| `−0,929095 < s < 1,980431` | Kararsız | Mercan, 0,5383 |
| `s ≥ 1,980431` | Yapay zekâ | Balon, 20,0857 |

Gösterilen tahmin: `p = 1 / (1 + exp(−(0,48332124 × s − 0,68564294)))`. Kararsız bölge yüzde olarak yaklaşık %24 ile %57 arasıdır.

Sınırların kuralı G3-W2 ile aynıdır: Alt sınır, Reddit geliştirme kümesindeki durağan YZ skorlarının 3. yüzdeliği; üst sınır, gerçeklerin 97. yüzdeliği. Yeni bir kaynakta %3 hata garantisi yoktur.

## Kilitli sınav

Site sınırlarıyla, dosya etiketleri kullanılmadan. Bütün sonuçlar: [w3j_results.md](w3j_results.md).

| Küme | Gerçeğe yanlış YZ: G3-W2 → G3-W3 | YZ'ye YZ: G3-W2 → G3-W3 | YZ'ye gerçek: G3-W2 → G3-W3 |
|---|---:|---:|---:|
| Qwen testi (3.600 / 3.600) | %3,2 → %1,4 | %87,6 → **%93,8** | %6,4 → **%2,2** |
| Frontier, dört kopya (1.932 / 1.044) | %2,7 → %2,4 | %72,4 → **%77,4** | %18,5 → **%10,5** |
| DOCCI / OpenFake durağan (1.179 / 3.024) | %2,9 → %2,0 | %81,8 → %82,1 | %9,8 → %7,1 |
| WildAIGC (638 / 600) | %13,9 → %11,4 | %57,8 → **%54,0** | %28,3 → %25,8 |
| COCOAI (7.500 / 37.500) | %0,7 → %0,3 | %91,1 → **%86,7** | %3,9 → %5,1 |
| GenImage resmî test (50.000 / 49.989) | %0,6 → %0,3 | %99,2 → %98,5 | %0,2 → %0,4 |
| FODB telefonları (864 / –) | %1,3 → %0,2 | – | – |

S2'de (40 gerçek, 78 Seedream) 56/78 üretim yakalandı (G3-W2 49/78), yanlış alarm 0/40, kararsız gerçek 2/40. Dosya kaydı desteğiyle 78/78. Bu kümenin sonuçları önceki modelle görülmüştü; seçimde kullanılmadı.

## Sınavdan sonraki ölçümler

Betimleyicidir; model ve sınırlar bunlara göre değişmedi. Oranlar sitenin "yapay zekâ" cevabıdır.

| Soru | G3-W2 → G3-W3 | Okuma |
|---|---:|---|
| 33 bozulmada gerçeklere yanlış YZ, ortalama | %2,8 → %1,9 | Azaldı |
| 33 bozulmada YZ yakalama, ortalama | %95,8 → %93,8 | Azaldı; AUC ikisinde %99,45 |
| Frontier'de özgün dosya / WhatsApp yakalama | %71,3 / 72,4 → %78,5 / 76,2 | Paylaşım cevabı az etkiliyor |
| T1: 16 piksellik parçalar karışınca gerçeklere yanlış YZ | %80,9 → %64,3 | Zayıflık sürüyor |
| T2: SD 1.5 ile yeniden üretilen fotoğraf (%50 güç) | %92,3 → %88,0 | G3-W2 burada daha iyi |
| T2: Aynı üretim, gerçeğin renk tonlarıyla | %91,7 → %84,7 | Çoğu yine yakalanıyor |
| T2: Aynı üretim, siyah beyaz | %80,0 → %70,0 | Rengin kararda payı var |

[Jüri testleri](w3m_results.md) · [Yeniden üretim deneyi](w3n_results.md) · [Ek ölçümler](w3o_results.md)

### Yüzdeye ne kadar güvenebiliriz?

Kalibrasyon hatası (ECE), 15 aralık, iki sınıf eşit ağırlıklı; düşük iyidir. Sınav belgesindeki değerler 10 aralıkla ve bazı kümelerde başka görüntü gruplarıyla (OpenFake'te yalnız DOCCI gerçekleri, Frontier'de dört kopya birlikte) hesaplandığı için farklıdır.

| Küme | G3-W2 | G3-W3 | G3-W3, %95 aralık |
|---|---:|---:|---:|
| GenImage `val_rest` | %0,64 | %0,95 | %0,92–0,99 |
| COCOAI | %4,07 | %6,02 | %5,88–6,16 |
| OpenFake test | %7,52 | %6,64 | %6,15–7,12 |
| Frontier özgün | %12,03 | %7,98 | %6,49–10,17 |
| WildAIGC | %13,68 | %13,00 | %11,51–15,56 |

Bu değerler tek bir fotoğrafın yanılma olasılığı değildir. [Bütün kümeler](../results/g3w3/w3o/w3o_calibration.csv)

**Görüntü okuyucusu:** Site ile analiz ortamı JPEG'i farklı kütüphanelerle açar. Aynı 4.809 geliştirme görüntüsünde sitenin cevabı yalnız 24'ünde (%0,5) değişti; "gerçek" ile "yapay zekâ" arasında doğrudan geçiş olmadı ([ayrıntı](w3p_results.md)).

## Bilinen zayıflıklar

- **2022–2024 modelleri:** COCOAI'de "YZ" cevabı azaldı, en çok Midjourney v6'da (%78,9 → %68,5). Kaybın çoğu kararsıza gitti. Midjourney v6'da yüzdeler de daha yanıltıcı (ECE %10,8 → %14,3).
- **WildAIGC:** Dört YZ görüntüsünden biri hâlâ "gerçek" deniyor; 100 gerçekten 11'i YZ sanılıyor. Bu kümede gerçekler daha büyüktür ve yalnız uzun kenara bakan bir kural modelden yüksek AUC alır (84,0 / 78,8). Boyutu yakın görüntülerde modelin AUC'si 82 dolayındadır.
- **Güçlü bulanıklık:** En güçlü düzeyde gerçeklerin %19,2'sine YZ deniyor.
- **Güçlü gürültü:** En güçlü düzeyde yakalama %61,8'e iniyor; G3-W2'de %70,8'di.
- **Fotoğrafa çok yakın üretimler:** Gerçek bir fotoğraf SD 1.5 ile %30 güçte yeniden üretildiğinde yakalama %58,7.
- **Bazı yeni modeller:** Frontier'de gpt-image-2 ortak eşikte %52 yakalandı (12 farklı görüntü, dört kopya).
- **Qwen testinin sınırı:** İstemler yeni, fakat 18 üretken model eğitimdekilerle aynı. Görülmemiş modeller için Frontier'e bakın.
- Kısmi düzenleme bulunmaz, şüpheli bölge gösterilmez, araç adı piksellerden çıkarılmaz.

## Önceki modele dönmek

[card.py](../src/explain/card.py) içindeki `ZONES_FILE`, `DISTRIBUTION_FILE` ve model adı ile [analyze.py](../src/app/analyze.py) içindeki `PARAMS_FILE` G3-W2 dosyalarına çevrilir. Hata oranları, `accuracy.json`, sayfa metinleri ve testler de aynı commit'ten geri alınmalıdır; en güvenlisi geçiş commit'ini `git revert` ile geri almaktır.
