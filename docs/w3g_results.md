# W3-G — Augmentation yöntemleri doğrulama karşılaştırması

## Deney kapsamı

W3-F M2+D1 pilotu donduruldu. Aynı 200 eğitim istemi (3.600 AI + 3.600 gerçek), eski 64k GenImage ve 20.317 ek eğitim görseli, 183.034 eğitim görüşü/kol, eski B2t kaynak ağırlıkları; 8 tur, üç ortak tohum, mevcut DINOv3 RC256 L18/L23/L24 AVG ve MLP. A0'ın W3-F üç kayıtlı ağırlığı yeniden puanlandı ve önceki temiz sonuçları birebir doğrulandı. A1, A2, A1R için dokuz yeni aday eğitildi. Yalnız yeni Qwen–GenImage çiftlerinin iki eğitim görünümü değişti; eski eğitim önbelleği her kolda ortak.

İstenen 43.200 A1/A2/A1R eğitim görünümünden 18.954 yeni GPU geçişi, 7.686 A0 özelliği yeniden kullanımı, 16.560 ortak yeni görünüm paylaşımı. Kesin RC256 piksel hashleri eşit olduğu için yeniden kullanım yapıldı. DINO revizyonu W3-F ile aynı. Yeni JPEG50 ve scale384 stres görünümleri 7.200 geçiş. G3-W2, A0 ve dokuz yeni aday dağıtımdan ayrı değerlendirildi. Orijinal ve D2 ortak doğrulama 3.600 select + 3.600 calibration; JPEG50 ve kısa kenar 384 (büyütmeden) stresleri aynı 50 istem/bölüm (1.800 select + 1.800 calibration, 18 üretici). Önceki temiz eşik transferi ve her görünüm için ayrı kalibrasyon sonuçları ayrı tutuldu. Bağımsız test ve S2 açılmadı.

## Temiz D1 doğrulama

| Kol | Makro AI recall | Gerçek FPR | Dengeli doğruluk | ROC-AUC |
|---|---:|---:|---:|---:|
| G3-W2 | %88,56 | %5,83 | %91,36 | %97,60 |
| A0 | %94,50 | %5,43 | %94,54 | %98,77 |
| A1 | %94,46 | %5,24 | %94,61 | %98,69 |
| A2 | %94,28 | %5,02 | %94,63 | %98,75 |
| A1R | %94,31 | %5,31 | %94,50 | %98,71 |

A0 en yüksek temiz AI yakalama değerine, A2 en düşük gerçek FPR ve en yüksek temiz dengeli doğruluğa sahip. A2–A0 recall farkı −0,222 puan, %95 eşli istem bootstrap GA [−0,50,+0,28]. Bütün temiz kol farklarının GA'sı sıfırı içerir. Üç tohum sabit tutulmuş, kalibrasyon ve select istemleri ayrı ayrı eşleşmiş kümeler olarak tekrar örneklenmiştir (500 çekim).

## Dayanıklılık ve eşik transferi

| Kol | D2 BA | JPEG50 BA | scale384 BA | Üç stres ort. BA |
|---|---:|---:|---:|---:|
| A0 | %94,59 | %94,41 | %94,33 | %94,44 |
| A1 | %94,68 | %94,22 | %94,33 | %94,41 |
| A2 | %94,69 | %94,31 | %94,56 | %94,52 |
| A1R | %94,65 | %94,26 | %94,48 | %94,46 |

Bütün satırlar temiz kalibrasyon eşiklerinin stres select görüntülerine transferidir. A2–A0 stres BA farkı +0,077 puan, %95 GA [−0,105,+0,247]. Stres bootstrap, 50 istemlik ortak stres alt kümesi ve diğer 50 select isteminin her ikisini ayrı tabaka olarak örnekler; böylece D2 (100 istem) ile JPEG50/scale384 (50 istem) arasındaki ortak istem yapısı ve sabit örnek sayıları korunur. Tüm stres farkları belirsizdir. JPEG50 A2 recall/FPR %92,89/%4,26, A0 %92,89/%4,07. Scale384 A2 %93,85/%4,74; A0 %93,67/%5,00. A1R scale384 recall %93,85, FPR %4,89; belirgin ek kazanım yok. Orijinal val temiz eşik transferinde A2 %94,09 recall, %5,02 FPR; A0 %94,35 ve %5,43. Recalibrated sonuçlar ve resize-only alt grup kayıtları sonuç dizinindedir.

## Eski kaynaklar ve içerik grupları

Ön kayıt sınırları: G3-W2'ye göre GenImage val AUC kaybı <=0,3 pp, eski M kaybı <=1 pp, temiz select FPR <=7,5%. Tüm kollar sınırları geçti. GenImage val AUC G3-W2 %99,972, A2 %99,940; eski M %98,064 → %97,890. Eski Qwen eşik transferi gerçek yanlış alarm sonuçları ayrıca kaydedildi. Bunlar dağıtım eşiği veya bağımsız test sonucu değildir.

A2 fotoğraf benzeri AI recall %91,71, G3-W2 %82,64; en düşük üç üretici FLUX.2 Max %83,33, Nano Banana Pro %84,67, Seedream 4.5 %88,67. Model ve içerik alt grupları, tohumlar, eşik duyarlılığı ve 384 küçültmenin zaten kısa kenarı <=384 olan örneklerden farklı etkisi CSV'lerde raporlanmıştır.

## Pilot augmentation geometrisi

| Ayar | Gerçek/AI kırpma oranı | Gerçek/AI medyan korunan alan, kırpılanlar | Gerçek/AI medyan ikinci görüş kısa kenarı |
|---|---|---|---|
| A0 | %24,53 / %49,75 | %41,16 / %24,32 | 437 / 1024 |
| A1 | %50,53 / %50,53 | %37,98 / %10,07 | 394 / 452 |
| A2 | %50,53 / %50,53 | %52,87 / %66,81 | 425 / 1020 |
| A1R | %50,53 / %50,53 | %45,50 / %41,04 | 385 / 386 |

A2 senkronize JPEG/kırpma kararını korurken A1'e göre daha fazla AI içeriği korur. A1R geometrik çözünürlük farkını azaltır, ancak mevcut dedektör val performansında kesin avantaj göstermedi. A0–A1 farkı hem JPEG parametrelerinin hem geometrik işlemin eşlenmesini içerir; tek bir dönüşüme nedensel sonuç bağlanamaz.

## Seçim

Ön kayıt kuralı: eski koruma sınırlarını geçen en yüksek temiz makro AI recall referans; %95 eşli GA sıfırı içeren kollar temiz performans bakımından ayrışmamış kabul edilir. Bu kollar arasında temiz eşik transferli üç stres ortalama dengeli doğruluk birincil tiebreak'tir. Bütün dört kol temiz tie kümesinde. A2 %94,52 stres BA ile **geçici W3-G kazananı**. A0'a göre temiz ve stres farklarının güven aralıkları sıfırı içeriyor; A2'nin istatistiksel üstünlüğü kanıtlanmadı. A0 referans olarak saklanır. Bir sonraki W3-H için M2+D1+A2 geçici kombinasyon; tam W3-I eğitim ve W3-J bağımsız test kararı sonradan.

Neon Medium yöntem, kod ve sonuç taslağını bağımsız inceledi. İnceleme ilk çağrıda kısmi timeout yaşadı; geçerli bulgularından kalibrasyon sıra doğrulaması, eksik/çift tahmin kontrolü, A0 revizyon doğrulaması, guard fallback ve tabakalı stres bootstrap düzeltmeleri yapıldı. İlk dokümantasyon çağrısı sadece başlangıç mesajı döndürdü; doğrulanmış toplu metrikler verilerek rapor taslağı alındı ve Codex tarafından ham sonuç CSV'leriyle kontrol edildi. Özel veri veya görüntü Neon'a aktarılmadı.

## Yeniden üretim

Repo kökünde, W3-F yerel özellik/ağırlıkları hazırken:

```powershell
$out = 'results/g3w3/w3g'
$features = 'features/g3w3/w3g'
python experiments/g3w3/w3g_extract.py --repo . --project 'D:/Bitirme Projesi' --out $out --features $features
python experiments/g3w3/w3g_train.py --repo . --out $out --features $features
python experiments/g3w3/w3g_select.py --repo . --out $out --features $features
```

Tüm 12 adayın hashleri, G3-W2 hash ve kaynak/istem ayrımı kaydı sonuç dizininde bulunur. Mevcut üretim modelinin ağırlıkları değişmedi. W3-G aday ağırlıkları ayrı, Git dışında kalan `features/g3w3/w3g/candidate_models` altında saklanır; A0 ağırlıkları W3-F klasöründe korunur.
