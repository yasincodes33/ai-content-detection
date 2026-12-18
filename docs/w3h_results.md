# W3-H — Veri ağırlığı ve özellik ailesi karşılaştırması

## Ağırlık taraması (M2+D1+A2)
W3-G commit `46ec745` GitHub'a gönderildi. W3-F/G'nin aynı 200 Qwen istemi, 64k eski GenImage ve 20.317 eski ek görüntüsü, 183.034 eğitim görüşü, 8 tur ve üç ortak tohum kullanıldı. R0 A2 ağırlıkları tekrar puanlandığında üç seed de önceki sonuçlarla eşleşti. R1/R2/R3 için dokuz yeni model. Qwen gerçek/AI eşit, kalan ağırlık GenImage ve eski ek kaynaklar arasında eşit; eski FODB ağırlıklandırması korunuyor. Qwen'in ağırlığı %7,25/%15/%25/%35; gerçek eğitim görüntüleri ve toplam adımlar aynı. Temiz D1 select 3.600, calibration 3.600, %5 calibration real FPR. Orijinal/D2/JPEG50/scale384 stres kontrolleri de W3-G listeleriyle tekrar edildi. Eski val W3-G ile aynı. Bağımsız test ve S2 açılmadı.

| Kol | Qwen | AI recall | Select FPR | AUC | Eski M | Eski GenImage AUC | Eski Reddit real FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 | %7,25 | %94,28 | %5,02 | %98,749 | %97,890 | %99,940 | %6,52 |
| R1 | %15 | %95,28 | %5,33 | %98,953 | %97,857 | %99,938 | %7,88 |
| R2 | %25 | %95,59 | %5,28 | %99,065 | %97,794 | %99,936 | %8,39 |
| R3 | %35 | %95,98 | %5,46 | %99,145 | %97,718 | %99,932 | %8,94 |
| G3-W2 | — | %88,56 | %5,83 | %97,595 | %98,064 | %99,972 | %5,82 |

R3−R0 +1,70 pp, %95 istem-kümesi eşli bootstrap GA [+0,98,+2,46]; R3−R2 +0,389 pp, GA [+0,074,+0,852]. Tüm kollar eski GenImage AUC kaybı <=.003, eski M kaybı <=.01 ve select FPR <=.075 sınırlarını geçti. R3 birincil seçildi. Eski Reddit gerçek FPR'nin Qwen'e kalibre edilmiş eşikte %8,94'e yükselmesi önemli bir risk; AUC guard bu kaynak eşik transferi değişimini yakalamıyor. R2 daha düşük FPR ile yakın alternatif. R3 ile FLUX.2 Max %86,33, Nano Banana Pro %90, Seedream 4.5 %92, Seedream 4.0 %95,67. Bu değerler doğrulama pilotudur.

## Özellik ailesi ortak küçük yardımcı pilotu

Eski uzaktan alınmış eğitim kaynaklarında CLIP L18 CLS ve bütün alternatif DINO CLS görüşleri yerel olarak hazır değil. Karşılaştırmayı erişilebilir aynı temiz kaynak görüntülerinde yaptık; bu pilot ağırlık deneyinden farklıdır. 2.048 dengeli eski GenImage + W3-F içinden 50 ortak Qwen istemi (900 AI + 900 gerçek), toplam 3.848 temiz eğitim örneği; %35 Qwen/%65 GenImage, 3 tohum, 8 tur, batch 128. Qwen 3.600 select + 3.600 cal, 2.048 eski GenImage val. Eski ek kaynaklar ve A2 bu küçük özellik pilotunda yok. İki omurga kendi varsayılan RC256 veya RC224 girişinde aynı kaynakları işledi. DINO 3AVG ile aynı özellik dosyasındaki L24 CLS ekli kol, CLIP L18 CLS ile karşılaştırıldı. 13.096 görüntü/omurga; DINO 279,69 sn, CLIP 248,86 sn; ortak roster SHA eşit. CLIP config revision null olduğundan yerel cache refs/main `32bd64288804d66eefd0ccbe215aa642df71cc41` ayrıca kaydedildi; DINO pin `ea8dc2863c51be0a264bab82070e3e8836b02d51`.

| Özellik | Boyut | AI recall | Select FPR | ROC-AUC | Eski GenImage AUC |
|---|---:|---:|---:|---:|---:|
| DINOv3 3AVG | 3072 | %91,94 | %4,85 | %98,10 | %99,553 |
| DINOv3 3AVG + L24 CLS | 4096 | %92,33 | %4,76 | %98,27 | %99,584 |
| CLIP-L/14 L18 CLS | 1024 | %98,33 | %5,28 | %99,58 | %99,590 |

CLIP−DINO3AVG +6,39 pp, %95 GA [+3,55,+10,41]; CLIP−DINO+CLS +6,00 pp GA [+3,16,+9,65]; DINO+CLS−3AVG +0,39 pp GA [−0,69,+1,57]. Tüm kollar küçük eski GenImage AUC guard'ı ve temiz FPR sınırını geçti. Kalibrasyon logits float64'a çevrilerek %5 hedefi tam korundu. CLIP en güçlü yardımcı pilot adayı; bu değer tam R3 protokolünün sonucu değildir. Tam eski kaynak ve A2 karşılaştırması olmadan CLIP'i üretim finalisti olarak kesinleştirmiyoruz. Özellikle eski ek kaynakların gerçek CLIP L18 CLS görüşleri yeniden çıkarılmalı; erişim, maliyet ve eski kaynak FPR/robustness aynı protokolde doğrulanmalı. DINO3AVG + R3 mevcut tam protokolle doğrulanmış alternatif, R2 daha sınırlı eşik kaymasıyla yakın adaydır.

Neon Medium'a iki ayrı staging uygulaması verildi; başsız CLI command izinleri reddetti. Doğrudan yanıt olarak ağırlık kodu ve özellik çıkarım taslağı üretildi. Codex ağırlık taslağında ağırlık normalizasyonu, doğru model yolu, callable scorer ve R0 parity kontrollerini düzeltti; özellik taslağını mevcut Preprocess API'sine uygun küçük temiz pilot olarak sadeleştirdi. Neon iki deneyin toplu sonuç rapor taslağını hazırladı; gerçek CSV ve bootstrap değerleri bağımsız doğrulandı. Özel veri veya sınav görselleri aktarılmadı.

## Yeniden üretim

```powershell
python experiments/g3w3/w3h_weights.py --repo . --out results/g3w3/w3h/weights --features features/g3w3/w3h/weights
python experiments/g3w3/w3h_weight_select.py --repo . --out results/g3w3/w3h/weights
python experiments/g3w3/w3h_feature_extract.py --repo . --project 'D:/Bitirme Projesi' --out results/g3w3/w3h/feature --features features/g3w3/w3h/feature --model dinov3_l16
python experiments/g3w3/w3h_feature_extract.py --repo . --project 'D:/Bitirme Projesi' --out results/g3w3/w3h/feature --features features/g3w3/w3h/feature --model clip_l14
python experiments/g3w3/w3h_feature_train.py --repo . --out results/g3w3/w3h/feature --features features/g3w3/w3h/feature --share .35
```

Mevcut G3-W2/RealIs üretim ağırlığı değişmedi; W3-H aday ağırlıkları ve özellikleri ayrı Git dışı dizinlerdedir. Tam eğitim veya test sonucu üretilmedi.
