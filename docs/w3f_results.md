# W3-F — Dört eşleştirme kolu ve kazanan D1/D2 eğitim pilotu

## Sabit protokol

W3-C/D/E GitHub'a `04bc693`, `268af47`, `2ea9190` commitleri olarak (`yasincodes33`) gönderildi. W3-F ayrı deney başlığı, mevcut G3-W2/RealIs dosyalarını veya dağıtımı değiştirmez. Ön kayıt: `results/g3w3/w3f/w3f_preregistered.json`. W3-F takvimindeki küçük model seçimi pilotu olarak 600 Qwen eğitim isteminden 200 istem seçildi (her üreticinin içerik etiketlerinin istem bazlı modu ile stratifiye, sabit seed 20261218). Her kol 3.600 AI + 3.600 yeni gerçek, A0 iki görüşle 14.400 satır. Dört kol aynı AI, aynı istemler, aynı eski 64k GenImage (128.000 görüş) ve B2t 20.317 eski ek görüntüsünü (40.634 görüş) kullanır; toplam 183.034 eğitim görünümü/kol. GenImage ve eski ek kaynak ağırlığı %46,375'er, Qwen çifti %7,25; her grup sınıf dengeli, eski FODB ağırlıklandırması korunur. Bu tam G3-W3 eğitimi değildir; W3-I'ye kadar tam 600 yeni istem ve 256k eski GenImage'e ilişkin nihai eğitim sonucu çıkarılamaz. W2 referansı kayıtlı tam modeldir; adaylar ortak küçük pilotla karşılaştırılır.

DINOv3 ViT-L/16 RC256, L18/L23/L24 AVG birleşik 3.072 özellik, sabit pin `ea8dc2863c51be0a264bab82070e3e8836b02d51`, A0 iki görünüm, GELU 256 gizli nöron, dropout .3, AdamW lr=.001, weight decay=.1, 8 tur, 3 ortak seed (0,1,2), mevcut MLP fonksiyonu. Standardizasyon train verisinden her kol için aynı yöntemle. D1 dört kol ortak önbellekte 22.793 benzersiz yol, 36.354 görüntü geçişi, 838,875 saniye; tüm özellikler sonlu. Train kaynağı 13.561 benzersiz yol, ortak AI 3.600. Qwen select/cal her biri 1.800 AI + 1.800 gerçek; orijinal format val de ayrı duyarlılık kontrolü. Eski val: 64.000 GenImage, 2.497 Reddit (1.391 gerçek, 577 AI durağan, 529 AI video kare), 1.140 OpenFake geçerli ve 90 özgün FODB (eski G3-W2 değerlendirme filtreleri). Test/S2 açılmadı. Kaynak yol, dosya hash, içerik kimliği ve istemler arasında çapraz bölüm 0. Eski W3-C/D sızıntı denetiminin erişilemeyen kaynak sınırlılığı geçerli.

Eşik her seed için kalibrasyon gerçeklerinin en çok %5'ini alarm yapacak ham logit eşiği. Ortak select AI makro recall birincil, gerçekleşen select FPR, dengeli doğruluk, AUC, standardize pAUC@10%, ters cal/select teşhisi, eski val koruma ve 500 eşli istem-kümeli bootstrap (hem cal hem select) raporlanır. Guard: eski GenImage val AUC kaybı <=.003, eski kaynak M kaybı <=.01, select FPR <=.075; passing adaylarda en yüksek üç-seed makro recall, eşitlikte pAUC. G3-W2 hash: `dfea74d173cbe0ffa5c3b9f94d62d697e34af1bb0757ff5147fb53e31631000a`.

## D1 eşleştirme karşılaştırması

| Kol | 18-model makro AI recall | Select gerçek FPR | Dengeli doğruluk | ROC-AUC | Eski M | Eski GenImage AUC |
|---|---:|---:|---:|---:|---:|---:|
| G3-W2 | %88,56 | %5,83 | %91,36 | %97,60 | %98,064 | %99,972 |
| M0 | %93,52 | %5,57 | %93,97 | %98,53 | %97,927 | %99,937 |
| M1 | %93,81 | %5,19 | %94,31 | %98,62 | %97,934 | %99,939 |
| M2 | %94,50 | %5,43 | %94,54 | %98,77 | %97,899 | %99,939 |
| M3 | %94,48 | %5,22 | %94,63 | %98,75 | %97,925 | %99,940 |

Dört aday guard geçer. Ön kayıt kuralıyla M2 seçildi. M2–G3-W2 makro artışı +5,94 yüzde puanı (%95 GA +3,86,+8,32); M2–M0 +0,98 (GA +0,31,+1,62); M2–M1 +0,69 (GA +0,06,+1,21). M3–M2 −0,019 puan (GA −0,44,+0,35), kesin üstünlük çıkarılamaz. M3 daha düşük FPR ve az farkla yüksek dengeli doğruluk/pAUC; M2 ana ölçütte birinci. M2 orijinal select makro %94,35 ve FPR %5,43; M3 %94,43 ve %5,22. M2 eski GenImage AUC kaybı 0,033 puan, eski M kaybı 0,165 puan, ancak Qwen'e kalibre edilen eşik altında eski Reddit gerçek FPR %5,82 → %6,93 ve GenImage gerçek FPR %0,89 → %1,27; deployment eşik kararı değildir. FODB 90 özgün görüntüde bu eşikte her kol %0.

M2 içerik türlerinde G3-W2 → M2: photo %82,64→%91,87; illustration %97,71→%99,39; render %94,55→%96,46; design %98,60→%99,22. 18 üretici detayları `w3f_subgroups.csv`; en büyük artış FLUX.2 Max +17,67, Nano Banana Pro +15,33, Seedream 4.5 +14,00 puan. Pilot bağımsız test başarısı değildir.

## Kazanan M2 D1/D2 karşılaştırması

D2 aynı 200 istem ve A0 kaynak anahtarları, aynı M2 gerçek görüntüleri, ortak eski eğitim önbelleği, seed ve kaynak ağırlıklarıyla hazırlanır. D1 etkin JPEG dosyalarına Q>=30 ortak train profilinden çift bazında ikinci kodlama bellekte uygulanır; train/select/cal için ayrı sabit tohumlar, test veya kaynağa müdahale yok. Ortak D1 val ana ölçüttür; orijinal ve D2-stress select/cal yalnız duyarlılık için raporlanır. D2 geçiş kuralı: ortak D1 select recall farkı için eşli GA alt sınırı >0, D1'e göre eski GenImage kaybı <=.003, eski M kaybı <=.01, select FPR <=.075; aksi durumda D1 seçimi kalır.

## Yeniden üretim

Aşağıdaki komutlar repo kökünden bağımsız çıktı ve özellik dizini ile. Model ağırlıkları `features` altında, dağıtım ağırlıkları değiştirilmez.

```powershell
$out = 'results/g3w3/w3f'
$features = 'features/g3w3/w3f'
$project = 'D:/Bitirme Projesi'
python experiments/g3w3/w3f_extract.py --repo . --project $project --out $out --features $features --prompts 200 --mode D1
python experiments/g3w3/w3f_train.py --repo . --out $out --features $features --mode D1
python experiments/g3w3/w3f_select.py --out $out --mode D1
$winner = (Get-Content -Raw "$out/w3f_winner.json" | ConvertFrom-Json).winner
python experiments/g3w3/w3f_extract.py --repo . --project $project --out $out --features $features --prompts 200 --mode D2 --winner $winner
python experiments/g3w3/w3f_train.py --repo . --out $out --features $features --mode D2 --winner $winner
python experiments/g3w3/w3f_select.py --out $out --mode D2
```

Neon Medium bağımsız kontrolü eşik transferi, gerçekleşen FPR, val/cal karşılıklı teşhis, pAUC, kalibrasyonu da içeren eşli bootstrap ve orijinal/D2-stress doğrulama önerilerini verdi. Özel veri ve görüntüler Neon'a aktarılmadı. D2 tüm eski kaynaklarda yeniden kodlanmadı; yalnız W3-D'nin konusu olan yeni Qwen/GenImage çiftleri değişti, eski eğitim kaynakları iki deneyde aynıdır.

## M2 D1–D2 sonucu ve nihai W3-F pilot kararı

D2 GPU çıkarımı 14.400 benzersiz satır/21.600 görünüm, 764,25 sn. Aynı M2 eğitim eşleri, iki görüş, üç tohum ve eski eğitim ağırlıkları kullanıldı. D2 train, select-stress ve calibration-stress profilleri yalnız train ortak JPEG havuzundan, birbirinden bağımsız sabit tohumlarla çekildi. Gerçek dosya ve AI dosyası ortak pair_id ile aynı kalite/alt örnekleme alır, ardından mevcut A0 profil farkı değişmez. D2, D1 orijinal dosyalarının üzerine yazılmadı. D1 veya D2 test görüntüsü açılmadı.

| Ortak D1 select ölçütü | M2 D1 | M2 D2 |
|---|---:|---:|
| AI makro recall | %94,50 | %94,50 |
| Gerçek FPR | %5,43 | %5,43 |
| Dengeli doğruluk | %94,54 | %94,54 |
| ROC-AUC | %98,7714 | %98,7342 |
| pAUC@10% | %95,7852 | %95,6757 |
| Eski M | %97,8993 | %97,9165 |
| Eski GenImage AUC | %99,9390 | %99,9395 |

D2-D1 makro recall farkı 0,00 puan (%95 GA −0,352,+0,315). Orijinal val kendi kalibrasyonuyla D1 %94,35/D2 %94,41, FPR her ikisi %5,43. D2-stress val kendi kalibrasyonuyla D1 %94,56, D2 %94,81; FPR sırasıyla %5,43/%5,59. Ortak D1 eşikleri D2-stress select'e aktarıldığında her iki model %94,59 AI recall, FPR sırasıyla %5,41/%5,35. Bu duyarlılık görünümü bağımsız veri değil, aynı select görüntülerinin yeniden kodlanmasıdır. D2 eşit başarı ve ek işlem nedeniyle önceden tanımlanan yükseltme kuralını geçmedi; **M2 + D1 + A0** W3-F pilot kazananı. M3 yakın alternatif olarak korunur.

D1 M2'nin +5,94 puanlık Qwen select artışı umut vericidir; güz planındaki +10 puan final kabul hedefi bu pilotta sağlanmadı ve bağımsız test henüz yapılmadı. W3-G augmentation ile W3-H ağırlık/omurga seçimi ve W3-I tam eğitim takip edecektir. Mevcut Realis dağıtımı G3-W2 kalır. W3-F modelleri sadece ayrı, Git tarafından yok sayılan `features/g3w3/w3f/candidate_models` altında kaydedildi.
