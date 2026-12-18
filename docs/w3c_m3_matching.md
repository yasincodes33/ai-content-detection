# W3-C ek deney — M3 sınıf öncelikli DINOv3

## Tasarım

M3 için W3-C sabit train/select havuzları ve önceki temiz 147.807 gerçek aday kullanıldı. Top-10 sınıf tahmini sabit CLIP-B/32 text proxy üzerinden, benzerlik DINOv3 L24 CLS FP32 kosinüsünden gelir. İki yöntem 1.800 select AI görseli üzerinde karşılaştırıldı: **katı** (yalnızca ilk 10 tahmin içindeki kaynak WNID) ve **yumuşak** (ilk 10 için +0,10 kosinüs optimizasyon bonusu). Kapasite-1 sparse optimum, sorgu başına 150 aday ve gerekli olduğunda benzersiz M0 yasal kenarı ile tam kapsama sağlar. Sınıf kısıtı sağlanamazsa katı yaklaşım hata verir. Test ve kalibrasyon puanları yöntem seçiminde kullanılmadı. Üç önceki manifest aynen korundu.

## Sonuçlar (select)

| Yöntem | Top-1 | Top-10 | DINO CLS ortalama | B32 görsel kosinüs |
|---|---:|---:|---:|---:|
| M0 | %76,00 | %100 | — | 0,519157 |
| M1 | %10,72 | %32,78 | — | 0,622293 |
| M2 | %14,44 | %39,72 | 0,301506 | 0,570305 |
| M3 katı | %20,89 | %100 | 0,252403 | 0,572221 |
| M3 yumuşak | %19,78 | %81,33 | 0,282893 | 0,575370 |

Yumuşak - M2 Top-10 +41,61 puan (%95 prompt-bootstrap GA +37,94, +45,22); B32 +0,00506 (GA +0,00220, +0,00780). DINO ortalaması −0,01861 (GA −0,02067, −0,01652); p10 M2 0,18444, M3 yumuşak 0,14207, M3 katı 0,11650. Bu alt kuyruk kaybı M2'nin korunmasını gerektirir. B32 ve sınıf proxy aynı modelden geldiği için bu ölçüler tam bağımsız insan doğrusu değildir. Katı maskeden daha yüksek DINO benzerliği ve B32 ortalaması nedeniyle M3 yumuşak seçildi; %100 proxy uyumunun kendisi gerçek sınıf doğruluğu değildir. M3 soft eğitim eşleri Top-10 %83,49, Top-1 %26,76; ortalama DINO 0,384910 (M2 0,400446). 10.800 eğitim çiftinin 5.090'ı M2 ile tamamen aynı; 8.629 ortak gerçek dosya. M3 eğitim gerçekleri 786 ImageNet sınıfı.

## Kör görsel pilot

Önceki 36 AI örneği ve puanlama kuralı korundu; iki M3 yöntemi A/B olarak rastgele gizlendi. Tek Codex değerlendirici M3 için 72 çifti puanladı. M3 soft 0/1/2: 5/22/9, ortalama 1,111; M3 strict 6/21/9, ortalama 1,083; önceki M2 5/25/6, 1,028. M3 iki yöntem 36 örneğin 30'unda aynı gerçek dosyayı buldu. Küçük ve tek değerlendiricili, aynı değerlendiricinin farklı zamanda yaptığı pilot kesin üstünlük göstermez. M3 soft bazı güçlü M2 eşlerini kaybeder (ör. yaşlı adam portresi), fakat kimi yemek, kıyafet ve sahne örneklerinde iyileşir.

## Sızıntı ve nihai manifest

M3 eğitim ve iki pilot eşleşmesi önceki tüm yöntemlerle birlikte denetlendi. 34.086 benzersiz gerçek görsel, 18.000 AI, toplam 52.086 yol. Önceki 190.501 legacy taramasının kapsamı yeterliydi; 881 yeni seçili fiziksel dosya yeniden doğrulandı, 0 değişmiş dosya. Canonical cross-split exact/pHash ve DINO/CLIP semantic aday sayıları 0; yeni reserve 0. Önceki 24.694 real reserve aynen korundu. Önceki Qwen 612 legacy aday kaydı ve erişilemeyen 7 eğitim çiftiyle ilgili W3-C sınırlılığı geçerli. M3 manifest 36.000 satır, eşit gerçek/AI, eğitim gerçekleri M3, ortak select/calibration/test M2; aynı AI, ayrı SHA ve pixel SHA. M0/M1/M2 manifest hashleri değişmedi. M3, W3-F için ek adaydır; dedektör eğitimi yapılmadı.

Neon Medium, katı maskenin gürültülü proxy hatalarına hassas olduğunu ve yumuşak sınıf bonusunun anlamlı görsel eşleşmeleri koruyabildiğini bağımsız değerlendirmede belirtti; alt kuyruk, kapasite ve sızıntı kontrolü önerilerini kullandık. Neon'a görsel veya özel veri verilmedi. +0,10 tek yumuşak bonus ayarıdır; daha küçük bonus denenmedi.

## Yeniden üretim

Aşağıdaki komutlar repo kökünden, bağımsız geçici çıktı dizini ile çalıştırılır. Son `summarize_m3.py` için kayıtlı insan/Codex görsel puanları `m3_blind_results.csv` geçici dizine alınır.

```powershell
$src = 'results/g3w3/w3c'
$out = '<temporary directory>'
New-Item -ItemType Directory -Force $out
Copy-Item "$src/*" $out
$features = 'features/g3w3/w3c'
$project = 'D:/Bitirme Projesi'
python experiments/g3w3/m3_matching.py --source $src --out $out --features $features --split select
python experiments/g3w3/evaluate_m3.py --repo . --project $project --out $out --sheets '<blind sheets directory>'
python experiments/g3w3/m3_matching.py --source $src --out $out --features $features --split train --mode soft
python experiments/g3w3/audit_m3.py --repo . --project $project --source $src --out $out --features $features --chosen soft
Copy-Item results/g3w3/w3c_m3/m3_blind_results.csv $out
python experiments/g3w3/summarize_m3.py --source $src --out $out
```
