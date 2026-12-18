# W3-D2 — Eşleştirilmiş yeniden JPEG kodlama pilotu

D1 sonrası orijinal Qwen JPEG alt grubundaki Q95/4:2:0 yoğunluğu nedeniyle D2 küçük pilot olarak denendi. M2 ve M3 için ortak 60 eğitim ve 40 select istemi; her istemin 18 üretici AI ve gerçek eşi. Kol başına 2.160 train, 1.440 select satırı. D1 ve D2 aynı örnekler ve kontrol modeli ayarlarıyla karşılaştırıldı; örnekler önceki W3-D RC256 kayıtları kapsamındadır. D1 gerçek eğitim ortak profilinden kalite >=30 birleşik (kalite, alt örnekleme) örneklenerek her pair_id için bir sabit parametre seçildi; iki sınıfa ve iki yönteme aynı parametre uygulandı. 4.210 benzersiz pair_id/yol kodlama bellekte yapıldı; D1 dosyaları, boyutları, manifestleri korundu. Cal/test açılmadı. D2 modeli yalnız train, ölçüm yalnız select. 500 eşli istem-kümeli bootstrap.

## Select ROC-AUC

| Model | Ölçüt | D1 | D2 | Fark |
|---|---|---:|---:|---:|
| M2 | Format | .5000 | .5000 | 0 |
| M2 | JPEG profil | .7225 | .5000 | -.2225 |
| M2 | Codec+bpp | .7726 | .5936 | -.1790 |
| M2 | Geometri | 1.0000 | 1.0000 | 0 |
| M2 | RC256 teknik | .8234 | .8573 | +.0339 |
| M3 | Format | .5000 | .5000 | 0 |
| M3 | JPEG profil | .7301 | .5000 | -.2301 |
| M3 | Codec+bpp | .7674 | .5929 | -.1745 |
| M3 | Geometri | 1.0000 | 1.0000 | 0 |
| M3 | RC256 teknik | .8220 | .8585 | +.0366 |

D2-D1 RC256 farkı M2 %95 GA [.01633,.05081], M3 [.02202,.05161]. M2 codec farkı [-.24798,-.19676], M3 [-.25887,-.20203]. JPEG profil AUC'nin .50 olması çift başına aynı son profilin beklenen pozitif kontrolüdür. RC256 ayrımı arttı; bu özelliklerin içerik ve üretim izlerine de duyarlılığı nedeniyle artışın tamamının teknik yanlılık olduğu çıkarılamaz. Ortak son kodlama önceki sıkıştırma/renk alt örnekleme geçmişini eşitlemiyor. D2 her iki tarafta yeni yeniden sıkıştırma oluşturur; çözünürlük farkı sabittir.

Orijinal PNG/JPEG alt grupları (aynı alt gruba ait eşler birlikte, select): M2 RC256 orijinal JPEG .8132→.8637, PNG .8313→.8528; M3 JPEG .8205→.8699, PNG .8228→.8492. Ayrım her iki alt grupta arttı.

## Ek kodlama sadakati

M2 ve M3 ortak select (720 gerçek ve 720 AI): gerçek ortalama RC256 RGB PSNR 50.59 dB, luma SSIM .99723 (p05 .98942); AI PSNR 52.81 dB, SSIM .99892 (p05 .99678). Satırlar D1 ile D2'yi karşılaştırır; yerel kaynak/native çözünürlük sadakati veya dedektör doğruluğu ölçülmedi. Gerçekler ortalamada daha fazla piksel değişimi yaşadı. Kalite bandı ve format alt grubu çıktıları ayrıca saklandı.

## Karar

D2 bütün veri setine zorunlu ikinci kodlama olarak uygulanmayacak. Son profilin eşleşmesi açık fayda sağladı ancak RC256 teknik ayrımın artması ve ek asimetrik piksel değişimi nedeniyle D1 daha az müdahaleli ortak temel olarak kalıyor. Bu pilot D2'nin dedektör eğitim başarısına olumsuz etki yaptığını kanıtlamaz. Eğitimde eşli JPEG, kırpma ve çözünürlük denemeleri W3-E/G'de değerlendirilir. W3-F tüm M kollarında D1+A0 ortak başlangıcı korunur. Neon Medium bağımsız görüşünde ilk sıkıştırma geçmişi ve chroma geçmişine dikkat çekti; eşli bootstrap, kalite, alt grup ve ortak örnek kontrollerini uyguladık. Özel görsel aktarılmadı.

Yeniden üretim (repo kökü):

```powershell
python experiments/g3w3/d2_pilot.py --repo . --project 'D:/Bitirme Projesi' --out results/g3w3/w3d2
python experiments/g3w3/d2_diagnostics.py --repo . --out results/g3w3/w3d2
```
