# W3-E — Eşli augmentation hazırlığı ve hız pilotu

D2 pilotundan sonra dört W3-F kolunda D1 ortak temel, G3-W2'nin JPEG + kırpma/döndürme A0 reçetesi ortak başlangıç seçildi. A0/A1/A2/A1R geometrik ve kodlama planları W3-E'de hazırlandı ve işlendi; dedektör doğruluğuna göre seçim W3-G'de, kazanan eşleme ile yapılacaktır. W3-F eğitimi henüz başlatılmadı.

## Uygulama

- `w3e_augmentation.py` D1 manifest eğitim satırını alarak iki RC256 görüşü döndüren `training_views` normal girişini sağlar. Orijinal dosyalar değiştirilmez; yalnız train kabul edilir. Eski kaynakların mevcut özellikleri/akışı korunur.
- A0: G3-W2 `g3w_jpeg`, `g3w_kirpB`, `g3w_don` etiketleri ve mevcut dönüşümleri; %50 JPEG Q30–100 4:2:0, ikinci görüşte %50 log-düzgün 256–1024 kare kırpma veya dik açılı dönme. Yeni veri için kaynak anahtarına bağlı sabit branch RNG kullanılır; eski eğitim satır sırası farklı olduğu için eski sıra tabanlı branch atamasının birebir yeniden üretimi iddia edilmez. A0 görünüm dönüşümleri eski yardımcılar ile aynı.
- A1: JPEG kararı, kalite, ikinci görüş branch ve dönüş açısı pair_id'ye göre aynı. Kare kırpma 256 ile dört M alternatifinin gerçekleri ve ortak AI kısa kenarının en küçüğü arasından seçilir; bağımsız görüntü-içi konum. Bu ortak üst sınır, aynı AI görselinin dört yöntemde de aynı kalmasını sağlar.
- A2: A1 JPEG/branch ile ortak kısa kenar oranına göre kare kırpma. Dikdörtgen gerçek görsellerde toplam alan oranı birebir eşit olmayabilir; oran kısa kenara uygulanır.
- A1R: A1 ikinci görünümüne %50 olasılıkla en-boy oranı korunarak ortak kısa kenara kontrollü küçültme eklenir; görüntü büyütülmez, sonra ortak kırpma/dönme. Ayrı aday, W3-F A0 tabanına dahil değildir.
- Eğitim dışı görüntülerde rastgele augmentation yok; select/calibration temiz D1, nihai test W3-C orijinal. Orijinal val listesi de sonraki özgün format teşhisine korunur. A0 kaynak anahtarına, A1/A2/A1R ortak pair_id ve görüntü konumunun source_path anahtarına bağlı deterministiktir; seed42 pilotu.

## Tam plan kontrolü ve fiziksel pilot

Dört yöntemin 21.600 train satırının dört aday için 345.600 planı doğrulandı. 36 ortak AI eğitim örneği (18 üreticiden iki) ve dört M real karşılıkları üzerinde 2.304 RC256 görünüm gerçekten üretildi. Ortak AI görünüm hashleri dört M'de aynı; eşli yöntemlerde JPEG kararı/kalite, branch, kırpmanın gerçekleşmesi, dönüş ve ölçek hedefi eşit. Kalibrasyon/test görüntüsü açılmadı. EXIF yönü fiziksel render sırasında önceki G3-W2 kuralıyla uygulanır; kısa kenar üst sınırı yön değişiminden etkilenmez.

### M2 tam eğitim planı (oranlar)

| Ayar | Gerçek JPEG / AI JPEG | Gerçek kırpma / AI kırpma | Gerçek/AI medyan kalan alan, yalnız kırpılanlar | Gerçek/AI medyan ikinci görüş kısa kenarı |
|---|---|---|---|---|
| A0 | %50,15 / %49,54 | %24,69 / %49,57 | %40,52 / %24,71 | 439 / 1024 |
| A1 | %49,75 / %49,75 | %49,71 / %49,71 | %38,10 / %10,01 | 396 / 1024 |
| A2 | %49,75 / %49,75 | %49,71 / %49,71 | %52,71 / %66,02 | 426 / 1024 |
| A1R | %49,75 / %49,75 | %49,71 / %49,71 | %45,40 / %36,27 | 386 / 386 |

A1 uygulama oranı problemini çözerken AI'larda daha fazla alan kaybı oluşturuyor; A2 bu kaybı azaltır ama başlangıç/ikinci görüş boyutunu eşitlemez. A1R, seçilebilir çözünürlük adayında iki sınıfın ikinci görüş medyanını eşitler ve alan farkını azaltır. Bu sonuçlar geometrik plan ve render göstergeleridir, ağın AI tespit başarısı değildir. W3-G'ye A0, A1, A2 ve A1R seçenekleri hazır; deney maliyetine göre önce A0/A1R/A2 karşılaştırılabilir, karar ortak doğrulama ile alınır.

## GPU hız pilotu

Gerçek RTX GPU üzerinde M2 A0 72 görüntünün iki görüşü (144) dondurulmuş DINOv3-L/16, mevcut üç AVG L18/L23/L24, 3072 boyut, batch 24 ile geçirildi. Tüm değerler sonlu, 144×3072; GPU 49,30 görüş/sn (2,92 sn; model yükleme ve CPU render hariç). Görüş çifti başına ortalama CPU render A0 18,83 ms, kaynak dosya okuma hariç. Dört yöntemin yeni benzersiz eğitim kaynakları 35.254 (10.800 AI + 24.454 gerçek). A0 plan kaynak anahtarına bağlı olduğu için iki görünüm için 70.508 benzersiz çıkarım yapılabilir; ortak 7.200 temiz select/calibration görünümüyle yaklaşık 77.708 geçiş. GPU ölçümünden teorik alt sınır 26,3 dk; CPU render, IO, model yükleme, kaydetme ve eğitim süreleri hariç. W3-F toplam 5–8 saat planının kesin süresi değildir; W3-F feature çıkarımı başladığında gerçek hız tekrar ölçülür. Feature pilotunun .npy matrisi yerelde, dizin ve sonuç özeti repoda.

## Yeniden üretim

```powershell
python experiments/g3w3/w3e_pilot.py --repo . --project 'D:/Bitirme Projesi' --out results/g3w3/w3e --batch 24
```
