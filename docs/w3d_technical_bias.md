# W3-D — D0/D1 teknik veri yanlılığı ve JPEG hazırlama

## Kapsam

W3-C'nin dört sabit manifesti M0/M1/M2/M3 aynen korunarak D0 orijinal ve D1 kontrollü PNG→JPEG hazırlama karşılaştırıldı. D2 yeniden kodlama ve D3 çözünürlük dönüşümü yapılmadı. G3-W2 ve Realis kaynak kodları değişmedi. D0/D1 kontrol modelleri dedektör eğitimi değildir.

D1 profili dört yöntemin benzersiz 24.454 gerçek eğitim görüntüsünden çıkarıldı. Geçerli tahmini kalite ve alt örneklemesi bulunan 23.756 görüntü 184 birleşik profil oluşturdu; 698 belirsiz profil örnekleme dışında kaldı. Rastgelelik tohumu 20261218, bölüm başına en büyük kalan yöntemiyle tam profil sayısı tahsisi ve sabit permütasyon. AI görseli için profil dört yöntemde de aynı. D1 yalnızca train/select/calibration PNG'lerini dönüştürür; mevcut JPEG gerçek/AI dosyaları, boyutlar, istem grupları ve bölüm üyelikleri korunur. Test manifestinde kaynak satırlar aynıdır ve test görüntü dosyaları açılmadı. Pillow 10.4.0 kullanıldı. Qwen JPEG profili W3-A'da doğrulanan Q95/4:2:0, GenImage kalite tahminleri W3-B kayıtlarındandır.

| Bölüm | D1 PNG→JPEG | İşlenmiş bölümde JPEG toplamı (AI+gerçek) |
|---|---:|---:|
| train | 5.971 | 21.600 |
| select | 1.023 | 3.600 |
| calibration | 1.009 | 3.600 |
| test | 0 | Orijinal 7.200 satır; değiştirilmedi |
| Toplam | 8.003 | 28.800 JPEG geliştirme satırı |

2.002 test AI PNG'si orijinal bırakıldı. Yerelde 8.003 JPEG, 3.029.793.951 bayt; repo `data/g3w3/w3d/jpeg` altında Git dışında saklanır. Dört yeni manifest 36.000'er satırdır ve `D:/Bitirme Projesi` köküne göre `path` çözülür. Türetilmiş yol `ai-content-detection/data/g3w3/w3d/jpeg/...`; `source_path`, kaynak dosya/piksel SHA-256 ve işlem alanları saklanır. W3-C orijinal manifestleri değiştirilmedi. Yeniden üretim için dönüşüm planı, çıktı hashleri ve quantization table hashleri kayıtlıdır.

## Teknik kontrol modeli

Sabit HistGradientBoosting (100 iterasyon, 15 yaprak, L2=1, seed=42); altı özellik grubu. Dosya kontrolü: 21.600 train ve 3.600 select satırı/kol. RC256 kontrolü: 600 eğitim isteminden sabit tohumla seçilen 100 istem ve bütün 18 üretici (3.600 train satırı/kol), bütün 3.600 select satırı/kol. Toplam 10.711 benzersiz D0 RC256 yol ve 2.017 yeni D1 yol; ortak yollar tekrar işlenmedi. RC256 aynı mevcut bicubic kısa kenar/merkez kırpma geometrisini kullanır. Luma/chroma gradyanları, yüksek/orta DCT enerjisi, Laplasyen, gauss residual, 8-piksel faz istatistiği kullanılır. Bu özellikler teknik farklarla birlikte içerik ve gerçek üretim izlerine de duyarlı olabilir; AUC tek başına yanlılığın kesin kaynağını göstermez. Train ile select farklı istem gruplarıdır. Kalibrasyon/test model fit ve skorlamada kullanılmadı. Ortak select nedeniyle dört kol bağımsız tekrar olarak kabul edilmez. D0-D1 farkının %95 aralıkları 500 eşli istem-kümesi bootstrap çekimiyle hesaplandı.

### Select ROC-AUC

| Yöntem | Format D0/D1 | JPEG kalite+alt örnekleme+format D0/D1 | Codec+bpp D0/D1 | Geometri D0/D1 | RC256 teknik D0/D1 |
|---|---|---|---|---|---|
| M0 | .7842/.5000 | .9975/.7316 | .9975/.7881 | 1/1 | .8321/.8386 |
| M1 | .7842/.5000 | .9975/.7060 | .9970/.7757 | 1/1 | .8188/.8242 |
| M2 | .7842/.5000 | .9975/.7208 | .9975/.7864 | 1/1 | .8347/.8425 |
| M3 | .7842/.5000 | .9975/.7221 | .9975/.7872 | 1/1 | .8348/.8416 |

Tüm dosya özellikleriyle AUC yaklaşık 1 olarak kaldı; geometri tek başına zaten 1. D1 format ipucunu tamamen kaldırdı. M2 codec AUC değişimi −.27664 (%95 GA −.29387, −.261998), M3 −.27536 (GA −.29448, −.25921). M2 RC256 farkı +.00787 (GA −.00079, +.01705), M3 +.00680 (GA −.00289, +.01588). RC256 teknik ayırımın azaldığına dair kanıt yok; bu artışların GA'sı sıfırı içeriyor. D1'in son kodlama profilini dengelemesi piksel düzeyindeki sıkıştırma geçmişi, geometri farkı ve üretim izlerini eşitlemez.

### Orijinal AI formatı alt grubu (M2 select)

| Probe | Alt grup | D0 AUC | D1 AUC |
|---|---|---:|---:|
| Codec | Orijinal PNG (1023 AI) | 1.0000 | .5132 |
| Codec | Orijinal JPEG (777 AI) | .9942 | .9942 |
| RC256 | Orijinal PNG | .8249 | .8360 |
| RC256 | Orijinal JPEG | .8475 | .8512 |

Select'te birleşik format+kalite+alt örnekleme TV mesafesi .9883'ten .4339'a düştü. D1 sonrası Q95/4:2:0 ortak select gerçeklerin %1,17'sinde, AI'ların %43,61'inde kalıyor. M2 train AI medyan bayt/piksel 1,0775→.3145, gerçek .3317. Bu sonuçlar format ve bpp farkının azaldığını, mevcut Q95 JPEG'lerin ayrıca kontrol edilmesi gerektiğini gösteriyor.

## Görüntü kalitesi pilotu

97 örnek; üretici başına dört rastgele dönüşüm, kalite aralıklarından seçilen örnekler ve Q<30 olan 13 örneğin tamamı. 13 düşük kalite tüm dönüşümlerin %0,162'sidir; gerçek profil dağılımı nedeniyle seçildi. Örnek tasarımı kalite kuyruklarını fazla temsil ettiği için genel nüfusa ağırlıksız ortalama çıkarılmaz. PSNR RGB, SSIM luma; semantik insan puanı değildir.

| JPEG kalite aralığı | n | Ort. PSNR dB | Ort. SSIM | Min. SSIM |
|---|---:|---:|---:|---:|
| <30 | 13 | 30,28 | .8910 | .8031 |
| 30–69 | 5 | 33,90 | .9607 | .9457 |
| 70–89 | 24 | 36,84 | .9673 | .9117 |
| 90–94 | 19 | 40,53 | .9851 | .9635 |
| 95–100 | 36 | 45,72 | .9935 | .9835 |

D1, en az müdahale eden JPEG hazırlama adayıdır. D1 sonrası format yanlılığı ortadan kalktı, ancak mevcut Q95 JPEG kümesi, çözünürlük ve RC256 teknik ayrım kaldı. D1'in nihai dedektör performansına etkisi W3-F'te ölçülmelidir. W3-E/G aşamasında kontrollü JPEG/çözünürlük augmentation ve A0/A1 karşılaştırması gerekir. D2 kapsamı koşullu küçük pilot olarak kalır; dört varyantın ortak AI yol/profil tutarlılığı korunmalıdır. Orijinal JPEG/PNG select listesi de varsa D1 ile eğitilen dedektörün özgün format performansını ayrı teşhis etmek için korunmuştur. Test, eşik veya aday seçimi için açılmaz.

Neon Medium bağımsız tasarım değerlendirmesinde ortak kalite+alt örnekleme, örnekleme havuzu, Q95 yığılması, RC256 geometri ve kaynak format alt grup raporunu önerdi. Profil, alt gruplar, geometri pozitif kontrolü ve istem bootstrap uygulanmıştır. Neon'a hiçbir görsel, kişisel veri veya sınav örneği gönderilmedi.

## Yeniden üretim

Repo kökünden, ayrı geçici çıktı dizini veya `results/g3w3/w3d`:

```powershell
$project = 'D:/Bitirme Projesi'
$out = 'results/g3w3/w3d'
$derived = 'data/g3w3/w3d/jpeg'
python experiments/g3w3/prepare_d1.py --repo . --project $project --out $out --derived $derived
python experiments/g3w3/probe_d0_d1.py --repo . --project $project --out $out --derived $derived
python experiments/g3w3/quality_d1.py --project $project --out $out --derived $derived
python experiments/g3w3/audit_d1.py --repo . --out $out --derived $derived
```

JPEG üretimi Pillow 10.4.0, teknik probe scikit-learn 1.6.1 ve SciPy 1.13.1, kalite örneği scikit-image 0.24.0 ile gerçekleştirilmiştir. Farklı encoder sürümleri bayt hashlerini değiştirebilir. Kaynak görüntüler daima korunur.

## Son veri bütünlüğü denetimi

Projenin gerçek hedef data klasörüne kopyalanan 8.003 türev JPEG'in tamamı yeniden okunarak dosya SHA-256, RGB piksel SHA-256, boyut, JPEG biçimi ve bayt sayısı dönüşüm indeksine göre doğrulandı. Dört manifestin 49.654 benzersiz etkin yolu arasında farklı bölümlerde tam dosya/piksel veya kaynak hash çakışması sıfır; yeni JPEG'lere karşı W3-C canonical pHash taramasında farklı bölüm adayı sıfır. Test görsellerinin mevcut kayıtlı hashleri kullanıldı; test dosyası açılmadı. Eski W3-C sızıntı çalışmasının kalan erişim belirsizliği aynen geçerli. Denetim çıktısı `d1_audit_summary.json`.
