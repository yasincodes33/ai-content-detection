# Veri Kartı: GenImage (işlenmiş havuz, temizlenmiş sürüm)

> **Kapsam notu · 13 Aralık 2026**
> Bu kart 13 Ekim tarihli havuz ve mini v2 tasarımını belgeliyor. Aşağıdaki açık işler ve planlar o tarihe aittir. G3-W2'nin son eğitim kümesi, seçim için ayrılan 64.000 satır ve 99.989 satırlık sınav için [deney rehberini](experiments.md) ve [model kartını](model_card_g3w2.md) kullanın. Eski ve yeni bölmeleri aynı deneyin sonuçları gibi birleştirmeyin.

*Gebru vd. (2021) "Datasheets for Datasets" şablonuna göre hazırlanmıştır.*

| | |
|---|---|
| **Proje** | Yapay Zekâ ile Üretilmiş Görüntü ve Videoların Açıklanabilir Tespiti (KTÜN Bilgisayar Mühendisliği Bitirme Projesi) |
| **Danışman** | Prof. Dr. Erkan Ülker |
| **Kart sürümü** | 0.2 (taslak), 13 Ekim 2026 |
| **Veri sürümleri** | Havuz `*_jpeg96`, parmak izi `fingerprints_v1`, bayraklar `flags_v2`, bölme `mini_v2` |
| **Kaynak veri seti** | GenImage (Zhu vd., NeurIPS 2023 Datasets & Benchmarks) |
| **Boyut** | 2.680.967 görüntü (1.331.167 gerçek + 1.349.800 sahte); 183'ü karantinada |
| **Görev** | İkili sınıflandırma: gerçek (ImageNet fotoğrafı) / sahte (8 jeneratörden biri) |

---

## 1. Motivasyon

**Veri seti hangi amaçla kullanılıyor?**
Yapay zekâ ile üretilmiş görüntülerin tespiti ve tespit modellerinin **görmediği jeneratörlere genellenebilirliği** (G1–G7 deneyleri). GenImage, aynı içerik dağılımında (ImageNet'in 1000 sınıfı) 8 farklı jeneratörden sahte görüntü sunduğu için jeneratörler arası karşılaştırmaya uygundur.

**Neden yalnızca indirip kullanmıyoruz?**
Literatür, GenImage'ın gerçek ve sahte sınıfları arasında içerikten bağımsız farklar taşıdığını göstermiştir (Grommelt vd., 2024): gerçekler JPEG, sahteler PNG; gerçeklerin boyutu değişken, sahteler sabit boyutlu. Dedektörler bu farkları öğrenebilir. Bu kart, bu farkları nasıl ölçtüğümüzü, hangilerini giderdiğimizi ve hangilerinin kaldığını belgeler.

---

## 2. Bileşim

### 2.1 Jeneratörler

| Kısa ad | Jeneratör | Aile | Çözünürlük | Koşullama |
|---|---|---|---|---|
| `midjourney` | Midjourney V5 | Ticari | 1024×1024 (%99,9) | Metin ("photo of {sınıf}") |
| `sd14` | Stable Diffusion V1.4 | Latent difüzyon | 512×512 | Metin |
| `sd15` | Stable Diffusion V1.5 | Latent difüzyon | 512×512 | Metin |
| `wukong` | Wukong | Latent difüzyon | 512×512 | Metin (Çince) |
| `vqdm` | VQDM | Latent difüzyon | 256×256 | Metin (ImageNet sınıf adı istem olarak)¹ |
| `adm` | ADM | Piksel difüzyon | 256×256 | ImageNet sınıf etiketi |
| `glide` | GLIDE | Piksel difüzyon | 256×256 | Metin |
| `biggan` | BigGAN | GAN | 128×128 | ImageNet sınıf etiketi |

¹ GenImage makalesi VQDM'in koşullandırmasını açıkça yazmıyor. Grommelt vd. (2024, §2.2) VQDM'i MJ, SD, Wukong ve GLIDE ile birlikte ImageNet sınıf adlarını istem olarak kullanan metinden görüntüye modeller arasında sayıyor; ADM ve BigGAN sınıf koşullu. GenImage kod deposundan henüz teyit edilmedi.

Gerçek görüntülerin hepsi ImageNet-1k'dan gelir. Her jeneratörün kendi gerçek alt kümesi vardır; alt kümeler birbirinden ayrıdır.

### 2.2 Sayılar (karantina sonrası)

| Jeneratör | Train sahte | Train gerçek | Test sahte | Test gerçek |
|---|---:|---:|---:|---:|
| midjourney | 161.997 | 161.701 | 6.000 | 6.000 |
| sd14 | 161.997 | 162.000 | 6.000 | 6.000 |
| sd15 | 165.863 | 153.274 | 7.991 | 8.000 |
| wukong | 162.000 | 160.739 | 6.000 | 6.000 |
| vqdm | 161.999 | 162.000 | 6.000 | 6.000 |
| adm | 161.992 | 157.453 | 6.000 | 6.000 |
| glide | 161.971 | 162.000 | 5.999 | 6.000 |
| biggan | 161.992 | 162.000 | 5.999 | 6.000 |
| **Toplam** | **1.299.811** | **1.281.167** | **49.989** | **50.000** |

"Test", GenImage'ın resmî `val` bölümüdür (gerçekleri ImageNet val'dır). Bu projede resmî test yalnızca G1–G7'de kullanılır, hiçbir karar onunla verilmez.

### 2.3 Sınıf kapsamı
Sahtelerde her jeneratör 1000 sınıfın hepsini kapsar (train'de sınıf başına ~162, SD1.5'te 166). Gerçeklerde **boş sınıflar** vardır:

| Jeneratör | Boş gerçek sınıfı | Tipik değerin altında kalan sınıf |
|---|---:|---:|
| sd15 | 42 | 105 |
| adm | 15 | 42 |
| wukong | 5 | 15 |
| midjourney | 0 (en az 84 görüntü) | 5 |

Bu boşluklar sahte ile gerçek arasında içerik dengesizliği yaratabileceği için bütün bölmeler **ImageNet sınıfına göre tabakalı** ve her sınıfta **gerçek sayısı = sahte sayısı** olacak şekilde kurulur (bkz. §6).

### 2.4 Yardımcı veri setleri (sıkıştırılmamış sahteler)
Havuzdaki sahteler JPEG'e çevrildiği ve orijinal PNG'ler silindiği için, sıkıştırılmamış sahteler yalnızca iki yerde kaldı. İkisi de **silinmemelidir**.

| Set | İçerik | Kullanım |
|---|---|---|
| **ValPng** | Resmî testin sahtelerinin PNG halleri (8 jeneratör, 50.000) | S1-b: PNG ↔ Q96 çevirme testi (yalnızca ölçüm) |
| **Tiny-GenImage** | GenImage'ın birebir alt kümesi; 7 jeneratör (SD1.4 yok), jeneratör başına train 2.000+2.000, val 500+500; sahteler PNG | S1-a: PNG ile Q96 eğitiminin karşılaştırılması |

Tiny val, GenImage val'ın (resmî test) alt kümesi olduğu için Tiny val üzerinde karar verilmez.

### 2.5 Dış değerlendirme seti: MS COCOAI (G5)
GenImage dışındaki, daha yeni jeneratörlere genellemeyi ölçmek için kullanılır (Roy vd., 2026; Hugging Face'te `Defactify_Image_Dataset`, yerelde HF `datasets` önbelleği olarak).

| | |
|---|---|
| **İçerik** | 16.000 MS COCO görüntü–altyazı çifti; her altyazıdan 5 jeneratörle birer görüntü: SD 2.1, SDXL, SD 3, DALL·E 3, Midjourney v6. Toplam 96.000 (train 42.000 / val 9.000 / test 45.000) |
| **Kullanım** | Yalnızca değerlendirme (G5). Eğitime ve karar verilen hiçbir aşamaya girmez |
| **Lisans** | Belirtilmemiş (HF lisans alanı boş). COCO görüntüleri Flickr kaynaklı ve farklı CC lisanslarında; DALL·E 3 ve Midjourney çıktıları servis koşullarına tabi. Yeniden dağıtım yok |
| **Belgelenmemiş noktalar** | Üretim ayarları (adım sayısı, örnekleyici, guidance) ve gerçeklerin hangi COCO bölümünden alındığı yazılmamış. DALL·E 3 ve Midjourney v6 çıktıları küçültülmüş |
| **Bilinen bias** | Boyut kısayolu (bizim ölçümümüz; 11 Ekim'de 800 + 800 satırlık örneklemde bulundu, 13 Ekim'de tam sette doğrulandı, aşağıda): her jeneratör tek bir kare boyutta (SD 2.1 768², SDXL ve SD 3 1024², DALL·E 3 270², MJ v6 436²); COCO gerçekleri değişken boyutlu (en uzun kenar ≤ 640, %3,4'ü kare). Makalenin "aynı doğal çözünürlük, yeniden boyutlandırma yok" ifadesi (Bölüm 3.3) meta veriyle uyuşmuyor. G5'te boyut kontrollü satır (kısa kenar 512 + merkez kırpma) ve yalnızca boyutla LR tavanı bu yüzden raporlanacak |
| **Sıkıştırma** (tam set, 13 Ekim) | 96.000 görüntünün **hepsi**, gerçekler dahil, JPEG **Q75 4:2:0**, RGB, JFIF; EXIF, ICC ve progresif kodlama yok. Gerçekler yeniden kodlanmış: 549 gerçekte orijinal dosyanın yorum alanı korunmuş, bazıları eski kaliteyi yazıyor (ör. "quality = 90"); Q75 4:2:0 ve korunan yorum alanı PIL'in varsayılan kaydetme davranışıyla uyumlu (bizim yorumumuz). Biçim ve JPEG profili kısayolu bu sette kapalı (iki taraf aynı profil), ama profil GenImage hattından (sahteler Q96 4:4:4) farklı. Q96 hattı uygulanmaz, görüntüler olduğu gibi kullanılır |
| **Boyut ve ölçek** | Gerçekler: 842 farklı boyut, uzun kenar %84,5'inde 640 (yeniden boyutlandırılmamış COCO), %2,5'i kare, kısa kenar medyanı 428. Sahteler: SD 2.1 768², SDXL ve SD 3 1024², DALL·E 3 270² (%0,5'i 351²), MJ v6 436² (1 görüntü 630²). Yalnızca boyutla gerçek/sahte AUC 1,000, yalnızca "kare mi" 0,989; 5 jeneratörlü kaynak tanımada yalnızca boyut %80 doğruluk (SDXL ile SD 3 aynı boyutta). Yalnızca bpp ile AUC 0,57 (jeneratör bazında 0,59–0,74) |
| **Sayılar ve hizalama** | Her kaynak train 7.000 / val 1.500 / test 7.500; Label_A ile Label_B tutarlı. 9.884 farklı altyazı metni; 8.330'u tam olarak 1 gerçek + 5 sahte. Kalanlar birden fazla grupta tekrar eden altyazı metinleri; bölümler arasında geçen 55 metnin hepsi bu türden (grup sızıntısı işareti yok, ama tekrar eden metinlerde gruplar ayırt edilemiyor). Ayrıntı: `results/cocoai/`, `notebooks/12_cocoai_metadata` |

---

## 3. Toplama süreci

1. **İndirme:** GenImage, Kaggle aynasından parça parça indirildi.
2. **Doğrulama:** Dosya listesi, Grommelt vd. (2024) tarafından yayımlanan GenImage metadata'sıyla (Harvard Dataverse, doi:10.7910/DVN/AKDIHF, v2, dosya MD5'i `2242b70f…` doğrulandı) dosya düzeyinde karşılaştırıldı.
   - Gerçekler: 1.331.167, resmî sayıyla birebir aynı.
   - Sahteler: resmî 1.350.000'den **17 eksik**. 17'sinin hepsi metadata yazarlarının bozuk dosya listesinde (`corrupted_files.txt`) yer alıyor:
     - 11 dosya Kaggle'da bozuk olarak indi: ADM 6, BigGAN 4, GLIDE 1.
     - 6 dosya Kaggle'da hiç yok: Midjourney sınıf 208'den 3, SD1.4 sınıf 33'ten 3.
   - GLIDE'da 1 adet 0 baytlık dosya listeleme sırasında atlanır.
3. **Okunabilirlik:** Parmak izi taramasında (`src/data/fingerprint.py`) 2.681.150 dosyanın tamamı hatasız açıldı.

---

## 4. Ön işleme: sıkıştırma hizalaması

**Sorun:** Gerçekler ImageNet'ten JPEG olarak gelir (çoğu Q96). Sahteler kayıpsız PNG'dir. Dosya formatı tek başına sınıfı ele verir (bkz. §7, S1-c senaryo 1: AUC 1,000).

**Uygulanan işlem** (`notebooks/01_jpeg96_compression.ipynb`):
- **Sahteler:** PIL ile RGB'ye çevrilip **JPEG Q96, 4:4:4 renk örneklemesi** ile kaydedildi.
- **Gerçekler:** Byte byte kopyalandı, yani yeniden sıkıştırılmadı.

Q96, ImageNet gerçeklerinin en sık kalitesi olduğu için seçildi. 4:4:4 örnekleme, renk bilgisinin sahtelerde de kaybolmaması için tercih edildi.

**Etkisi (medyan bit/piksel):**

| Jeneratör | Sahte, önce (PNG) | Sahte, sonra (Q96) | Gerçek |
|---|---:|---:|---:|
| midjourney | 9,40 | 2,57 | 4,70 |
| sd14 | 14,06 | 4,86 | 4,72 |
| sd15 | 14,02 | 4,83 | 4,78 |
| wukong | 14,22 | 5,35 | 4,73 |
| vqdm | 13,53 | 4,93 | 4,71 |
| adm | 14,59 | 4,59 | 4,75 |
| glide | 9,36 | 3,11 | 4,71 |
| biggan | 14,61 | 5,81 | 4,71 |

Toplam sahte boyutu 466,4 GB'tan 155,8 GB'a indi (%33,4). Ayrıntı: `results/compression_size_summary.csv`.

---

## 5. Gürültü analizi ve temizleme

### 5.1 Yöntem
Bütün havuzun tek geçişte parmak izi çıkarıldı (`data/fingerprints_v1`): MD5, 64 bit algısal hash (pHash: 32×32 gri görüntünün DCT'si), parlaklık ve kontrast istatistikleri, dosya üst verisi (EXIF, ICC, JPEG kalitesi ve örneklemesi).

| Katman | Yöntem | Durum |
|---|---|---|
| Birebir kopya | MD5 grupları | Tamamlandı |
| Yakın kopya | pHash (Hamming ≤ 4, blok indeksleme) + piksel korelasyonuyla doğrulama (64×64 gri NCC > 0,9) | Tamamlandı (test ↔ train) |
| SD ikizleri | Dosya adı eşleştirme + pHash/NCC | Tamamlandı |
| Etiket hatası | Sahtelerde toplu MD5 tekrarı (≥ 10) | Tamamlandı |
| Dejenere üretim | Otomatik aday (std < 3 ya da siyah oranı > 0,95) + 3 aşamalı elle inceleme | Tamamlandı |
| Üst veri ve dağılım bias'ı | K6 bayrakları + S1-c | Tamamlandı (dosya düzeyi) |
| Görünmez filigran | `invisible-watermark` dwtDct kod çözücü, SD v1 yükü "StableDiffusionV1"; pozitif kontrollü | Tamamlandı: yok (§5.2) |
| Anlamsal yakın kopya | **CLIP ViT-B/32** gömmeleri; Ramos vd. (2025) eşikleri: katı ≥ 0,98, yumuşak 0,95–0,98. Eşikler yalnızca ViT-B/32 için seçilmiş (Ramos vd., §6.2), başka kodlayıcıya aktarılamaz; bu yüzden ana backbone'lardan ayrı bir geçiş | Bekliyor (K3-v2, v2 manifestinden önce) |
| Fotoğraf olmayan gerçekler | CLIP sıfır atış + elle kontrol | Bekliyor |
| Confident learning ve elle etiket denetimi (400 görüntü) | Model tahminleri | Bekliyor |
| Temizleme ablasyonu | Temiz ve ham train ile aynı model | Bekliyor |

### 5.2 Bulgular

**Test ↔ train birebir kopyalar.** Testteki 799 gerçeğin (%1,598) ve 12 sahtenin train'de birebir kopyası var. GenImage test gerçekleri ImageNet val'dan geldiği için doğru karşılaştırma ImageNet val sayılarıdır. Üç bağımsız yöntem aynı aralıkta buluşuyor:

| Kaynak | Yöntem | ImageNet val'ın train'de kopyası |
|---|---|---:|
| Ramos vd. (2025, §7.1, Tablo 3) | CLIP ViT-B/32, kosinüs ≥ 0,98 (katı) | 789 (%1,58) |
| Vasudevan vd. (2022) | Makaledeki kopya analizi | 797 (%1,594) |
| Bu çalışma | MD5 (birebir) | 799 (%1,598) |

Bu örtüşme, kendi tespit pipeline'ımızın bağımsız bir doğrulaması. Ramos vd. ayrıca ImageNet val için %1,78 yumuşak sızıntı (kosinüs 0,95–0,98) bildiriyor; bu kısım birebir kopya olmadığı için MD5 ile yakalanamaz (bkz. §8).

**Train içi birebir kopyalar.** 6.633 MD5 grubu (13.551 dosya). Çoğu aynı ImageNet fotoğrafının birden fazla jeneratörün gerçek klasörüne düşmesinden kaynaklanıyor.

**Doğrulanmış yakın kopyalar.** pHash adayları piksel korelasyonuyla doğrulandı: 267 çift, 260 test görüntüsü. Bunların 195'i SD ikizi, 55'i gerçek-gerçek, 9'u sahte-sahte, 2'si sınıflar arası.

**SD1.4 ↔ SD1.5 ikizleri.** İki jeneratörün sahteleri aynı sınıf ve sıra numarasıyla üretilmiş (`<sınıf>_sdv4_<i>` ↔ `<sınıf>_sdv5_<i>`), büyük olasılıkla aynı istem ve seed ile. Toplam **166.463 çift**; piksel korelasyonu medyanı 0,80 ve çiftlerin ~%20'sinde 0,9'un üzerinde.

| | SD1.5 train | SD1.5 test |
|---|---:|---:|
| **SD1.4 train** | 160.562 | 5 |
| **SD1.4 test** | **3.586** | 2.310 |

SD1.4'ün 6.000 test görüntüsünün **3.586'sının (%60) ikizi SD1.5'in train'inde**. SD1.5 ile eğitilip SD1.4 üzerinde ölçülen bir sonuç, bu yüzden şişmiş çıkar. Literatürde bildirilmiş bir bulgu değil.

**Etiket hatası (rick.jpeg).** SD1.5'te "sahte" etiketli **146 görüntünün** (137 train, 9 test) MD5'i aynı. Bunlar aslında CompVis `txt2img` betiğinin NSFW filtresine takılan çıktıların yerine koyduğu sabit gerçek bir fotoğraf. Yani etiket yanlış. GenImage için literatürde bildirilmemiş.

**Dejenere üretimler.** Otomatik eşik 398 aday buldu. Elle inceleme süreci:

| Aşama | İncelenen | İşaretlenen |
|---|---:|---:|
| Otomatik aday (std < 3 ya da siyah oranı > 0,95) | 2.681.150 | 398 |
| 1. tur, değerlendirici A | 398 | 325 |
| Gerçekler çıkarıldı (kural: gerçekler K2 ile dışlanmaz) | 325 | 312 |
| 2. tur, değerlendirici A (kontrastı açılmış görünüm) | 312 | 88 |
| 2. tur, değerlendirici B (kontrastı açılmış görünüm) | 312 | 37 |
| Uzlaştırma (yalnızca anlaşmazlıklar) | 93 | 21 |
| **Nihai K2** | 312 | **37** |

- **Değerlendiriciler:** A proje öğrencisi; B yapay zekâ destekli görsel kontrol.
- **Uzlaştırma öncesi uyum:** %70,2, Cohen κ = 0,11. Anlaşmazlığın büyük kısmı ölçütün farklı yorumlanmasından geliyordu: A, BigGAN'ın düşük kaliteli "dijital saat" (sınıf 530) üretimlerini (55 görüntü) bozuk saymıştı.
- **Yazılı ölçüt:** "Kontrast açılınca tanınabilir bir nesne ya da sahne yoksa dejenere say; kalite düşüklüğü sebep değildir." Ölçüt netleşince anlaşmazlıkların hepsi uzlaştırmada çözüldü.
- **Düzeltme yapılmadı:** Kontrast germe gibi işlemler jeneratör izini değiştireceği ve yalnızca bir alt kümeye uygulanırsa yeni bir kısayol yaratacağı için görüntüler onarılmadı.
- **Sonuç:** Nihai 37 görüntünün dağılımı GLIDE 29, BigGAN 5, ADM 2, VQDM 1. Hepsi tek renk, boş ya da anlamsız doku.

**Görünmez filigran yok.** SD'nin referans betiği (CompVis `txt2img.py`) çıktılara "StableDiffusionV1" yükünü dwtDct yöntemiyle gömüyor; bu, dosya biçiminden bağımsız bir kısayol olabilirdi. SD1.4, SD1.5 ve Wukong'dan 200'er resmî test sahtesi hem ham PNG (ValPng) hem Q96 hâlinde ve 197 gerçek tarandı: 1.397 görüntünün hiçbirinde filigran okunmadı; bit uyumu her grupta 0,50 (gerçeklerle dağılım farkı yok, Mann-Whitney p ≥ 0,36). Pozitif kontrol: aynı PNG'lere filigran gömülünce PNG'de %73,5, Q96 4:4:4 sonrasında %78 oranında okundu (yöntemin kendi duyarlılığı). Buna göre filigranlı görüntü oranı jeneratör başına en fazla ~%2 (tek yönlü %95). Karantinadaki rick.jpeg görüntüleri de filigransız; betik filigranı NSFW değişiminden sonra gömdüğü için GenImage yazarları filigran adımını büyük olasılıkla kapatmış (bizim çıkarımımız). Yalnızca standart yük ve yöntem sınandı. Ayrıntı: `results/watermark_check*`, `notebooks/11_watermark_check`.

**Üst veri.** Gerçeklerin %7,1'inde EXIF, %28,3'ünde ICC profili var; sahtelerin hiçbirinde yok. 20.869 gerçek dosya gri (L modu). Piksel düzeyinde renksiz görüntüler sahtelerde de bulunuyor (örneğin Midjourney'de ~%5,6).

### 5.3 Temizleme kuralları
Kural, dosyayı silmez; bayrak tablosunda işaretler (`data/noise/flags_v2.parquet`).

| Kural | Tanım | Train | Test | Uygulama |
|---|---|---:|---:|---|
| **K1** etiket hatası | Sahtelerde aynı MD5 ≥ 10 kez (rick.jpeg) | 137 | 9 | Her yerden dışla (karantina) |
| **K2** dejenere | Elle inceleme sonucu içeriksiz | 35 | 2 | Her yerden dışla (karantina) |
| **K3** sızıntı | Test görüntüsünün train'deki birebir kopyası, doğrulanmış yakın kopyası ya da SD ikizi | 4.634 | – | Train ve val'den dışla; test aynen kalır |
| **K4** SD ikizi | İkiz anahtarı | 332.926 dosya | | İkizler aynı bölüme düşer |
| **K5** train içi tekrar | Train'de aynı MD5'in ikinci ve sonraki kopyaları | 6.080 | – | Dışla (ilk kopya kalır) |
| **K6** analiz bayrakları | EXIF, ICC, gri dosya, CMYK/RGBA, JPEG profili Q96 4:4:4 değil, kısa kenar < 224 | | | Tutulur; bias analizinde kullanılır |

**Test seti politikası.** Ramos vd. (2025) önerisine uygun olarak sızıntı **train tarafında** kesilir. Resmî test yalnızca K1 ve K2 (yanlış etiketli ya da içeriksiz 11 görüntü) kadar küçülür ve **99.989 görüntü** olur. Böylece sonuçlar literatürle karşılaştırılabilir kalır.

**Karantina.** K1 ve K2'ye takılan 183 dosya havuzdan `GenImage_quarantine/` klasörüne taşındı (MD5 taşımadan önce ve sonra doğrulandı). Dizin dosyası: `results/noise/quarantine_index.csv`. İşlem geri alınabilir. Tez görselleri için kopyalar `data/noise_archive/` altında saklanıyor.

**Temizlik sonrası kullanılabilir train.** Sahte 1.296.200, gerçek 1.274.374. Jeneratör başına en az %97,8 kalıyor; en çok kaybeden SD1.5 sahteleri (−3.722).

---

## 6. Bölmeler

### 6.1 Resmî test
GenImage `val` eksi 11 görüntü = 99.989. Yalnızca G1–G7'nin nihai değerlendirmesinde kullanılır.

### 6.2 mini_v2 (karar aşaması)
`configs/splits/mini_v2.csv`, kopyası `GenImage_mini_v2/`.

| Bölüm | Jeneratör başına | Toplam | Kullanım |
|---|---|---:|---|
| fit | 4.000 sahte + 4.000 gerçek | 64.000 | Model eğitimi |
| dev | 1.000 + 1.000 | 16.000 | Karar: backbone, ön işleme, augmentation |
| test | 1.000 + 1.000 | 16.000 | Mini aşamanın sonunda **bir kez** |

**Kurallar:**
- Üç bölüm de GenImage train'inden gelir.
- K1, K2, K3 ve K5'e takılan görüntüler aday olamaz.
- Her ImageNet sınıfında gerçek sayısı = sahte sayısı (su doldurma ile tabakalama).
- **Kalite filtresi yok.** Aday havuzdan tabakalı rastgele örnekleme yapıldı; estetik puan, çözünürlük ya da JPEG kalitesine göre eleme yok (boyut ve JPEG profili filtreleri yalnızca ablasyon olarak ele alınır). Küratörlü benchmark'larda bu tür filtreler sahte doğruluğunu 20 puana kadar değiştirebildiği için (Li vd., 2025, Ek A.5, Tablo 17) bu sette elde edilen sayılar küratörlü setlerin sayılarıyla doğrudan karşılaştırılmamalı.

**Sabit bölüm ataması.** Her görüntüye `u = md5(seed:anahtar)` ile [0, 1) aralığında sabit bir sayı atanır:
- u < 1/9 → dev
- 1/9 ≤ u < 2/9 → test
- u ≥ 2/9 → fit

SD ikizleri aynı anahtarı paylaştığından **asla farklı bölümlere düşmez**. Tam v2'de val için u < 1/9, train için u ≥ 1/9 kullanılacağından mini set, tam v2'nin alt kümesi olacak.

**Doğrulama:** Kotalar, sınıf dengesi, bölümler arasında MD5 tekrarı olmaması, ikiz bütünlüğü ve deterministiklik (aynı seed → aynı manifest) otomatik olarak doğrulandı. Resmî testle ortak MD5 sayısı 0. Sınıf kapsamı jeneratör başına 953–1.000; eksikler §2.3'teki boş gerçek sınıflardan geliyor.

**Temsil gücü.** Mini bölümler ile temiz train popülasyonu (2,47M) arasındaki standardize ortalama farkı, bütün özelliklerde (boyut, en-boy, JPEG kalitesi, örnekleme, gri, bpp) **|SMD| ≤ 0,027**. Literatürde 0,1'in altı ihmal edilebilir sayılır. Mini-fit ile eğitilen S1-c modelleri popülasyonda da aynı AUC'leri verdi (§7). Mini sette verilen kararlar, bu açıdan tam veriye taşınabilir.

### 6.3 v2 (planlanan, tam ölçek)
%80 / %10 / %10 mantığı: train ve val GenImage train'inden, test resmî val'dan. Jeneratör başına kota, mini aşamadaki öğrenme eğrisine göre belirlenecek (aday: 48k + 48k train, 6k + 6k val).

### 6.4 fitdev_v1 (emekli)
Gürültü analizinden önce kurulan 80k'lık bölüm. Hiçbir sonuç ona dayanmadığı için mini_v2 ile değiştirildi. Manifest (`configs/splits/fitdev_v1.csv`) yeniden üretilebilirlik için repoda kalıyor.

---

## 7. Bilinen bias'lar

### 7.1 Dosya düzeyinde ölçüm (S1-c)
Yalnızca dosya bilgisiyle (piksel kullanmadan) gerçek ile sahte ne kadar ayrılabiliyor? mini_v2 fit ile eğitildi, dev ile ölçüldü (`results/s1c_metadata_baseline.csv`):

| Senaryo | Özellikler | Lojistik AUC | GB AUC | Popülasyonda (GB) |
|---|---|---:|---:|---:|
| 1. Ham (hizalamadan önce) | Orijinal format, kalite, bpp, boyut | 1,000 | 1,000 | |
| 2. Ham, format bilgisi olmadan | Orijinal kalite, bpp, boyut | 1,000 | 1,000 | |
| 3. Hizalı | Kalite, örnekleme, gri, bpp, boyut | 0,987 | 1,000 | 1,000 |
| 4. Hizalı + üst veri | 3 + EXIF, ICC | 0,993 | 1,000 | |
| 5. Yalnızca boyut | Genişlik, yükseklik, en-boy | 0,972 | 1,000 | 1,000 |
| 6. Hizalı, boyut hariç | Kalite, örnekleme, gri, bpp | 0,766 | 0,779 | 0,778 |
| 7. Yalnızca JPEG profili | Kalite, örnekleme | 0,656 | 0,672 | 0,670 |

### 7.2 Yorum
1. **Sıkıştırma hizalaması gerekliydi ama tek başına yetmiyor.** Hizalamadan sonra kalan ayırt ediciliğin neredeyse tamamı **en-boy oranından** geliyor:
   - Permütasyon önemi: en-boy 0,323; diğer özellikler ≤ 0,007.
   - Sahtelerin %100'ü kare, gerçeklerin yalnızca %3,2'si kare. Tek başına "kare mi?" özelliği AUC 0,983 veriyor.
   - Gerçeklerin yalnızca %0,025'i bir jeneratörün çıktı boyutuna sahip.
2. **JPEG profili kısayolu tamamen açıklanıyor.** Gerçeklerin %34,5'i Q96 4:4:4 değil. Bu grup kesin "gerçek" olarak ayrılınca teorik AUC = 0,5 + 0,345/2 = 0,672, ölçülen değerle aynı. Risk: piksel modeli "düşük kaliteli JPEG = gerçek" kuralını öğrenirse, internette sıkıştırılmış sahteleri gerçek sanar.
3. **Pürüzsüzlük (bpp) kısmen gerçek bir jeneratör özelliği.** Profili eşleşen gerçeklerle (Q96 4:4:4, RGB) karşılaştırıldığında yalnızca bpp'ye dayanan AUC:
   - Midjourney 0,93, GLIDE 0,89
   - Diğer jeneratörler 0,48–0,63

   Bu, bir veri seti hatasından çok jeneratörlerin üretim karakteri. Kısayol değil, tartışılacak bir özellik olarak ele alınıyor.
4. **EXIF/ICC** piksel modeline ulaşmaz (görüntü çözülünce kaybolur). Yalnızca dosya tabanlı bir sistem için risk. Web demosunda modele yalnızca pikseller verilecek.

### 7.3 Piksel modeli için çıkarımlar (mini aşamada ölçülecek)
- **En-boy oranı:** Ön işlemede "squash" (kırpmadan 224×224'e sıkıştırma) kullanılmayacak; bu, en-boy bilgisini piksellere taşır.
- **Ölçek izi:** Jeneratör başına ölçek faktörü sabit: BigGAN ×1,75 (büyütme), MJ ×0,22. Yeniden boyutlandırma izi G8-1'de ön işleme seçenekleriyle test edilecek.
- **JPEG profili:** Rastgele JPEG kalitesiyle augmentation uygulanacak. Q96 ile Q96 olmayan gerçeklerdeki yanlış alarm oranı ve Q75'e sıkıştırılmış sahtelerin tahmini S1-b ve S2'de ölçülecek.

### 7.4 Train ile resmî test arasındaki gerçek dağılım farkı
GenImage'ın train gerçekleri ImageNet train'inden, test gerçekleri ImageNet val'dan geliyor. İki küme profil olarak farklı:

| Gerçeklerde | Train | Resmî test |
|---|---:|---:|
| JPEG profili Q96 4:4:4 değil | %34,1 | **%18,1** |
| Kısa kenar < 224 | %7,5 | %1,8 |
| EXIF | %7,1 | %4,3 |
| ICC | %28,3 | %33,5 |
| Gri dosya | %1,6 | %1,8 |

Mini-dev ve mini-test, train'den geldiği için train profilini taşır. JPEG profili kısayolunu kullanan bir model mini sette resmî testtekinden farklı sonuç verebilir. Bu fark G1'de mini-test ile resmî test karşılaştırılarak raporlanacak.

### 7.5 Diğer
- **SD1.4 ve SD1.5 test setleri bağımsız değil.** 2.310 ikiz çifti iki testte de var. Jeneratör ortalamasında bu iki sonuç birbirinden bağımsız sayılmamalı.
- **ImageNet sınıf etiketlerindeki hatalar** (val'da ~%6; Northcutt vd., 2021) gerçek/sahte etiketini etkilemez. Yalnızca tabakalamanın kesinliğini biraz azaltır.

---

## 8. Sınırlamalar ve açık işler

- **pHash yakın kopya tespitinin duyarlılığı düşük.** Ramos vd.'nin ImageNet val için CLIP ViT-B/32 ile bildirdiği %1,78'lik yumuşak sızıntı oranına (resmî testin gerçeklerinde ~890 görüntüye karşılık gelir) karşı bizim yöntemimiz 55 gerçek-gerçek çift buldu. Kırpma ve yeniden ölçeklemeyle oluşan kopyalar kaçıyor. CLIP katmanı (K3-v2) özellik çıkarımından sonra eklenecek.
- **Train içi yakın kopyalar** (farklı jeneratörlerin gerçek klasörleri arasında) yalnızca MD5 düzeyinde arandı. pHash araması yalnızca test ↔ train yönünde yapıldı.
- **Fotoğraf olmayan gerçekler** (çizim, ekran görüntüsü, kolaj) henüz taranmadı.
- **Genel etiket hata oranı** henüz tahmin edilmedi (confident learning + 400 görüntülük rastgele elle denetim bekliyor).
- **Elle incelemenin sınırları.** K2 incelemesi yalnızca otomatik eşiğin bulduğu 398 adayla sınırlı; eşiğin kaçırdığı bozuk üretimler bilinmiyor.
- **Ham piksel senaryosu kısmi.** Sahtelerin PNG halleri yalnızca Tiny (7 jeneratör) ve ValPng'de (yalnızca test) var. Ham ↔ hizalı karşılaştırmasının piksel versiyonu 8 jeneratörün hepsiyle yapılamaz.
- **Jeneratörlerin yaşı.** GenImage'ın jeneratörleri 2022–2023 dönemine ait. Güncel modeller kapsanmıyor; bu genelleme G5'te MS COCOAI ile sınanacak (§2.5). G5 seti SD 2.1, SDXL, SD 3, DALL·E 3 ve Midjourney v6 içeriyor; FLUX ve sonrası yine kapsam dışı.

---

## 9. Kullanım

**Uygun kullanımlar:** Akademik araştırma; jeneratörler arası genelleme deneyleri; bias ve kısayol analizi; açıklanabilir tespit yöntemlerinin geliştirilmesi.

**Uygun olmayan kullanımlar:**
- Tek başına adli ya da hukuki karar verme.
- Yüz deepfake'lerinin tespiti (veri seti yüz odaklı değil).
- Gerçek kişiler hakkında yargıya varma.
- Ticari kullanım (lisans izin vermiyor).

**Dikkat:** Bu veriyle eğitilen bir modelin yüksek doğruluğu, kısayol öğrenmiş olmasından kaynaklanabilir. §7'deki bias'lar kontrol edilmeden raporlanan sonuçlar yanıltıcı olabilir.

---

## 10. Dağıtım ve lisans

- **GenImage:** Metadata paketindeki lisans dosyası CC BY-NC-SA 4.0 diyor (Dataverse sayfası CC0 gösteriyor; daha kısıtlayıcı olan esas alındı).
- **Gerçek görüntüler:** ImageNet kullanım koşullarına tabidir. Yalnızca ticari olmayan araştırma için kullanılabilir.
- **MS COCOAI (G5):** Lisans belirtilmemiş; yalnızca değerlendirme için kullanılır, yeniden dağıtılmaz (§2.5).
- **Bu proje** veriyi yeniden dağıtmaz. Repoda yalnızca manifestler, bayraklar, özet tablolar ve kod bulunur; görüntüler bulunmaz.

---

## 11. Bakım ve dosya haritası

| Dosya | İçerik |
|---|---|
| `configs/paths.yaml` | Havuz, mini set ve yardımcı set yolları; jeneratör → klasör ve aile eşlemesi |
| `data/fingerprints_v1/*.csv` | Dosya başına parmak izi (git dışı) |
| `data/noise/flags_v2.parquet` | Dosya başına K1–K6 bayrakları (git dışı) |
| `results/noise/` | Özet tablolar, inceleme kararları, karantina dizini |
| `results/figures/noise/` | Tez görselleri (temas sayfaları) |
| `configs/splits/mini_v2.csv` | Mini set manifesti |
| `configs/splits/fitdev_v1.csv` | Emekli bölüm (kayıt) |
| `results/s1c_metadata_baseline.csv` | Dosya düzeyinde bias ölçümü |
| `src/data/fingerprint.py`, `noise.py`, `splits.py` | Üretim kodu |
| `notebooks/02`–`07` | Denetim, gürültü analizi, bölme ve S1-c notebook'ları |

**Güncelleme planı:** CLIP yakın kopya katmanı, fotoğraf olmayan gerçekler, confident learning, elle denetim, temizleme ablasyonu ve piksel düzeyindeki bias ölçümleri (S1-a, S1-b, S2, G8-1) tamamlandıkça ilgili bölümler güncellenecek ve kart sürümü artırılacak.

---

## Kaynaklar

- Zhu, M. vd. (2023). *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image.* NeurIPS Datasets and Benchmarks.
- Grommelt, P., Weiss, L., Pfreundt, F.-J., Keuper, J. (2024). *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets.* ECCV Workshops. Veri: doi:10.7910/DVN/AKDIHF.
- Li, Z., Yan, J., He, Z., Zeng, K., Jiang, W., Xiong, L., Fu, Z. (2025). *Is Artificial Intelligence Generated Image Detection a Solved Problem?* (AIGIBench). NeurIPS Datasets and Benchmarks. arXiv:2505.12335.
- Ramos, P., Ramos, R., Garcia, N. (2025). *Data Leakage in Visual Datasets.* ICCV Workshops, s. 6368–6378. doi:10.1109/ICCVW69036.2025.00661.
- Roy, R. vd. (2026). *A Comprehensive Dataset for Human vs. AI Generated Image Detection* (MS COCOAI). DeFactify 4.0 Workshop. arXiv:2601.00553.
- Vasudevan, V. vd. (2022). *When does dough become a bagel? Analyzing the remaining mistakes on ImageNet.* NeurIPS.
- Northcutt, C. G., Athalye, A., Mueller, J. (2021). *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks.* NeurIPS Datasets and Benchmarks.
- Gebru, T. vd. (2021). *Datasheets for Datasets.* Communications of the ACM, 64(12).
