# W3-C — İçerik eşleştirme ve nihai veri hazırlığı

Başlangıç: W3-B GitHub `a521d69`. **Durum: eşleştirme araştırması ve üç 36.000 satırlık veri manifesti tamamlandı.** İçerik eşleştirme için M2 ön tercih; dedektör başarısına göre nihai eğitim seçimi W3-F'de yapılacaktır.

> **M3:** Bu belge M0, M1 ve M2'yi anlatır. Sınıf bonuslu dördüncü yöntem (M3) ayrı bir ek deneyde eklendi: [w3c_m3_matching.md](w3c_m3_matching.md). W3-D ve W3-F dört yöntemi birlikte kullanır; eğitim için M2 seçildi ([w3f_results.md](w3f_results.md)).

## Sabit veri bölümü

975 W3-A istem grubunun tamamı tek bölümde tutuldu. 1.000 istem tohum 42 ile sınıf/etiket, içerik skoru, PNG sayısı ve grup boyutu bakımından dengelendi. W3-B gerçek adayları kendi havuzlarında kaldı; validation havuzu model seçimi ve kalibrasyona ayrıca ayrıldı.

| Bölüm | İstem | AI | İstem grubu | Gerçek aday |
|---|---:|---:|---:|---:|
| Train | 600 | 10.800 | 584 | 103.500 |
| Select | 100 | 1.800 | 98 | 17.350 |
| Calibration | 100 | 1.800 | 98 | 17.350 |
| Test | 200 | 3.600 | 195 | 34.301 |

`ai_split.csv`, `prompt_split.csv`, `real_candidate_assignment.csv` ve `split_summary.json` kayıtları dondurulmuştur. Nihai sızıntı incelemesinde doğrulanmış yeni bir istem bağlantısı bulunursa model deneylerinden önce grup bölümü sürümlenerek yeniden ele alınacaktır.

## Yöntem

- M0: bağımsız CLIP ViT-B/32 üzerinden ImageNet top-10 sınıf tahmini, tohumlu sınıf kontrollü, tekrarsız rastgele seçim. Sınıf kapasitesi dolarsa diğer aday sınıflar, son olarak ayrık havuzun boş satırları. Fallback sayısı raporlanır.
- M1: OpenAI CLIP ViT-L/14, L24 CLS, RC224, final post-layernorm, L2 normalizasyon. M2: DINOv3 ViT-L/16, L24 CLS, RC256, final LN, BF16 ve L2 normalizasyon. Her iki yöntem aynı AI görüntüleri ve 172.501 gerçek adaydan kendi ayrık bölümündeki havuzu kullanır.
- Top-100 kosinüs adaylarından kapasite-1 seyrek maksimum ağırlıklı eşleştirme; gerekirse top-200/400/800. Her gerçek bir yöntemde bir kez seçilir. Alternatif yöntemler arası ortak gerçekler doğaldır; farklı veri bölümleri arasında ortak gerçek yoktur.
- Önceki GenImage deneyine dayanarak ortak geliştirme, kalibrasyon ve test gerçeklerinin M2 ile oluşturulması önceden kararlaştırıldı. M0/M1/M2 alternatif eğitim listeleri ve select üzerinde eşleştirme karşılaştırması hazırlanır. Testte yöntem başarısı veya dedektör skoru ile seçim yapılmaz.
- Model seçim kümesinde CLIP B/32 görüntü temsili ortak keşif metriği, WNID sınıf proxy uyumu, istem bazlı bootstrap ve 36 AI örneği sabit tohumlu kör görsel değerlendirme kullanılır. CLIP B/32, CLIP-L14 ile mimari ilişkisi ve M0 tahmincisi olması nedeniyle tarafsız insan etiketi değildir. M1/M2 kendi kosinüs değerleri birbirine doğrudan kıyaslanmaz. G3-W3 için nihai eğitim eşleme yöntemi W3-F dedektör doğrulamasıyla kesinleştirilir.
- Yeni seçilen gerçekler eski kaynak DINO L24 AVG benzerliği ≥0,95, yeni bölümler arası DINO/CLIP ≥0,985 ve kanonik pHash ≤6 gibi aday ölçütleriyle taranır. Bunlar kesin kopya tanısı değil muhafazakâr gerçek aday ön elemesidir. Erişilebilir eski kaynak özellikleri kapsam olarak kaydedilir. Qwen adayları manuel inceleme ve gerekirse yeniden bölümleme için işaretlenir. Nihai gerçekler fiziksel MD5, SHA256 ve piksel özeti ile yeniden doğrulanır.

## Pilot hız ölçümü

RTX 3050 Laptop 4 GB ve 1.024 ortak örnek, 32 batch: DINOv3 46,1 görüntü/s (22,20 s); CLIP 53,5 görüntü/s (19,12 s). İki modelin pilotunda okuma hatası 0. Tam özellik işi 190.501 kaynak görüntünün her birini işler. Özellikler FP16 memmap dosyalarında kaydedilir; tamamlanan satırlar tekrar işlemeden sürdürülür. Kaynak görselleri ve çalışan model değiştirilmez.

## Bilinen sınıflarla ek eşleştirme kontrolü

Mevcut GenImage `clean/dev` verisinin iki omurgadaki dosya sıraları aynı. 1.000 sınıfın her birinden 4 AI (4.000 sorgu), ayrıca 8.000 gerçek aday kullanıldı. Tohum 42. Aynı gerçek en fazla bir kere kullanılabilen top-100 seyrek eşleştirme:

| Ölçüm | CLIP L24 CLS | DINOv3 L24 CLS |
|---|---:|---:|
| İlk 1 aynı sınıf | %44,05 | %53,575 |
| İlk 5 | %64,975 | %71,975 |
| İlk 10 | %73,05 | %78,425 |
| İlk 30 | %81,25 | %86,00 |
| Kapasite-1 atamada aynı sınıf | %45,55 | %54,725 |

Kapasite-1 farkı DINOv3 lehine 9,175 yüzde puanı; 5.000 sınıf bazlı bootstrap, %95 aralık [7,60, 10,775] puan. Önceki geliştirme verisindeki ek kontrol olup Qwen eşleme başarısı veya AI dedektör kazancı değildir.

## W3-B Qwen hash adaylarının tamamlayıcı incelemesi

160/160 pHash adayı yerel kontak sayfalarında incelendi (154 GenImage, 4 Reddit, 1 OpenFake, 1 FODB). 82 Qwen görüntüsünün 62 istemine ait çiftlerin tamamı temas sayfası ölçeğinde farklı görünür içerik gösterdi; doğrulanmış aynı görüntü bulunmadı. Örneğin denizanası, alev ve balonlar karanlık arka plan nedeniyle düşük frekansta çakıştı. Sonuç `hash_candidate_review_decisions.csv` dosyasındadır. Bu inceleme hash eşiklerinin dışında kalan olası yakın kopyaları kapsamaz; ek özellik tabanlı tarama aşağıda açıklanır.

## Tam özellik çıkarımı

| Omurga | Görüntü | Hata | Süre | Hız |
|---|---:|---:|---:|---:|
| DINOv3 L/16 | 190.501 | 0 | 3.951,42 sn | 48,2 görüntü/sn |
| CLIP L/14 | 190.501 | 0 | 3.721,24 sn | 51,2 görüntü/sn |

Toplam 381.002 geçiş, yaklaşık 127 dakika 53 saniye. Her iki modelin satır SHA-256 değeri aynı. DINO CLS/AVG ve CLIP CLS dizilerinin her biri 190.501×1.024 FP16; sonlu olmayan satır yok. Norm aralıkları 0,99975–1,00025. Model revizyonları ve ölçümler `feature_verification.json` dosyasında. Büyük özellik dizileri Git dışında `features/g3w3/w3c` altında saklanır.

## Tam semantik sızıntı taraması ve yeniden eşleştirme

İlk sekiz turda seçilen gerçek adayların eski DINO AVG özellikleri ve yeni bölümler arasındaki yakınlıkları kontrol edildi. Yeni adaylar gelmeye devam ettiğinden kalan 124.914 gerçek aday da tarandı. 18.000 Qwen ve 172.501 gerçek adayın tamamı, 796.790 kayıtlı eski özellik satırına karşı incelendi (eski referanslar birden çok veri görünümünde aynı içeriği içerebilir). S2'nin 118 özel görüntüsü ayrıca yerel olarak çıkarıldı ve 190.501 görüntüyle karşılaştırıldı. S2 eşik adayı 0. Eski DINO AVG eşik 0,95; bölümler arası DINO AVG ve CLIP CLS eşik 0,985. Top-3 yakın referans ve FP32 yeniden skor kullanıldı; eşikler kalibre edilmiş kesin kopya ölçütleri değildir.

| Ölçüm | Sonuç |
|---|---:|
| İlk sekiz tur yeni gerçek rezerv | 5.148 |
| Kalan gerçek havuzunun geniş taramasında ek rezerv | 19.546 |
| Toplam muhafazakâr gerçek rezerv | 24.694 |
| Eşlemeye açık kalan gerçek aday | 147.807 |
| Son tur yeni gerçek rezerv | 0 |
| Üç alternatifin seçtiği benzersiz gerçek dosya | 32.688 |
| Dokuz turda fiziksel yeniden doğrulanan benzersiz gerçek | 47.596 |
| Fiziksel MD5/byte uyuşmazlığı | 0 |
| Nihai alternatiflerin bölümler arası SHA-256/piksel eşleşmesi | 0 |
| Nihai alternatiflerin bölümler arası kanonik pHash adayı | 0 |
| Nihai bölümler arası yüksek semantik aday | 0 |

Qwen-eski kaynak 612 semantik aday satırı, 608 benzersiz görüntü-referans çifti. Yerelde 601 çiftin tümü görsel olarak değerlendirildi; görünüşte farklı sahne/nesne örneği, kompozisyon veya ayrıntı gözlendi. Yedi ham uzak referans erişilebilir değildi: altı Reddit train, bir GPTtrace modern train; ilgili Qwen görüntülerinin tamamı da train bölümünde. Bunlar değerlendirme bölümü sızıntısı oluşturduğu doğrulanmış örnekler değildir, eğitim içi görsel tekrar belirsizliği devam eder. 612 Qwen adayının tamamı sonuç dosyasında tutulur. Tam tarama, farklı dönüşümler için mutlak sızıntısızlık garantisi vermez. Görsel kopya kararı verilmediği halde 24.694 gerçek adayın güvenli tarafta kalmak için rezervde tutulması veri eleme tercihidir. Eski sınavların hiçbir listesi değiştirilmedi.

## Qwen model seçimi bölümünde yöntem karşılaştırması

Her yöntem 1.800 AI sorgusu için biricik gerçek görüntü seçti. M0, M1 ve M2'nin ham kendi-benzerlikleri ortak ölçek olmadığı için birbirine karşı performans ölçütü sayılmaz. CLIP B/32 aynı model değildir ancak M1 ile mimari ailesi ortaktır; ayrı bir keşif ölçütü olarak kullanıldı.

| Yöntem | B/32 ortalama kosinüs | B/32 medyan | B/32 text proxy WNID ilk sınıf uyumu |
|---|---:|---:|---:|
| M0 sınıf kontrollü rastgele | 0,519157 | 0,512396 | %76,00 |
| M1 CLIP-L/14 | 0,622293 | 0,619257 | %10,72 |
| M2 DINOv3-L/16 | 0,570305 | 0,564659 | %14,44 |

M0 sınıf proxy'sinden seçim yaptığından sınıf uyumu kendi yöntemine avantajlıdır; bu değer insan onaylı doğru sınıf oranı değildir. B/32 farkları 100 istem bazlı bootstrap ile M1−M0 +0,10314 [%95 GA 0,09586, 0,11062], M2−M0 +0,05115 [0,04290, 0,05980], M1−M2 +0,05199 [0,04584, 0,05839]. CLIP B/32 ölçütünde M1 öndedir. DINOv3 bilinen ImageNet sınıf kontrolünde üstündür.

36 AI örneği (üretici başına iki, dört keşif içerik etiketinde dokuzar) için 108 alternatif eş, yöntem etiketi gizlenip rastgele A/B/C sıralandı. Bir Codex görsel değerlendirici, aynı ana nesne/sahne 2, kısmi ilişkili tema/öğe 1, anlamlı ilişki yok 0 olarak puanladı. Bu küçük, tek değerlendiricili pilotta:

| Yöntem | 0 | 1 | 2 | Ortalama /2 | Fotoğraf benzeri alt grup /2 |
|---|---:|---:|---:|---:|---:|
| M0 | 9 | 23 | 4 | 0,8611 | 0,8889 |
| M1 | 8 | 21 | 7 | 0,9722 | 0,7778 |
| M2 | 5 | 25 | 6 | 1,0278 | 1,1111 |

31 farklı istem bazlı bootstrap ile M2−M1 farkı +0,1129 [%95 GA −0,1452, 0,4032] ve M2−M0 +0,1774 [−0,0484, 0,4194]. Belirsizlik sıfırı içeriyor. Görsel incelemede poster, tipografi, fantastik sahnelerde uygun gerçek karşılık bulunamayabildiği, fotoğraf benzeri alt grupta DINO'nun daha iyi görünen bazı nesne eşlerini seçtiği görüldü. M2 ön tercihidir ancak kesin bir üstünlük iddiası yoktur; M1'in B/32 üstünlüğü ve M0 kontrolü W3-F dedektör doğrulaması için önemlidir.

## Üç veri manifesti

`dataset_M0.csv`, `dataset_M1.csv` ve `dataset_M2.csv` her biri **36.000** satır, eşit AI/gerçek, 21.600 train, 3.600 select, 3.600 calibration, 7.200 test. Train gerçek eşleri yöntem bazında değişir; select/calibration/test gerçek dosyaları ve tüm AI dosyaları üç yöntemde aynı. Her manifestin kendi içinde benzersiz yolu, SHA-256 ve piksel SHA-256 değeri vardır. Eğitim, kalibrasyon ve test bölümünde yöntem seçimi için dedektör skoru hesaplanmadı. Gerçek kaynaklar `GenImage/...`, AI kaynaklar `Qwen-Image-Bench/...` göreli yollardır. Orijinal dosyalar dönüştürülmedi. Mevcut JPEG kalite/alt örnekleme ve Qwen keşif içerik etiketleri manifestte yer alır. W3-D teknik yanlılık ve format dengeleme deneyleri bu dosyaları temel alacaktır.

W3-F öncesinde `dataset_M2.csv` birinci uygulama adayıdır. M0 ve M1 alternatiflerini aynı koşullarda tutarak yeni dedektörün gerçek doğrulama başarısına göre yöntemi seçmek gerekir. Qwen içindeki tasarım/illüstrasyon stil farkı W3-D/E ve W3-F deneylerinde alt grup olarak izlenmelidir; 36.000 hedefini korumak için semantik uygunluk iddiası abartılmamalıdır.

## Yeniden üretim

```powershell
python experiments/g3w3/split_matching.py --repo . --out results/g3w3/w3c
python experiments/g3w3/class_proxy.py --repo . --cache 'D:/Bitirme Projesi/modeller/hf_hub' --out results/g3w3/w3c
python experiments/g3w3/extract_matching.py --repo . --project 'D:/Bitirme Projesi' --out features/g3w3/w3c --model dinov3_l16 --batch 48
python experiments/g3w3/extract_matching.py --repo . --project 'D:/Bitirme Projesi' --out features/g3w3/w3c --model clip_l14 --batch 48
python experiments/g3w3/expand_semantic_screen.py --repo . --out results/g3w3/w3c --features features/g3w3/w3c
python experiments/g3w3/private_s2_audit.py --repo . --project 'D:/Bitirme Projesi' --out results/g3w3/w3c --features features/g3w3/w3c
python experiments/g3w3/run_matching_pipeline.py --repo . --project 'D:/Bitirme Projesi' --out results/g3w3/w3c --features features/g3w3/w3c --sheets '<local-review-dir>'
python experiments/g3w3/summarize_visual_review.py --out results/g3w3/w3c
python experiments/g3w3/finalize_manifest.py --repo . --out results/g3w3/w3c --preferred M2
```

Neon Medium bağımsız değerlendirmesinde tekil gerçek eş zorunluluğu, seyrek kapasite-1 eşleştirme, ortak doğrulama ölçütünün önemi ve içerik etiketlerinin belirsizliği vurgulandı. İkinci Neon kod incelemesi 120 saniyelik süre sınırında kısmi sonuç verdi; doğru bulunan öneriler uygulandı: global validation alternasyonu ile 17.350/17.350 aday, eksik exclusion dosyasına ve eksik tam eşleştirmeye hata, tablolardaki birleştirme ve hash ayrıklığı kontrolleri, FP32 kosinüs ve bir defa top-800 hesaplayıp gerektiğinde alt kümeleri deneme. Nihai model deneyi görülmeden yapıldı; AI istem atamaları değişmedi. Codex yerel deneyleri ve kaynaklar arası ayrıklığı doğrular. Özel S1/S2 görselleri Neon'a aktarılmadı.
