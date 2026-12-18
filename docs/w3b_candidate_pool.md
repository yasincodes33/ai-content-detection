# W3-B — GenImage gerçek aday havuzu ve veri sızıntısı ön elemesi

W3-A GitHub referansı `2aa6e4f`. Amaç Qwen-Image-Bench için kullanılmamış gerçek GenImage adaylarını belirlemek, mevcut veri bölümlerini korumak ve içerik eşleme öncesinde ayrık aday havuzları oluşturmaktır. Görseller dönüştürülmedi. Bu aşamada gerçek-Qwen eşleri ve kilitli nihai test henüz seçilmedi.

## Yeniden üretim

Depo kökünden araştırma ortamında `requirements/w3b.txt` bağımlılıklarıyla çalıştırılır. Özel S1/S2 ve yerel ham kaynak parmak izleri `features/g3w3/w3b` altında Git dışında tutulur. Kaynak dosya adları veya özel görüntü kimlikleri kamu çıktısına yazılmaz.

```powershell
python experiments/g3w3/candidate_pool.py --repo . --root 'D:/Bitirme Projesi/GenImage' --out results/g3w3/w3b
python experiments/g3w3/verify_candidate_sample.py --repo . --root 'D:/Bitirme Projesi/GenImage' --out results/g3w3/w3b
python experiments/g3w3/reference_hashes.py --repo . --project 'D:/Bitirme Projesi' --out results/g3w3/w3b
python experiments/g3w3/leakage_screen.py --out results/g3w3/w3b --reference-dir features/g3w3/w3b
python experiments/g3w3/audit_openfake_overlap.py --repo . --out results/g3w3/w3b --reference-dir features/g3w3/w3b
python experiments/g3w3/pool_statistics.py --out results/g3w3/w3b
python experiments/g3w3/review_qwen_legacy.py --project 'D:/Bitirme Projesi' --out results/g3w3/w3b --sheets '<local-review-dir>'
python -m pytest tests/test_w3b_pool.py -q
```

## 1. Aday oluşturma

GenImage `flags_v2.parquet`, eski `fingerprints_v1` ve bütün mevcut `configs/splits/*.csv` manifestleri kullanıldı. Kaynak **train/nature**. K1, K2, K3 ve K5 bayraklarından en az birini taşıyan satırlar dışlandı. K4 SD üretim ikizlerine ilişkindir. Eski manifestler üzerinden MD5, gerçek ImageNet dosya kimliği (stem) ve göreli yol kesişimleri ayrıca çıkarıldı. Fiziksel mevcudiyet sekiz üretici klasöründe tekrar kontrol edildi.

| Aşama | Görüntü |
|---|---:|
| GenImage gerçek eğitim satırları | 1.281.167 |
| K bayrakları sonrası | 1.274.374 |
| Eski manifest kimlikleri çıktıktan sonra | 837.632 |
| Fiziksel olarak bulunan / parmak iziyle eşleşen | 837.632 / 837.632 |
| Kısa kenar ≥384, JPEG, geçerli WNID ve pHash | 174.591 |
| Bu havuzda sınıf | 1.000 |

895 K3 ve 5.935 K5 bayrağı vardı; kesişimleri nedeniyle toplam eleme 6.793. Eski manifest kimlikleri birleşiminden 436.742 satır çıkarıldı. İlk havuzda yinelenen gerçek stem veya MD5 yok. Boyut seçenekleri `size_thresholds.csv` dosyasında. 512 piksele çıkmak adayları 44.667'ye, 768 piksele çıkmak 16.012'ye düşürüyor. 384 piksel sınırı 18.000 hedef eşleştirme için makul aday çeşitliliğini koruyor. Adayların medyan kısa kenarı 464 piksel. Başlangıç kalite dağılımı 68.694 Q96, 17.408 Q75; alt örnekleme 99.008 4:4:4, 63.495 4:2:0, 8.756 4:2:2, 3.332 belirsiz. Bu dağılım Qwen'in tek Q95/4:2:0 JPEG profiliyle farklıdır.

Her üreticiden 48 olmak üzere sabit tohumlu 384 fiziksel dosya yeniden okundu. MD5, tarihsel pHash ve byte boyutu uyuşmazlıklarının her biri 0. Bu örneklem güven sağlar ancak 174.591 dosyanın güncel içeriğinin tamamı yeniden hash'lenmiş değildir. W3-C nihai seçilen 18.000 gerçek eş ve yeni yedekler fiziksel dosyadan tekrar doğrulanacaktır.

## 2. Kaynaklar arası parmak izi

W3-A pHash ile GenImage tarihsel pHash yeniden boyutlandırma/grileştirme ve bit sıralama açısından farklıdır. Hamming uzaklığında bu iki uzay karşılaştırılmadı. W3-B'de Qwen ve erişilebilir dış kaynak ham görüntüleri GenImage'ın eski `src/data/fingerprint.py` reçetesi ile yeniden hash'lendi. `reference_hashes.py` bu eski DCT hash fonksiyonunu kullanır. Gerçek yerel S1'de JPEG uzantılı iki HEIC dosyası uygun Pillow HEIF okuyucusu ile yeniden doğrulandı.

| Referans | Başarılı yerel hashleme |
|---|---:|
| Qwen | 18.000 / 18.000 |
| S1 | 60 / 60 |
| S2 | 118 / 118 |
| FODB mevcut train/dev/test satırları | 1.884 / 1.884 |
| OpenFake yerel parquet satırları | 15.007 / 15.007 |
| Reddit yerel parquet satırları | 7.209 / 7.209 |

973.648 benzersiz tarihsel GenImage korunan referans MD5 değeri ve dış kaynaklar birlikte, kaynak içinde MD5 tekilleştirmesiyle 1.015.860 referans oluşturdu. OpenFake ve Reddit yerel ham havuzları kullanıldığından bazı eski deneyde seçilmemiş satırlar da güvenlik amacıyla tarandı. Uzak ek Reddit / GPTtrace / Frontier satırlarının tamamının ham pikselleri yerelde yoktur. COCOAI/WildAIGC için mevcut manifest MD5'leri birinci aşamaya dahildir; bunların tamamına ortak ham pHash taraması henüz yapılmadı. Özellik tabanlı ve seçilmiş gerçek dosyaların yeniden hash kontrolü W3-C'de bu açıkları azaltacaktır. Bu kapsam tam anlamsal sızıntısızlık iddiası değildir.

## 3. Exact MD5: kritik OpenFake testi çakışması

174.591 gerçek aday içinde **398 birebir MD5 çakışması** bulundu. `openfake_exact_overlap.csv` dosyasındaki her örnek daha önce dondurulmuş `openfake_test.csv` listesine dosya/row_index ile geri bağlandı. 398/398'i OpenFake testinin gerçek ImageNet alt grubuna ait. Hiçbiri yeni eğitim/aday havuzunda tutulmadı. Mevcut OpenFake testi değişmedi.

Bu bulgu, GenImage'ın kendi testinden sızıntı kontrolünü geçmenin diğer ImageNet kökenli dış sınavlardan ayrıklığı garanti etmediğini doğrudan gösterir. Qwen AI ile erişilebilir eski referansların tam MD5 kesişimi sıfır.

## 4. Algısal adaylar

Tarihsel 64 bit pHash üzerinde Hamming ≤6 kullanıldı. Dört 16 bit dilim ve her birinde 0/1 bit komşu araması, toplam uzaklık ≤7 olan her çifti kapsar (güvercin yuvası ilkesi); eşik ≤6 olan sonuçlar tekrar üretilebilir. Eşleşmeler XOR tam uzaklığıyla doğrulanır. Küçük rastgele ve dönüştürülmüş hash örneklerinde indeks sonucu brute force ile test edildi.

| Kaynak | Çift | Benzersiz yeni gerçek aday |
|---|---:|---:|
| Eski GenImage | 2.844 | 1.497 |
| OpenFake yerel | 424 | 424 |
| Reddit yerel | 28 | 21 |
| Qwen | 19 | 19 |
| FODB yerel | 2 | 2 |
| S1/S2 yerel | 0 | 0 |

Toplam 3.317 pHash çifti ve 1.921 benzersiz yeni aday güvenli havuzun dışında tutuldu; 398'i doğrulanmış birebir MD5, kalan 1.523 adayın birebir olmadığı halde en az bir algısal yakınlık bayrağı vardır. Aday başına birden fazla kaynak bulunabileceği için kaynak sütunları toplanamaz. 3.317 çiftin tamamı görsel olarak doğrulanmış kopya değildir. Bunlar yedek/inceleme listesinde saklanır. Kaynakları değiştirmez ve dosya silmez. Kalan 172.670 adayın kendi arasında 169 pHash çifti bulundu. Bağlı bileşende en büyük çözünürlüklü tek aday tutularak 169 aday daha yedeğe alındı. 172.501 aday kaldı.

Qwen ile eski referanslar arasında 160 pHash adayı, 82 Qwen görüntüsü ve 62 istem bulundu. Eski GenImage `val` bölümüne 14 çift ilişkilendi. Bu 14 çift ve GenImage Hamming ≤2 olan diğer çiftler, toplam 21, görüntü üzerinden tek tek incelendi; hepsi görünüşte farklı içeriklerdi. Siyah zeminde denizanası ile alev gibi Hamming 0 yanlış adayları bile oldu. `qwen_legacy_visual_review_sample.csv` ve `qwen_legacy_visual_review_notes.csv` gözlemleri saklar. Kalan adaylar otomatik gerçek kopya sayılmadı; W3-C semantik ve görsel kontrolüne işaretli tutuldu. Eşik hassasiyeti ve ağır kırpılmış kopya duyarlılığı mutlak güvence değildir.

## 5. Ayrık gerçek aday havuzları

Seçilmiş 18.000 nihai eş yerine daha geniş aday havuzları ayrıldı. WNID sınıfı, kısa kenar aralığı ve sabit SHA-256 sırası (tohum 42) ile yaklaşık 60/20/20 döngüsü kullanıldı. Yakın pHash bileşeninde tek temsilci tutulduktan sonra bölüm atanır. Üç havuzun yol, MD5, stem ve bileşen kimlikleri ayrık, her biri 1.000 ImageNet sınıfını içerir.

| Bölüm | Aday | Sınıf | Sınıf başına en az | Medyan kısa kenar | Hedef eş |
|---|---:|---:|---:|---:|---:|
| Eğitim | 103.500 | 1.000 | 11 | 464 | 10.800 |
| Doğrulama | 34.700 | 1.000 | 4 | 465 | 3.600 |
| Test | 34.301 | 1.000 | 4 | 464 | 3.600 |
| Toplam | 172.501 | 1.000 | | | 18.000 |

Doğrulama adayları W3-C'de ayrı model seçimi ve kalibrasyon havuzlarına bölünecek. Her görüntü yalnızca kendi bölümünde eşleştirmeye adaydır. Qwen W3-A istem grupları W3-C'de bölünecek; gerçek aday atamasıyla birlikte nihaileştirilecek. Bölümden bölüm değiştiren eş seçimi yapılmayacak. Boyut ve JPEG dağılımları `pool_technical_profiles.csv` ile korunur, teknik eşleme W3-D'de değerlendirilir.

## 6. Neon ve karar

Gemini 4 Neon Medium bağımsız incelemesi tarihsel ve yeni pHash uzaylarının karıştırılmamasını, indeksli kesin Hamming aramasını, aday bileşenlerinin ayrılmasını, ham verisi bulunmayan kaynakların kapsam sınırının açıkça bildirilmesini ve son seçilen eşlerde ek semantik/kanonik doğrulamayı önerdi. Codex sonuçları yerel kod ve verilerle hesapladı. Neon'a S1/S2 görüntüsü veya özel kimlik gönderilmedi.

W3-B aday havuzu ve hash temelli ön sızıntı taraması tamamlandı. W3-C henüz yapılmadı: DINOv3/CLIP içerik eşleme, nihai fiziksel MD5/SHA-256 ve kanonik pHash kontrolü, hazırlanmış kaynaklar arasında ek semantik yakınlık taraması, şüpheli Qwen çiftlerinin tamamlayıcı incelemesi, kesin ayrık W3 manifestleri. G3-W2, resmî test ve Realis korunmuştur.
