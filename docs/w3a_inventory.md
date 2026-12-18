# W3-A — Veri envanteri ve gürültü analizi

G3-W3 veri hazırlığının ilk aşaması, G3-W2 Git referansı `bf3345a`. Qwen-Image-Bench sabit sürümü `d2493deb153b020cf169c7e3f57d15e4dd697038`. Kaynak veri kartı Apache-2.0 olarak beyan edilmiştir. Kaynak görselleri yerel tutulur. Orijinal dosyalar değiştirilmedi, silinmedi, dönüştürülmedi ve henüz eğitim/test bölmesi atanmadı.

## 1. Yeniden üretim

Depo kökünden, mevcut yerel araştırma Python ortamında (Pillow, NumPy, pandas, SciPy, scikit-learn, PyTorch ve Transformers):

```powershell
python experiments/g3w3/inventory.py --root 'D:/Bitirme Projesi/Qwen-Image-Bench' --out results/g3w3/w3a --workers 6
python experiments/g3w3/semantic_audit.py --root 'D:/Bitirme Projesi/Qwen-Image-Bench' --out results/g3w3/w3a --cache 'D:/Bitirme Projesi/modeller/hf_hub' --batch 48
python experiments/g3w3/legacy_audit.py --repo . --out results/g3w3/w3a
python experiments/g3w3/summarize_audit.py --root 'D:/Bitirme Projesi/Qwen-Image-Bench' --repo . --out results/g3w3/w3a
python experiments/g3w3/review_sheets.py --root 'D:/Bitirme Projesi/Qwen-Image-Bench' --out results/g3w3/w3a --sheets '<local-review-dir>'
python -m pytest tests/test_w3a_inventory.py -q
```

Her görüntü için `inventory.csv` ham ölçümleri, `model_stats.csv` üretici özetlerini, `jpeg_profiles.csv` JPEG tablolarını içerir. `prompts.csv` ve `taxonomy.csv` kaynak taksonomisi, iki dilli istemler ve etiketleri saklar. `clip_b32_features.npy` yerel özellik önbelleği olup Git dışında kalır; yeniden oluşturulabilir. CSV skorlar ve komşular repodadır. Görsel inceleme sayfaları kodla tekrar üretilebilir; `visual_sample.csv`, `visual_review_notes.csv`, `low_information_review.csv`, `phash_review.csv`, `prompt_group_review.csv` gözlem ve karar kayıtlarıdır. İnceleme tek değerlendiriciyle, küçük görüntüler üzerinden yapılmıştır.

## 2. Envanter ve bütünlük

| Ölçüm | Sonuç |
|---|---:|
| Manifest görüntüleri / fiziksel görüntüler | 18.000 / 18.000 |
| Üretici / istem / üretici başına örnek | 18 / 1.000 / 1.000 |
| Tam piksel çözümü başarılı | 18.000 |
| Boyut veya SHA-256 uyuşmazlığı | 0 |
| Eksik / beklenmeyen dosya | 0 / 0 |
| Uzantı ve gerçek biçim uyuşmazlığı | 0 |
| RGB 1024×1024 | 18.000 |
| Destek dosyası özeti doğrulanmış | 3/3 |

JSONL istem/model yollarının tamamı manifest ile birebir doğrulandı. README ve metadata Git blob SHA-1, büyük LFS dosyaları SHA-256 yöntemiyle doğrulandı. Kaynak etiketlerin doğruluğu tüm görüntülerde bağımsız insan etiketlemesiyle doğrulanmış değildir; üretici kaynağı için veri kartı ve manifest kullanılır.

## 3. Gürültü ve kopya adayları

Dosyanın SHA-256 özeti ve boyut içeren çözülmüş RGB piksel SHA-256 özeti ayrı hesaplandı. Her ikisinde de tekrarlı satır sayısı sıfır. Gri ton histogramı için standart sapma <5, baskın gri ton oranı ≥0,90 veya aralık ≤20 eşiği aday üretmek için kullanıldı. Altı adayın tümü manuel incelemede anlamlı tipografi veya şema çıktı; içeriksiz olarak dışlanan örnek yok. Bu inceleme diğer görsel kalite kusurlarını bütün veri üzerinde ölçmez.

64 bit pHash (32×32 DCT, 8×8 düşük frekans, DC dışı medyan) ile Hamming ≤6, yedi ayrık bit dilimiyle eksiksiz aday taraması yapıldı. Altı çiftin tamamı aynı istemde; dHash uzaklıkları 8–25. Altı çiftin görsel incelemesi farklı üretim ayrıntıları gösterdi. Başka istemler arasında bu eşikte algısal kopya adayı yok. Kırpma, renk değişimi ve daha uzak dönüşümlerde bu yöntem kaçırabilir.

İki dilin Unicode-normalize edilmiş karakter 2–4 gram TF-IDF kosinüsü ≥0,70 ile 59/250 tek sözcüksel adaydır (Çince 0,788885, İngilizce 0,536172). Her iki dilde tam olarak normalize edilmiş eş istem bulunmadı. Bu yöntem anlamsal benzerlikleri kaçırabilir.

## 4. Anlamsal benzerlik ve grup önerisi

CLIP ViT-B/32 sabit önbellek revizyonu `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, 18.000 görüntünün L2 normalize edilmiş görüntü projection vektörleri ve kosinüs ≥0,95 ile 6.124 çift bulundu. 5.742 çift aynı istemde, 382 çift farklı istemlerde. Farklı istem çiftlerinin sayısı 29. En büyük gruplar 457/645 (142 kutup ayısı çifti), 453/656 (88 balina çifti), 137/444 (37 arı çifti) ve 59/250 (23 parfüm ilanı çifti). Her 29 istem çifti için en yüksek benzerlikli temsilci görüntüler ve istem açıklamaları incelendi: aynı konu/kompozisyon, farklı görüntü ayrıntıları. Bunları doğrulanmış kopya olarak raporlamıyoruz. 382 çiftin her birinin ayrıca manuel doğrulanmış olduğu iddia edilmiyor.

Sızıntı riskini azaltmak için bu 29 aday kenarın birleştirme grafı `prompt_group_proposal.csv` olarak saklandı. 953 tekli, 20 çiftli, bir üçlü, bir dörtlü olmak üzere 975 geçici grup; 47 istem çoklu gruplarda. W3-B'de başka sızıntı bağlantıları varsa gruplar birleştirilebilir. 60/20/20 dağılımı gruplar korunarak optimize edilecek. Bilinen üreticilerde yeni istem başarısı ile görülmemiş üretici genellemesi ayrı değerlendirmelerdir.

## 5. Teknik yanlılık

- 10.005 PNG (%55,58), 7.995 JPEG (%44,42). Beş üretici tamamen PNG, Qwen-Image-2512 tamamen JPEG. Diğer üreticiler karışık biçime sahip. İstem başına PNG sayısı: 705 istemde 9, 59 istemde 10, 234 istemde 13, 2 istemde 14. Format hem üretici hem istemle ilişkilidir.
- 7.995 JPEG'in tamamı aynı iki kuantizasyon tablosu ve 4:2:0 alt örneklemeye sahip. Depodaki IJG parlaklık tablo eşlemesiyle kalite 95. Bu, dosyaların son JPEG profiline ilişkin güçlü kanıttır; önceki sıkıştırma geçmişini kanıtlamaz.
- EXIF, XMP, alfa: 0; ICC: 2. İlk MiB içinde tesadüfi `c2pa` bayt dizisi bulunan 22 dosya ayrı bir yapısal taramayla kontrol edildi. 18.000 dosyada PNG `caBX`, JPEG APP11/JUMBF veya PNG metin parçası bulunmadı. Bayt dizisi geçerli kaynak manifesti kanıtı değildir. Görünmez piksel filigranı ölçülmedi.
- 108 görüntülük görsel örnekte (tohum 42, altı istem, 18 üretici) net tekrarlanan üretici logosu bulunmadı. İstem 711'de Qwen-Image bir arayüz benzeri ek yazı, nano-banana-pro siyah çerçeve üretti. Bunlar doğrulanmış filigran değildir. OCR/filigran dedektörü ve bütün veri setinde görünür filigran sayımı yapılmadı; W3-D'de gerçek adaylarla ortak değerlendirme ve gerekirse ölçekli inceleme yapılacaktır.

W3-D'de gerçek adayların kalite/sıkıştırma dağılımı çıkarılacak. Sabit Q95'e bütün görselleri dönüştürmek tek başına yeterli sayılmayacak. JPEG/PNG, sıkıştırma, çözünürlük, en-boy oranı ve içerik özellikleriyle gerçek/AI sınıfı tahmin eden kontrol modeli ancak iki sınıflı eşleme verisi hazır olduğunda anlamlı biçimde kurulabilir.

## 6. İçerik dağılımı

Taksonomi bir istemi değerlendirme boyutudur, görüntü düzeyinde fotoğraf gerçekçiliği etiketi değildir. 1.000 istemde gerçek dünya sahnesi 198, sanal sahne 64, yaratıcı üretim 630, gerçek dünya sadakati 475, yazı oluşturma 198. Yaratıcı üretim ve gerçek dünya sadakati birlikte 251 istemde görülür. Bunlar çoklu etiketlerdir.

CLIP B/32 ile her kategori için iki açıklama kullanılarak normalize ortalama metin temsillerine en yüksek kosinüs sınıfı hesaplandı:

| Aday içerik | Görsel | Pay |
|---|---:|---:|
| Fotoğraf | 10.380 | %57,67 |
| Dijital render | 3.302 | %18,34 |
| İllüstrasyon | 2.174 | %12,08 |
| Grafik tasarım | 2.144 | %11,91 |

Bu skorlar kesin içerik/etiket doğruluğu değildir. Fotoğraf skorunun diğer en iyi skora göre medyan marjı yalnız 0,0072595. İnsan onaylı rastgele örneklem ve sınıflandırıcı doğruluk kalibrasyonu yok. Bu yüzden skorla otomatik veri silinmedi. Örnek incelemede gerçek dünya sahnesi 80 çoğunlukla çizim, yaratıcı 514 galeri fotoğrafı benzeri görüntüler üretti. 711 tamamen tipografi ağırlıklı, 532 ve 461 daha çok fotoğraf benzeri çıktı verdi. Gerçek eşlemede fotoğraf benzerliği, konu, yakınlık ve uygun gerçek karşılık bulunamaması ayrı ele alınacak. G3-W3'ün asıl eğitim listesi uygunluk ve W3-B/C sonucunda kesinleşecek.

## 7. Eski kaynaklar ve sızıntı

Mevcut OpenFake Core (6.470/1.145/7.006), Reddit (4.873/2.497), FODB (480/540/864), GPTtrace (6.282+2.250), Frontier (2.976 test) manifestleri yeniden sayıldı. OpenFake/Reddit'in karşılaştırılabilir 21.991 SHA-256 kimliği arasında bölümler arası kesişim sıfır ve Qwen SHA-256 kesişimi sıfır. FODB sahne ayrımı ve üç test telefonunun train/dev ile ayrıklığı doğrulandı. W2'nin önceden dışladığı 11 anahtar (7 Reddit, 2 modern AI, 2 telefon) korunuyor. GPTtrace/FODB/Frontier ve GenImage'da aynı tür SHA-256 bulunmadığı için bu kontrol tüm kaynakları kapsamaz. Eski ve yeni ham verilerin dönüştürülmüş kopyaları ve GenImage aday havuzu W3-B'de karşılaştırılacaktır.

## 8. Bağımsız değerlendirme ve karar

Antigravity Gemini 4 Neon Medium iki başarılı metin değerlendirmesinde taksonominin fotoğraf etiketi olmadığını, teknik profillerin sınıf ipucu oluşturabileceğini, bilinmeyen üreticilerde genellemenin istem bazlı sınavdan farklı olduğunu ve CLIP/pHash/TF-IDF eşiklerinin kalibre edilmediğini belirtti. İlk dosyalı görev headless izin nedeniyle komut çalıştıramadı. İkinci ve üçüncü çağrılarda yalnız açık veri kaynağının toplu değerleri paylaşıldı. Neon'un hesaplanmamış önerileri ölçüm sonucu sayılmadı. Codex tüm sayıları yerel dosyalarda hesapladı ve temsilcileri inceleyerek grup önerisini doğruladı. Neon'un CLIP≥0,95 birleşim yaklaşımı kopya silmek için değil, aday istemleri aynı bölüme atama önerisi olarak kabul edildi.

**W3-A kararı:** 18.000 dosya bütünlük ve temel kalite envanterinden geçti, altı düşük bilgi adayı ve altı pHash çifti elemeye yol açmadı. W3-B/C'ye 975 aday istem grubuyla geçilebilir. Nihai bölme ve uygun gerçek eşler henüz belirlenmedi. Filigran ve içerik ölçümlerinin sınırlılıkları, eşik duyarlılığı ve kaynaklar arası anlamsal sızıntı sonraki aşamalarda ele alınacaktır. G3-W2 model ağırlıkları ve Realis bu araştırmadan etkilenmez.

Kaynak: [Qwen-Image-Bench sabit arşivi](https://huggingface.co/datasets/Qwen/Qwen-Image-Bench/tree/d2493deb153b020cf169c7e3f57d15e4dd697038), [kaynak veri kartı](https://huggingface.co/datasets/Qwen/Qwen-Image-Bench).
