# G3-W2 model kartı

[Proje](../README.md) · [Deney rehberi](experiments.md) · [Kurulum](setup.md) · [Testler](testing.md)

> Realis 19 Aralık 2026'dan beri [G3-W3](model_card_g3w3.md) kullanıyor. Bu kart önceki modeli anlatır; aşağıdaki kod bağlantıları artık G3-W3'ün değerlerini okur.

**Sürüm** — 11 Aralık 2026'da dondurulan G3-W2, 12–19 Aralık arasında Realis'te kullanıldı. Bu kart 13 Aralık 2026 tarihindeki uygulamayı ve mevcut ölçümleri anlatır.

## Ne yapar?

Model tek bir görüntünün, eğitimdeki gerçek fotoğraflara mı yoksa tamamen yapay zekâ ile üretilen görüntülere mi daha çok benzediğini değerlendirir. İki sınıf öğrenir. Kararsızlık, skorun iki eşik arasında kalmasıyla oluşur. Ayrı bir kararsız sınıfıyla eğitim yapılmaz.

| Soru | Realis'in verebildiği cevap |
|---|---|
| Fotoğrafta üretim izi olabilir mi? | Model skoru, karar ve bilinen hata oranları |
| Dosya bir üretim aracı bildiriyor mu? | Okunabilen kaynak kaydı ve imza durumu |
| Hangi araç üretti? | Desteklenen etiket araç adı içeriyorsa bu bilgi gösterilebilir. Piksel modelinden araç adı çıkarılmaz. |
| Görüntünün hangi kısmı değiştirildi? | Güvenilir bölge tespiti sunulmaz. |
| Bu bir gerçeklik belgesi mi? | Hayır. Kaynak dosya ve bağımsız kanıtlar ayrıca incelenmelidir. |

## Piksellerden skora

1. **Görüntü okunur.** [Fotoğraf okuyucu](../realis/photo.py) biçim ve boyut kontrollerini yapar, EXIF yönünü uygular ve RGB görüntü üretir.
2. **Merkez kare alınır.** `rc256` kısa kenarı 256 piksele getirir, ardından ortadan 256 × 256 piksel keser. Örneğin 1.600 × 900 bir fotoğrafta yatay alanın yaklaşık %44'ü kesimin dışında kalır. Kenardaki ayrıntılar skora hiç girmeyebilir.
3. **Özellikler çıkarılır.** [DINOv3-L/16](../src/features/backbones.py) görüntüyü 16 × 16 piksellik 256 parçaya ayırır. 18, 23 ve 24. katmanlarda görüntü parçalarının vektörleri ayrı ayrı ortalanır. CLS ve register token'ları bu ortalamaya girmez. Üç adet 1.024 boyutlu vektör aynı sırada birleştirilir.
4. **Özellikler standartlaştırılır.** Her özellikten eğitim ortalaması çıkarılır ve kayıtlı standart sapmaya bölünür. Kullanıcının yüklediği görüntülerden yeniden ortalama hesaplanmaz.
5. **Beş ağ skor üretir.** Her ağ 3.072 girdiyi 256 gizli birimden geçirip tek bir ham skor üretir. [Uygulama](../src/app/analyze.py) beş ham skorun aritmetik ortalamasını kullanır. Yüzdeye dönüşüm bu ortalamadan sonra yapılır.

### Bir puan nasıl karara dönüşür?

Ortalama skora `s` diyelim. [Karar kodu](../src/explain/card.py) aşağıdaki sınırları [eşik dosyasından](../results/g3w/zones_g3w2.json) tam hassasiyetle okur. Tablodaki sayılar okunabilirlik için yuvarlanmıştır.

| Ham skor | Model kararı | Örnek |
|---|---|---|
| `s ≤ −1,400746` | Gerçek | Göl kenarı, −8,7262 |
| `−1,400746 < s < 1,001271` | Kararsız | Mercan, 0,1302 |
| `s ≥ 1,001271` | Yapay zekâ | Balon, 18,9262 |

Gösterilen tahmin için `p = 1 / (1 + exp(−(0,52079036 × s − 0,43222040)))` kullanılır. Bu dönüşüme kalibrasyon denir. Ham skor büyüdükçe yüzde de artar.

**Örnek** — Beş ağın skorları −2, −1, 0, 1 ve 2 olsun. Ortalama 0, gösterilen tahmin yaklaşık %39,4 olur. Sıfır iki eşiğin arasında kaldığı için model kararsızdır. Bu örnekte yalnız %50'ye bakarak gerçek kararı vermek uygulamanın kuralıyla uyuşmaz.

Alt eşik, Reddit geliştirme kümesindeki durağan YZ görüntülerinin skorlarının 3. yüzdeliğinden gelir. Üst eşik, gerçek fotoğrafların 97. yüzdeliğidir. Amaç geliştirme örneklerinde her iki uçtaki hataları sınırlamaktır. Yeni bir kaynakta %3 hata garantisi yoktur. [Eşik ve kalibrasyon hesabı](../experiments/g3w/freeze_g3w2.py)

## Model ve dosya kaydı çelişirse

[Kaynak okuyucu](../src/explain/provenance.py) C2PA kayıtlarını ve desteklenen imzasız üretim bilgilerini inceler. [Kart kuralı](../src/explain/card.py) model kararını `model_decision`, son kullanıcıya gösterilen ana kararı `decision` alanında tutar.

| Dosyadaki bilgi | Piksel tahmini | Ana karar |
|---|---|---|
| Etiket bulunmadı | Kararsız | Kararsız |
| Desteklenen YZ üretim etiketi | Gerçek | Yapay zekâ |
| Desteklenen YZ ile düzenleme etiketi | Kararsız | Yapay zekâ, açıklamada düzenleme bilgisi |
| Kamera kaydı | Yapay zekâ | Yapay zekâ |
| Doğrulanamayan kaynak kaydı | Gerçek | Gerçek, kaynak durumu ayrıca gösterilir |

Mevcut sürümde `ai` ve `ai_edited` etiketleri imzasız olsalar da ana kararı değiştirebilir. **İmzasız bilgi sonradan eklenebilir.** İmza kontrolü de kuruluşun güvenilirliğini tek başına kanıtlamaz. Uygulama çevrimdışı çalışır ve sertifika güven listesini denetlemez. Etiket bulunmaması, yeniden kaydetme veya paylaşma sırasında kayıt silinmiş olabileceği için gerçeklik kanıtı sayılmaz.

## Eğitim tarifi

| Bileşen | Kullanılan ayar |
|---|---|
| Omurga | `facebook/dinov3-vitl16-pretrain-lvd1689m`, ağırlıklar sabit |
| Revizyon | `ea8dc2863c51be0a264bab82070e3e8836b02d51` |
| Eğitim kolu | `B2t`, iki görünüm, GenImage ve ek verilerin toplam ağırlık payları %50'şer |
| Girdiler | 256.000 GenImage satırı ve 20.317 ek satır, her biri iki görünümle toplam 552.634 eğitim satırı |
| Ek kaynaklar | OpenFake Core, FODB, GPTtrace üzerinden güncel YZ ve telefon görüntüleri, Reddit |
| Ağ | 3.072 → 256 → 1, GELU, eğitimde %30 dropout |
| Eğitim | 8 tur, 1.024 örneklik gruplar, başlangıç tohumları 0–4 |
| Optimizasyon | AdamW, başlangıç öğrenme oranı 0,001, ağırlık azalması 0,1, kosinüs takvimi |
| Kayıp | Örnek ağırlıklı ikili çapraz entropi, ham skor üzerinden |
| Ağırlık dosyası | `results/g3w/params_g3w2.npz`, Git dışında |
| SHA-256 | `dfea74d173cbe0ffa5c3b9f94d62d697e34af1bb0757ff5147fb53e31631000a` |

İki görünüm aynı kaynağın farklı işlenmiş hâlleridir. 552.634 sayısı bağımsız fotoğraf sayısını göstermez. Eğitimde ilk görünüm JPEG işleminden gelir. İkinci görünümde aynı ölçekte kırpma veya 90 derece döndürme kullanılır. Ek verinin iki sınıfı ağırlık bakımından dengelenir. FODB gerçeklerine bu dengelemeden önce iki kat ağırlık verilir.

[Veri ve ağırlık hesabı](../experiments/g3w/common.py) · [Eğitim kolu](../experiments/g3w/train_mlp_arms.py) · [Son eğitim](../experiments/g3w/train_final_mlp.py) · [Ağ kodu](../src/models/mlp.py)

## Gerçek kullanımdaki hata türleri

WildAIGC dış sınamasında modelin 1.238 görüntüye verdiği kararlar aşağıdadır. Satırlar gerçek sınıfı, sütunlar modelin cevabını gösterir.

| Bilinen sınıf | Gerçek dedi | Kararsız kaldı | YZ dedi | Toplam |
|---|---:|---:|---:|---:|
| Gerçek | 459 | 90 | 89 | 638 |
| Yapay zekâ | 170 | 83 | 347 | 600 |
| **Toplam** | **629** | **173** | **436** | **1.238** |

- **Yanlış alarm** 89 / 638 = %13,95. Gerçek fotoğraflardan kaçına YZ dendiğini gösterir.
- **Yakalama** 347 / 600 = %57,83. Kararsız kalan 83 YZ görüntüsü yakalanmış sayılmaz.
- **Kesin karar oranı** 1.065 / 1.238 = %86,0. Kalan 173 görüntüde model kararsızdır.
- **Kesin kararların doğruluğu** 806 / 1.065 = %75,7. Tüm görüntüler payda alınırsa doğru ve kesin karar oranı %65,1 olur.

[Sınav kodundaki](../experiments/g3w/final_exam.py) **%71,94 dengeli doğruluk**, YZ alarmı verilip verilmediğini ölçer. Yakalama ile yanlış alarm vermeme oranının ortalamasıdır. Gerçek bir fotoğrafta kararsızlık alarm sayılmaz. Dolayısıyla bu değer üç sütunlu tablodaki kesin kararların doğruluğundan farklıdır. [Kaynak satırlar](../results/g3w/exam_results.csv) `S5` bölümündedir.

### Yüzdeye ne kadar güvenebiliriz?

Kalibrasyon hatası (ECE), benzer tahmin yüzdelerine sahip grupların ortalama tahminiyle gözlenen YZ oranı arasındaki farkı özetler. Düşük olması tercih edilir. Ölçümde 15 aralık kullanılmış, iki sınıfa eşit ağırlık verilmiştir.

| Küme | ECE | %95 güven aralığı |
|---|---:|---:|
| GenImage `val_rest` | %0,64 | %0,61–0,67 |
| COCOAI | %4,07 | %3,92–4,21 |
| OpenFake test | %7,52 | %7,00–8,03 |
| Frontier özgün | %12,03 | %10,14–14,39 |
| WildAIGC | %13,68 | %12,13–16,34 |

Bu değerler tek bir fotoğrafın yanılma olasılığı değildir. Örneğin WildAIGC'deki %13,68'i her tahminden çıkarmak yanlış olur. Kullanıcıların yüklediği görüntülerin kaynakları ve sınıf oranları değişebilir. [Kalibrasyon sonuçları](../results/g3w/followup/calibration.csv) · [Puan aralıkları](../results/g3w/followup/reliability.csv)

## Kullanırken akılda tutulacaklar

- Ağır bulanıklık, yeniden boyutlandırma ve gürültü kararı etkiler. Güçlü bulanıklıkta gerçek fotoğrafların yaklaşık dörtte biri yanlış alarm aldı.
- Kısmen düzenlenmiş gerçek bir fotoğraf, tamamen üretilmiş bir görüntüden farklı bir problemdir. Piksel modeli düzenleme yapılan alanı bulmaz.
- Bir üretim aracı adının dosyada geçmesiyle o aracı piksel izlerinden tanımak ayrı görevlerdir. G4-W ailesi sınıflandırıcısı Realis kararına katılmaz.
- G3-W2, siteye geçişten sonra 40 gerçek fotoğraf ve 78 Seedream görüntüsünde sınandı. Ana piksel koşulunda 49/78 üretimi yakaladı (G3 27/78) ve 2/40 yanlış alarm verdi. S1 ve S2 gerçeklerinde kararsızlık 23/100’den 2/100’e indi. İki açık kabul koşulu sağlandı, ek %70 yakalama hedefine ulaşılamadı. Özgün dosyalarda piksel ile 50/78, dosya kaydı desteğiyle 78/78 üretim yakalandı. Örneklem tek telefon ve tek üretici ailesini kapsar. [S2 sınav betiği](../experiments/g3w/s2_exam.py)

[Deneylerin gerekçeleri ve açık sorular](experiments.md) · [Denetimleri çalıştırma](testing.md)
