# Deney rehberi

[Proje](../README.md) · [Model kartı](model_card_g3w3.md) · [Yeniden üretim](reproduction.md)

Bu rehberde **G** araştırma deneyini, **S** son karşılaştırmanın bir değerlendirme grubunu, **T** ise jüri sorularından doğan kontrollü deneyleri gösterir. Örneğin G6, bozulmalara dayanıklılık araştırmasıdır. S8, aynı sorunun üç modelle tekrar ölçülen bölümüdür. İlk notebook'lardaki S1 ve S2 kısaltmaları farklı alt deneylerde de kullanıldığı için sonuç okurken dosya adını kontrol edin.

## 1. Önce veriyi anlayalım

Bir dedektör eğitimdeki yapay zekâ görüntülerinin çoğunu PNG, gerçekleri JPEG olarak görürse dosya biçimini kullanmayı öğrenebilir. Yeni bir kaynaktan JPEG biçiminde yapay zekâ görüntüleri geldiğinde bu ipucu kaybolur. Projede bu tür kısayolları araştırmak için biçim, çözünürlük, sıkıştırma ve kaynak ayrı ayrı incelendi.

[GenImage veri kartı](data_card.md) ilk havuz ve küçük ölçekli deneyleri anlatır. Aşağıdaki tablo sonraki model seçiminde ve değerlendirmede kullanılan ayrımları gösterir.

| Kaynak | Eğitim ve geliştirmedeki rolü | Sonuçları yorumlarken |
|---|---|---|
| GenImage | Sekiz üretken modelden 256.000 eğitim satırı. Ayar seçimi için 64.000 ayrı satır | 99.989 satırlık resmî test, eğitimde görülen araçları da içerir. |
| OpenFake Core | Eğitim ve geliştirme için ayrı içerik anahtarları | S3'te DOCCI, ImageNet, durağan YZ ve video kareleri ayrı gruplardır. |
| OpenFake Reddit | Eğitim ve geliştirme görüntüleri farklıdır. Geliştirme skorları eşik ve yüzde ayarında kullanılır. | Aynı geliştirme sonuçları bağımsız son sınav gibi sunulmamalıdır. |
| FODB | Telefon fotoğraflarıyla yanlış alarmı azaltma | S4'te üç ayrı telefon ve ayrılmış sahneler kullanılır. Bir sahnenin altı sürümü bağımsız çekim sayılmaz. |
| GPTtrace | Güncel üretim örnekleri ve telefon görüntüleri | Seçilen satırlar ve dışlanan yakın kopyalar listelenmiştir. |
| COCOAI | G5'te veri kaynağı ve üretim aracı değişimini inceleme | S7'de beş üretken model aynı gerçek görüntü grubuyla karşılaştırılır. |
| WildAIGC | İnternetten alınan içerikle dış değerlendirme | Önceki sonuçlar geliştirme yönünü etkiledi. Tamamen yeni bir kör sınav gibi yorumlanmamalıdır. |
| Frontier | Yeni araçlar ve paylaşım işlemleri | S9'da özgün dosyalar ile paylaşılmış kopyalar ayrı raporlanır. |
| Qwen-Image-Bench | G3-W3 ile eklendi. 1.000 istem; 600 eğitim, 100 seçim, 100 kalibrasyon, 200 kilitli sınav | Sınav istemleri yenidir, ama 18 üretken model eğitimdekilerle aynıdır. |

**Bölmeler nasıl kontrol edildi?** Yerel GenImage listelerinde eğitim, seçim ve resmî test arasında ortak MD5 değeri bulunmadı. Resmî testin kendi içinde 29 gerçek fotoğraf çifti aynı içeriğe sahip. 99.989 satır için 99.960 farklı MD5 var. Karşılaştırma kuralını korumak için bu satırlar silinmedi. Aynı içeriğin yeniden sıkıştırılmış kopyaları farklı dosya özeti verebilir. Bu nedenle ek eğitim verisinde [yakın kopya eşleşmeleri](../results/g3w/near_duplicates_g3w2.csv) de incelendi ve [11 eğitim anahtarı](../results/g3w/excluded_keys_g3w2.json) dışlandı. [Otomatik ayrım testleri](../tests/test_g3w_splits.py)

## 2. Araştırma sorularının kısa cevapları

| Soru | Nasıl sınandı? | Ne öğrendik? |
|---|---|---|
| Tek bir aracın izleri diğerlerine taşınır mı? | G1'de SD 1.4 ile eğitim, diğer yedi araçta sınama | Ortalama ayırım yüksek olsa da eşik başarısı araca göre değişiyor. |
| Eğitimde çeşitlilik faydalı mı? | G2'de sıradaki hedef araç dışarıda bırakıldı. G3'te sekizi de eğitime girdi. | G2'nin yedi hedefteki ortalaması G1'den yüksek. G3 ayrıca hedefi görmenin etkisini içeriyor. |
| Hangi araç üretti? | G4, G4-W ve G4-W2 ile aile tanıma | Farklı kaynağa geçince güvenilir aile tayini sağlanamadı. |
| Dosya işlemleri sonucu etkiliyor mu? | G6'da aynı görüntüler farklı bozulmalarla sınandı. | Ağır bulanıklık yanlış alarmı, bazı gürültü koşulları kaçırmayı artırıyor. |
| Yüzdeler güvenilir mi? | G7, G3-W2 ve G3-W3 kalibrasyon incelemesi | Kalibrasyon hatası dış kaynaklarda artıyor. |
| Hangi tasarım seçimleri önemli? | G8'de omurga, katman, ön işleme ve artırma seçenekleri karşılaştırıldı. | Uygulama için DINOv3, üç katmandan alınan vektörlerin birleştirilmesi ve `rc256` yolu benimsendi. |

### G1, G2 ve G3'ü doğru karşılaştırma

[Karşılaştırma tablosunda](../results/g2_g3/g2_g3_table.csv) `testset=tum`, `threshold=kalibre` ve `row=ort7 (SD1.4 hariç)` satırlarını seçin. Bu seçim, G1'in eğitim kaynağını ortalamadan çıkarır.

| Model | Hedef üretken model eğitimde mi? | Ortalama AUC | Dengeli doğruluk |
|---|---|---:|---:|
| G1 | Hayır, yalnız SD 1.4 ile eğitim | %98,21 | %93,48 |
| G2 | Hayır, her turda bir hedef dışarıda | %99,27 | %95,48 |
| G3 | Evet, sekiz kaynak birlikte | %99,91 | %96,81 |

G2'nin G1'e göre dengeli doğruluk farkı yaklaşık **2,00 yüzde puanı**. Bu, söz konusu yedi hedefte ölçülen ortalama farktır. Her üretken araçta aynı yönde değişim beklenemez. [Araç bazında farklar](../results/g2_g3/g2_g3_diffs.csv) ve [uygulanan protokol](../notebooks/22_g2_g3.ipynb) ayrıntıyı verir.

## 3. G3'ten G3-W2'ye neden geçildi?

İlk G3, GenImage testinde yüksek başarı verirken kişisel 60 gerçek fotoğrafın 30'una YZ dedi. Bu gözlem telefon görüntülerini ve güncel araçları daha iyi temsil eden ek veriyle yeni bir deneyi gerekli kıldı.

- **G3** araştırmanın GenImage referansıdır. Doğrusal sınıflandırıcı kullanır. Son karşılaştırmadaki üç bölgeli G3 kararında G4'ün ikinci sinyali de bulunur.
- **G3-W** ek kaynaklar ve ağırlıklı lojistik regresyonla eğitildi. İlk iyileşmenin ne kadarının bu tarifle sağlandığını gösterir.
- **G3-W2** ek veri bileşimini genişletti ve beş küçük sinir ağı kullandı. G4 karara katılmaz. Veri ve yöntem birlikte değiştiği için tüm farkı sinir ağına bağlayamayız.

### Büyük sınavın dökümü

Aşağıdaki sonuçlar [exam_results.csv](../results/g3w/exam_results.csv) dosyasından alınmıştır. İlk iki ölçümde düşük, diğerlerinde yüksek değer daha iyidir. G3-W2 sütununda yalnızca model çıktısı kullanılmıştır.

| Grup ve ölçüm | G3 | G3-W | G3-W2 |
|---|---:|---:|---:|
| S1 · 60 gerçek fotoğrafta yanlış alarm | %50,00 | %6,67 | %3,33 |
| S4 · 864 FODB örneğinde yanlış alarm | %29,5 | %3,1 | %1,3 |
| S3 · DOCCI / durağan YZ AUC | %60,74 | %89,43 | %97,15 |
| S5 · WildAIGC AUC | %51,64 | %69,34 | %79,35 |
| S6 · GenImage havuz AUC | %99,92 | %99,70 | %99,97 |
| S7 · COCOAI beş üretken modelin ortalama AUC'si | %96,50 | %98,17 | %99,43 |
| S8 · 33 bozulmanın ortalama AUC'si | %99,33 | %98,19 | %99,46 |
| S9 · Frontier özgün görüntüler AUC | %55,80 | %81,37 | %93,11 |

S1'deki %3,33 yalnız iki hataya karşılık gelir. Küme küçük olduğu için %95 Wilson aralığı yaklaşık %0,9–11,4'tür. S5'te gerçek görüntülerin %13,95'inde yanlış alarm olması, tek bir kişisel koleksiyondan tüm internete sonuç taşınamayacağını gösterir.

**14 Aralık 2026 S2 sınavı.** G3-W2, siteye geçişten sonra 40 gerçek fotoğraf ve 78 Seedream görüntüsünde sınandı. Ana piksel koşulunda 49/78 üretimi yakaladı (G3 27/78) ve 2/40 yanlış alarm verdi. S1 ve S2 gerçeklerinde kararsızlık 23/100’den 2/100’e indi. İki açık kabul koşulu sağlandı, ek %70 yakalama hedefine ulaşılamadı. Özgün dosyalarda piksel ile 50/78, dosya kaydı desteğiyle 78/78 üretim yakalandı. Örneklem tek telefon ve tek üretici ailesini kapsar. [S2 sınav betiği](../experiments/g3w/s2_exam.py)

### G3-W2'den G3-W3'e

G3-W2 güncel araçların görüntülerini daha sık kaçırıyordu. 13–19 Aralık'ta Qwen-Image-Bench'ten 18 üretken modelin görüntüleri, eşleştirilmiş gerçek fotoğraflarla birlikte eğitime eklendi. Mimari değişmedi. Kilitli sınavda yeni istemlerde yakalama %88,9'dan %96,3'e, bu sürümleriyle eğitimde olmayan beş üretken modelde %70,3'ten %83,8'e çıktı (ortak eşik). İkisinin eski sürümlerinden az sayıda örnek eğitimde vardı; şirketi de hiç görülmemiş üç modelde artış %62,8'den %82,0'a oldu. Önceden yazılan sekiz beklenti tuttu, daha eski +10 puan hedefi tutmadı. COCOAI ve WildAIGC'de site artık daha az "YZ" diyor. G3-W3 19 Aralık'ta siteye alındı. [Sınav sonuçları](w3j_results.md) · [Model kartı](model_card_g3w3.md)

### Neden beş ağ?

Beş sayısı eğitimden önce seçildi. Sonraki deneyde 10 farklı başlangıçtan oluşturulan alt gruplar geliştirme verisinde karşılaştırıldı. Ölçüt `M`, Reddit durağan YZ, Reddit video karesi ve OpenFake/FODB ayrımlarındaki üç AUC'nin ortalamasıdır.

| Ağ sayısı | Ortalama M | Ortak ağ içermeyen iki grup arasındaki karar farkı |
|---:|---:|---:|
| 1 | %97,995 | %4,676 |
| 5 | %98,071 | %1,766 |
| 10 | %98,080 | Ölçülemedi |

Beşten ona çıkmanın getirisi 0,009 puandır. İki ayrı onlu grubu karşılaştırmak için 20 ağ gerekirdi. Bu inceleme geliştirme kümesindeki karar kararlılığını anlatır. Beşin her koşulda en iyi sayı olduğunu göstermez. [Deney kodu](../experiments/g3w/ensemble_size.py) · [Özet](../results/g3w/ensemble_size/summary.json)

## 4. Model hangi ipuçlarına duyarlı?

Bu bölümdeki oranlar sitedeki G3-W3'ün cevabıdır. Parantez içindeki değer önceki model G3-W2'ye aittir. Beklentiler her ölçümden önce yazıldı.

**Ölçek deneyi (G5).** COCOAI'de YZ görüntülerinin ölçeği gerçeklerle eşleştirildiğinde AUC en fazla 0,16 puan değişti (0,15). Bu bulgu COCOAI'deki bu dönüşüm için geçerlidir. [Sonuçlar, bölüm D](w3o_results.md)

**Boyut kontrolü (WildAIGC).** Bu kümede gerçekler YZ görüntülerinden belirgin büyüktür. Yalnız uzun kenara bakan bir kural 84,0 AUC verir, G3-W3 ise 78,8. Boyutu yakın görüntüler karşılaştırıldığında G3-W3'ün AUC'si düşmedi, 81,6 ve 82,3 oldu. Model boyutun ötesinde bir ayrım yapıyor, ama bu küme tek başına güçlü bir kanıt sayılmamalıdır. [Sonuçlar, bölüm B](w3o_results.md)

**Bozulma deneyi (G6).** Gerçek fotoğraflarda yanlış alarm temiz durumda %0,3 (%0,5), en güçlü bulanıklıkta (`g6_blur5`) %19,2 (%25,4) oldu. YZ görüntülerini yakalama en güçlü gürültüde (`g6_noise0p01`) %61,8'e (%70,8) düştü. 33 bozulmanın ortalama AUC'si iki modelde de %99,45'tir; yüksek AUC bu sabit eşik sorunlarını tek başına göstermez. [Sonuçlar, bölüm A](w3o_results.md)

**Paylaşım kopyaları (Frontier).** Yakalama özgün dosyalarda %78,5, WhatsApp kopyalarında %76,2, Instagram kopyalarında %77,8 oldu. Küme 261 YZ görüntüsü içerir. [Sonuçlar, bölüm C](w3o_results.md)

**Parçaların yerini değiştirince (T1).** 128 piksellik parçalar karıştırıldığında gerçeklerde yanlış alarm %0,4 (%0,8), 16 piksellik parçalar karıştırıldığında %64,3 (%80,9) oldu. Çok küçük parça karıştırma görüntünün bütünlüğünü ve komşuluklarını bozuyor. Bu deney, modelin belirli bir nesneye baktığını kanıtlamaz. [Sonuçlar](w3m_results.md)

**Renkleri eşleyince (T2).** İki sahte türüyle sınandı.

| Sahte | Dokunulmamış | Gerçeğin tonlarıyla | Siyah beyaz |
|---|---:|---:|---:|
| Gerçek fotoğrafın yalnız kod çözücüden (VAE) geçmiş hali, 1.000 çift | %13,9 | %15,3 | – |
| Aynı fotoğrafın SD 1.5 ile yeniden üretimi, %50 güç, 300 fotoğraf | %88,0 | %84,7 | %70,0 |

Renk tonlarını birebir eşitlemek yakalamayı büyük ölçüde değiştirmiyor. Siyah beyazda ise belirgin düşüş var: Renk kararın bir parçasıdır, tek dayanağı değildir. İkinci deneyde önceden yazılan beş beklentinin ikisi tutmadı. [VAE deneyi](w3m_results.md) · [Yeniden üretim deneyi](w3n_results.md)

## 5. Hangi özellikler uygulamaya alınmadı?

**Üretken model ailesi.** G4-W2'nin üç bilinen ailede COCOAI dengeli doğruluğu %28,28 oldu. Yalnız cevap verilenlerde doğruluk %48,47'ydi. Bu iki ölçünün paydaları farklıdır. Realis piksel skorundan araç adı göstermiyor. [Aile sonuçları](../results/g4w/exam_g4w2.csv)

**Isı haritası.** G3 dönemindeki katkı haritası dört geçerlilik sınamasından yalnız dördüncüsünü geçti. Bu nedenle sitede şüpheli bölge boyanmıyor. Kullanıcıya kararın kaynağı, model tahmini, hata oranları ve sınırlılıklar gösteriliyor. Bu sınama yalnız G3'ün doğrusal yapısıyla yapıldı. G3-W2 ve G3-W3'ün sinir ağları için geçerli bir yerel açıklama yöntemi hâlâ açık bir araştırma sorusudur. [XAI sınamaları](../results/xai/xai_expectations.json)

## Sonuç okurken üç kontrol

1. **Modeli kontrol edin.** Eski G5–G7 tabloları G3 dönemine aittir. Sitedeki G3-W3 için [sınav](w3j_results.md) ve [ek ölçümlere](w3o_results.md), G3-W2 için [tamamlayıcı ölçümlere](../results/g3w/followup/) bakın.
2. **Birimi kontrol edin.** `exam_results.csv` yüzdelik değerler taşır. `followup` tablolarında oranlar çoğunlukla 0–1 aralığındadır. Örneğin 0,0752 ECE yaklaşık %7,52'dir.
3. **Paydayı kontrol edin.** S6 havuz AUC'si bütün örnekleri birlikte değerlendirir. `mean AUC` satırı kaynakları eşit ağırlıkla ortalar. S9'da özgün dosyalar ve paylaşım kopyaları aynı içeriği tekrar içerebilir.
