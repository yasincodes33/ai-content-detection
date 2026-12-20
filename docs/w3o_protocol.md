# W3-O — G3-W3'ün eksik ölçümleri

**20 Aralık 2026.** Bu metin ölçümlerden önce yazıldı. Betik, dosyanın o anki özetini `results/g3w3/w3o/w3o_run.json` içine kaydeder.

## Neden?

G3-W2 için 12–13 Aralık'ta ölçülen bazı ayrıntılar G3-W3 için yok. Kilitli sınav (W3-J) aynı kümeleri kullandı ama bu dökümleri vermedi. Yeni görüntü okunmaz, yeni eğitim yapılmaz; kayıtlı özellikler ve sınavın kayıtlı skorları kullanılır.

**Model, sınırlar, olasılık formülü ve site sonuçlara göre değişmez.** Sonuçlar betimleyicidir.

**Önceden görülenler:** G3-W2'nin bütün bu ölçümleri; G3-W3'ün sınavdaki toplu oranları, 33 bozulmada ortak eşikle oranları ve altı küme çiftinde 10 aralıklı kalibrasyonu. Beklentiler bunlara dayanır. G3-W3'ün aşağıdaki dökümlerine bakılmadı.

## Ölçümler

| No | Ölçüm | Nasıl? |
|---|---|---|
| A | 33 bozulmada sitenin üç cevabı | GenImage resmî test, 99.989 görüntü. Sekiz klasörün eşit ağırlıklı ortalaması |
| B | WildAIGC'de boyut kontrolü | Görüntüler kısa kenara, ayrıca uzun kenara göre on eşit gruba bölünür. AUC her grubun içinde hesaplanır, gerçek × YZ çift sayısıyla ağırlıklanır. Ayrıca her sınıfın içinde skor ile kenar uzunluğunun sıra ilişkisi (Spearman) |
| C | Frontier'de dört kopya ayrı ayrı | Özgün, WhatsApp, Instagram, yeniden paylaşım. Farklar aynı görüntünün kopyaları üzerinden |
| D | COCOAI'de ölçek eşleştirme (G5) | YZ görüntülerinin kısa kenarı gerçeklerinkine eşitlenmiş hali ile özgün hali arasındaki AUC farkı |
| E | Kalibrasyon dökümü | Sitede gösterilen olasılık; 15 aralıklı ECE, iki sınıf eşit ağırlıklı. val_rest, OpenFake, FODB (yalnız gerçek), WildAIGC, dört Frontier kopyası, COCOAI ve beş modeli |

**WildAIGC'de boyutun kendisi:** Dedektör olmadan, yalnız uzun kenarla AUC 84,0, kısa kenarla 77,8 (gerçekler daha büyük). G3-W3'ün genel AUC'si 78,75. Model görüntünün boyutunu doğrudan görmez, ama küçültmenin bıraktığı izden dolaylı öğrenmiş olabilir.

**Denetim:** G3-W2 aynı koşuda yeniden ölçülür ve kayıtlı sonuçlarıyla aynı çıkmalıdır (oran, AUC ve ECE'de en fazla 0,02 puan fark). Çıkmazsa durulur.

**Aralıklar:** %95, 1.000 çekiliş. Frontier'de aynı görüntünün kopyaları birlikte çekilir.

## B'nin okuma kuralı

Boyut grupları içindeki AUC'nin alt ucu iki kenar için de en az %70 ise "Model bu kümede boyutun ötesinde bir ayrım yapıyor" denir. Değilse boyut kısayolu dışlanamaz.

## Beklentiler

| No | Beklenti | Neden? |
|---|---|---|
| 1 | A: 33 bozulmanın ortalamasında gerçeklere yanlış "yapay zekâ", G3-W2'den düşük | Sitenin üst sınırı yükseldi |
| 2 | A: En kötü görünüm en güçlü bulanıklık (σ 5); yanlış "yapay zekâ" %10 ile %25 arasında | G3-W2'de %25,4; ortak eşikte iyileşme az |
| 3 | A: En güçlü gürültüde (0,01) yakalama %70'in altında | G3-W2'de %70,8; ortak eşikte 3,6 puan düştü |
| 4 | B: Okuma kuralı tutar | G3-W2'de grup içi AUC 80 dolayındaydı |
| 5 | C: Üç paylaşım kopyasında yakalama, özgünden en fazla 5 puan farklı | G3-W2'de kopyalar yakındı |
| 6 | C: Dört kopyada da gerçeklere yanlış "yapay zekâ" en fazla %5 | Dört kopya birlikte %2,4 |
| 7 | D: Beş üretken modelin hepsinde AUC farkı en fazla 0,5 puan | G3-W2'de en fazla 0,15 |
| 8 | E: FODB gerçeklerinde ortalama olasılık en fazla %5 | G3-W2'de %3,4 |
| 9 | E: COCOAI'de en kötü kalibrasyon Midjourney v6'da ve G3-W2'den (10,8) kötü | Sitede yakalaması en çok düşen model |
