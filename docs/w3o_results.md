# W3-O — G3-W3'ün eksik ölçümleri: Sonuçlar

**20 Aralık 2026.** Protokol ve beklentiler sonuçlardan önce yazıldı: [w3o_protocol.md](w3o_protocol.md). Ölçüm bir kez yapıldı; model, sınırlar ve site değişmedi. Aynı koşuda G3-W2'nin eski sayıları yeniden üretildi (en büyük fark 0,0004 puan).

**Dokuz beklentinin dokuzu tuttu.** Bu, G3-W3'ün her yerde iyi olduğu anlamına gelmez: 3. ve 9. beklenti bir zayıflığın sürdüğünü veya büyüdüğünü öngörüyordu. Sayılar, aksi yazmıyorsa, sitenin cevabının yüzdesidir.

## A. Bozulmuş görüntülerde sitenin cevabı

GenImage resmî test, 99.989 görüntü.

| Görünüm | Gerçeğe yanlış "YZ": G3-W2 → G3-W3 | YZ'yi yakalama: G3-W2 → G3-W3 | YZ'ye "gerçek": G3-W2 → G3-W3 |
|---|---:|---:|---:|
| Temiz | 0,5 → 0,3 | 99,2 → 98,5 | 0,2 → 0,4 |
| **33 bozulmanın ortalaması** | **2,8 → 1,9** | **95,8 → 93,8** | 2,0 → 2,7 |
| Web zinciri | 0,6 → 0,4 | 94,2 → 91,4 | 2,3 → 3,2 |
| JPEG 40 | 0,6 → 0,3 | 96,4 → 93,4 | 1,2 → 2,1 |
| WebP 50 | 5,1 → 2,4 | 98,8 → 97,4 | 0,3 → 0,6 |
| Küçültme ×0,25 | 3,2 → 2,5 | 95,8 → 94,1 | 1,5 → 2,1 |
| Bulanıklık σ 3 | 18,1 → 16,3 | 97,1 → 95,9 | 1,0 → 1,3 |
| Bulanıklık σ 5 | 25,4 → **19,2** | 93,4 → 91,3 | 2,8 → 3,1 |
| Gürültü 0,01 | 0,3 → 0,1 | 70,8 → **61,8** | 17,2 → **22,4** |
| Karışık zincir 5 | 3,8 → 2,4 | 88,0 → 84,0 | 6,4 → 8,0 |

- **Hesap notu:** Buradaki oranlar ve AUC, sekiz üretken model klasörünün eşit ağırlıklı ortalamasıdır. Sınav belgesi bütün görüntüleri tek havuzda sayar; bu yüzden orada G3-W2'nin temiz yanlış alarmı %0,6, bozulma AUC'si %99,46 görünür.
- **Ayırma gücü aynı:** 33 bozulmanın ortalama AUC'si iki modelde de 99,45. Fark, G3-W3'ün daha yüksek sınırından geliyor: Yanlış alarm azalıyor, yakalama da azalıyor.
- **Bulanık gerçek fotoğraf hâlâ en büyük yanlış alarm nedeni.** σ 5'te her beş gerçekten birine "yapay zekâ" deniyor.
- **Gürültü geriledi:** En güçlü gürültüde yakalama 9 puan düştü.

## B. WildAIGC'de model boyuta mı bakıyor?

| Kenar | Yalnız boyutla AUC | Genel AUC: G3-W2 / G3-W3 | Boyutu yakın görüntüler içinde AUC: G3-W2 / G3-W3 |
|---|---:|---:|---:|
| Kısa kenar | 77,8 | 79,4 / 78,8 | 81,2 / **81,6** [78,3, 84,7] |
| Uzun kenar | **84,0** | 79,4 / 78,8 | 83,2 / **82,3** [78,4, 86,2] |

- **Okuma kuralı tuttu (alt uçlar 70'in üstünde):** Model bu kümede boyutun ötesinde bir ayrım yapıyor. Boyut eşitlenince AUC düşmüyor, biraz yükseliyor.
- Aynı sınıfın içinde skor ile kısa kenarın sıra ilişkisi zayıf: gerçeklerde +0,13, YZ'de +0,07. Büyük gerçekler biraz daha yüksek puan alıyor; bu, "büyük = gerçek" kısayolunun tersidir.
- **Kümenin kendi kusuru:** Gerçekler YZ görüntülerinden belirgin büyük. Yalnız uzun kenara bakan bir kural 84,0 AUC alıyor, yani modelden yüksek. Bu yüzden WildAIGC'de 78,75 tek başına güçlü bir sonuç sayılamaz.
- Gruplar içinde küçük boyut farkları kalır; bu denetim boyutun hiç etkisi olmadığını kanıtlamaz.

## C. Paylaşılan kopyalar (Frontier)

| Kopya | Gerçeğe yanlış "YZ": G3-W2 → G3-W3 | YZ'yi yakalama: G3-W2 → G3-W3 | G3-W3'te özgüne göre fark [%95] |
|---|---:|---:|---:|
| Özgün | 3,1 → 2,9 | 71,3 → **78,5** | – |
| WhatsApp | 2,3 → 2,1 | 72,4 → **76,2** | −2,3 [−5,0, 0,0] |
| Instagram | 3,1 → 2,5 | 72,8 → **77,8** | −0,8 [−2,7, 1,1] |
| Yeniden paylaşım | 2,5 → 2,3 | 73,2 → **77,0** | −1,5 [−3,4, 0,0] |

Paylaşım, piksel modelinin cevabını az etkiliyor. Küme küçük: 261 YZ ve 486 gerçek görüntü. Dosya etiketi bu ölçümde kullanılmadı.

## D. Ölçek eşleştirme (COCOAI)

| Üretken model | AUC, G3-W3 | Ölçek eşitlenince | Fark [%95] | G3-W2'de fark |
|---|---:|---:|---:|---:|
| DALL·E 3 | 99,60 | 99,59 | −0,01 [−0,02, 0,00] | −0,01 |
| Midjourney v6 | 98,65 | 98,49 | −0,15 [−0,19, −0,11] | −0,15 |
| SD 2.1 | 99,92 | 99,87 | −0,05 [−0,06, −0,03] | −0,05 |
| SD 3 | 99,36 | 99,20 | −0,16 [−0,21, −0,12] | −0,12 |
| SDXL | 99,88 | 99,76 | −0,11 [−0,14, −0,09] | −0,10 |

Görüntü boyutunu eşitlemek ayırma gücünü neredeyse değiştirmiyor.

## E. Sitenin gösterdiği yüzde ne kadar doğru?

ECE, gösterilen olasılık ile gerçekleşen arasındaki ortalama farktır (15 aralık, iki sınıf eşit ağırlıklı); düşük iyidir.

| Küme | ECE: G3-W2 → G3-W3 |
|---|---:|
| GenImage, seçime girmeyen doğrulama | 0,6 → 1,0 |
| OpenFake | 7,5 → 6,6 |
| WildAIGC | 13,7 → 13,0 |
| Frontier özgün / WhatsApp / Instagram / yeniden paylaşım | 12,0 / 12,4 / 11,4 / 11,8 → **8,0 / 9,4 / 8,3 / 9,0** |
| COCOAI, beş model birlikte | 4,1 → 6,0 |
| COCOAI: DALL·E 3 / SD 2.1 / SDXL | 2,2 / 1,5 / 2,2 → 3,0 / 2,4 / 3,6 |
| COCOAI: SD 3 | 6,0 → 8,3 |
| COCOAI: **Midjourney v6** | 10,8 → **14,3** |

- **FODB telefon fotoğrafları (yalnız gerçek):** Gösterilen ortalama olasılık %3,4 → %3,1. %50'yi geçen pay 1,4 → 0,7.
- **Yeni araçlarda iyileşme, eski araçlarda gerileme var.** Midjourney v6 görüntülerinin %27'sine %50'nin altında olasılık veriliyor (G3-W2'de %20).
- WildAIGC'de yüzde hâlâ yanıltıcı olabilir.

## Sınırlar

- Bütün kümeler daha önce açılmıştı; bunlar yeni bir sınav değil, aynı sınavın ayrıntılarıdır.
- WildAIGC ve Frontier küçüktür; bu kümelerde birkaç puanlık farklar kesin sayılmaz.
- Ölçülmeyenler: ağ sayısı (G3-W2'de ölçüldü, mimari aynı), araç ailesi tanıma, az örnekli eşik ayarı (site kullanmıyor), ısı haritası (sinir ağı için yeni yöntem gerekir).

## Yeniden üretim

`python experiments/g3w3/w3o_missing_parts.py check` yalnız G3-W2 ile denetler. Aynı komut `check` olmadan iki modeli ölçer (her biri yaklaşık 5–8 dakika). Tablolar `results/g3w3/w3o/`, şekiller `results/g3w3/figures/` altında 28–30.
