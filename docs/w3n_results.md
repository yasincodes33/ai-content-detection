# W3-N — Yeni T2: Sonuçlar

**19 Aralık 2026.** Protokol ve beklentiler sonuçlardan önce yazıldı: [w3n_protocol.md](w3n_protocol.md). 300 gerçek fotoğraf, SD 1.5 ile beş güçte yeniden üretildi (1.500 görüntü). Ölçüm bir kez yapıldı. Model, sınırlar ve site değişmedi.

**Beş beklentinin üçü tuttu, ikisi tutmadı (3 ve 5).** Sayılar sitenin "yapay zekâ" cevabının yüzdesidir (G3-W3).

## Sonuç

| Güç | Üretim | + gerçeğin tonları | + gerçeğin renkleri, 16 px blok | Siyah beyaz | AUC (gerçek, üretim) |
|---|---:|---:|---:|---:|---:|
| %0 | 11,0 | 9,7 | 3,7 | 4,0 | 77,6 |
| %30 | 58,7 | 58,3 | 32,0 | 36,3 | 96,6 |
| **%50** | **88,0** | **84,7** | **67,3** | **70,0** | 99,3 |
| %70 | 95,0 | 90,3 | 80,0 | 87,0 | 99,8 |
| %100 | 98,0 | 87,0 | 51,0 | 92,0 | 99,9 |

Kontrol, gerçek fotoğraflar: dokunulmamış 0,7; siyah beyaz 0,3; üretimin tonlarıyla 0,7–1,3; üretimin renkleriyle 16 piksellik blokta sırasıyla 1,7 / 13,0 / 26,7 / 24,0 / 13,3.

## Kurallar (%50 güç)

| Kural | Değer [%95] | Sonuç |
|---|---:|---|
| 1. Üretimin yakalanması en az %50 | 88,0 [84,3, 91,7] | Test bilgilendirici |
| 2. Ton farkı ±5 puan içinde mi? | −3,3 [−6,0, −1,0] | **Belirsiz:** Küçük ama gerçek bir düşüş; aralık −5'i biraz aşıyor |
| 3. Siyah beyaz farkı | −18,0 [−22,3, −13,7] | **Renk belirleyici** |
| 4. Gerçek + üretimin tonları − gerçek, üst uç en fazla 5 | 0,0 [0,0, 0,0] | Ton eşitleme gerçeği yanıltmıyor |

## Beklentiler

| No | Beklenti | Sonuç |
|---|---|---|
| 1 | Yakalama güçle artar, %100'de en az %90 | Tuttu: 11,0 < 58,7 < 88,0 < 95,0; %100'de 98,0 |
| 2 | %0'da %30'un altında | Tuttu: 11,0 |
| 3 | %50'de ton farkı ±5 puan içinde | **Tutmadı:** Nokta değeri −3,3, ama aralık −6,0'a iniyor |
| 4 | %50'de blok eşitleme en az 10 puan düşürür | Tuttu: −20,7 [−26,0, −15,7] |
| 5 | %50'de siyah beyaz en fazla 15 puan düşürür | **Tutmadı:** −18,0 |

## Ne anlama geliyor?

- **Gerçeğin bütün tonlarını taşıyan üretimlerin %84,7'si yine yakalanıyor.** 264 yakalanan görüntünün 251'i tonlar değişince de yakalandı; AUC 99,3'te kaldı. Model renk sayımına bakarak karar vermiyor, ama tonun küçük bir payı var.
- **Rengin payı var.** Siyah beyazda yakalama 88,0'dan 70,0'a iniyor, AUC 99,3 → 98,0. "Karar renkten tamamen bağımsız" denemez. Eğitimde siyah beyaz görüntü az olabilir; düşüşün ne kadarının bundan geldiği ölçülmedi.
- **Küçük bloklarda eşitleme iki yönde de çalışıyor.** Üretim gerçeğe yaklaşınca yakalama 67,3'e iniyor; gerçek üretime yaklaşınca yanlış alarm 26,7'ye çıkıyor. Sonuç, kararda renklerin yerel dizilişinin ağır bastığıyla uyumlu. Bu işlem blok kenarları da eklediği için "zararsız" değildir; 4. kural yalnız ton eşitlemeyi denetliyordu.
- **Güç %100'de ton eşitleme 11,0 puan düşürüyor [−14,7, −8,0].** Orada sahne tamamen farklı; tonları zorla taşımak görüntüyü daha çok bozuyor. Nedeni ayrıca sınanmadı.
- **Zayıf yan:** Fotoğrafa çok yakın üretimler kaçabiliyor. %30 güçte yakalama 58,7; yalnız kodlanıp geri çizilen fotoğrafta (%0) 11,0.

## G3-W2 ile

| Güç | Üretim: G3-W2 → G3-W3 | + gerçeğin tonları: G3-W2 → G3-W3 |
|---|---:|---:|
| %0 | 15,3 → 11,0 | 17,3 → 9,7 |
| %30 | 70,7 → 58,7 | 69,3 → 58,3 |
| %50 | 92,3 → 88,0 | 91,7 → 84,7 |
| %70 | 97,3 → 95,0 | 94,7 → 90,3 |
| %100 | 99,7 → 98,0 | 93,3 → 87,0 |

G3-W3 bu testte G3-W2'den geride; gerçeklerde yanlış alarm 1,3 → 0,7. Ayırma gücü aynı (%50'de iki modelde de AUC 99,3). G3-W3'ün "yapay zekâ" sınırı daha yüksek; ortak eşikte fark küçülüyor ama kapanmıyor (%30'da 73,0 → 67,3, %50'de 93,7 → 92,0).

## Sınırlar

- Tek üretken model (SD 1.5) ve dedektörün eğitimde gördüğü bir aile. Sonuç başka araçlara kendiliğinden taşınmaz.
- 300 fotoğraf; aralıklar birkaç puan geniştir.
- %70 ve %100 güçte sahne değişir; "aynı fotoğrafın sahtesi" ifadesi yalnız düşük güçler için uygundur.
- Her tonun hem aynı sayıda hem birebir aynı konumda olması, görüntünün gerçeğin aynısı olması demektir. 16 piksellik blok bu şarta yaklaşır, tam karşılamaz.

## Yeniden üretim

`python experiments/g3w3/w3n_generate.py full` (yaklaşık 2,5 saat), ardından `w3n_measure.py views` ve `w3n_measure.py`. Tablolar `results/g3w3/w3n/`, şekiller `results/g3w3/figures/` altında 24–27. Üretilen görüntüler depoya konmaz.
