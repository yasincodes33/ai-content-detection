# W3-N — Yeni T2: Gerçek fotoğrafın yapay zekâ üretimi ve renk eşitleme

**19 Aralık 2026.** Bu metin hiçbir dedektör sonucu görülmeden yazıldı. 8 deneme fotoğrafına yalnız gözle bakıldı ve dedektör çalıştırılmadı; bu 8 fotoğraf ana deneyde yok.

## Soru

Vize jürisi: "Gerçek bir görselin her tonu aynı sayıda ve aynı konumda olacak şekilde sahtesini üret, dedektörün kararını kontrol et."

2 Aralık'taki T2'de sahteler fotoğrafın yalnız kod çözücüden (VAE) geçmiş haliydi; tam bir üretim değildi ve model bunların azını yakalıyordu. Burada aynı fotoğraf üretken modelin tamamına yeniden ürettirilir.

## Veri

- GenImage resmî testinden 300 gerçek: renkli, kısa kenarı en az 512, uzun kenarı en fazla 1.600 piksel, sekiz klasörden eşit sayıda (tohum 42). Kısa kenar 512'ye küçültülür, ortadan 512 × 512 alınır.
- Üretim: Stable Diffusion 1.5, görüntüden görüntüye. DDIM, 50 adım, yönlendirme 7,5, istem "a photo of a (sınıf adı)".
- **Güç**, gürültü yolunun ne kadarına gidildiğidir: %0 (yalnız kodla ve geri çiz), %30, %50, %70, %100 (neredeyse sıfırdan üretim).
- Gerçek kare ve üretimler aynı boyutta, JPEG 96 ve 4:4:4 ile kaydedilir.
- Her görüntü bir kez üretilir; beğenilmeyen üretim atılmaz veya yenilenmez.

## Görünümler

Eşitlemeler modelin gördüğü 256 × 256 karede yapılır; kullanılan kod 2 Aralık'takiyle aynıdır (`src/features/color_match.py`).

| Görünüm | Açıklama |
|---|---|
| Gerçek, Üretim | Dokunulmamış |
| Üretim + gerçeğin tonları | Her renk kanalında her tondan piksel sayısı gerçekle birebir aynı |
| Üretim + gerçeğin renkleri, 16 piksellik blok | Her blokta gerçeğin o bloktaki renkleri; "aynı konum" şartına yaklaşır |
| Gerçek + üretimin tonları; gerçek + üretimin renkleri (16 piksellik blok) | Kontrol: İşlem tek başına yanıltıyor mu? |
| Gerçek ve üretim, siyah beyaz | Renk tamamen kaldırılır |

## Ölçü ve okuma

Ana ölçü sitenin "yapay zekâ" cevabıdır (G3-W3, dondurulmuş üst sınır). G3-W2, ortak eşik ve AUC de raporlanır. Fark aralıkları fotoğraf çekilişiyle bulunur (klasör tabakalı, 1.000 tekrar). **Ana sonuç %50 güçtür;** öteki güçler eğriyi gösterir.

1. **Bilgilendirici mi?** %50'de dokunulmamış üretimin yakalanması en az %50 olmalı. Olmazsa ana soruya %50'de cevap verilemez; bu açıkça yazılır ve %50'yi geçen güçler yalnız betimsel okunur.
2. **Ton belirleyici mi?** "Üretim + gerçeğin tonları − Üretim" farkının %95 aralığı ±5 puan içindeyse ton belirleyici değildir. Aralık tümüyle −5'in altındaysa ton belirleyicidir. Diğer durumlar belirsizdir.
3. **Renk gerekli mi?** Siyah beyaz üretimde aynı ölçü kullanılır.
4. **İşlem zararsız mı?** "Gerçek + üretimin tonları − Gerçek" farkının üst ucu en fazla 5 puan olmalı.

Model, eşik ve görünümler sonuçlara göre değişmez. Bütün güçler ve tutmayan beklentiler raporlanır.

## Beklentiler

| No | Beklenti | Neden? |
|---|---|---|
| 1 | Yakalama güçle birlikte artar: %0 < %30 < %50 < %70 ve %100 en az %90 | Model SD 1.5'in sıfırdan üretimlerini %99 yakalıyor; %0 eski T2'ye benzer |
| 2 | %0'da yakalama %30'un altında | Eski T2'de %13,9 |
| 3 | %50'de ton farkı ±5 puan içinde | Eski T2'de +1,4 |
| 4 | %50'de 16 piksellik blok eşitleme yakalamayı en az 10 puan düşürür | İnce dokuyu da gerçeğe yaklaştırıyor |
| 5 | %50'de siyah beyaz, yakalamayı en fazla 15 puan düşürür | Karar dokuya dayanıyorsa renk olmadan da sürmeli |

## Sınırlar

- Tek üretken model ve dedektörün eğitimde gördüğü bir araç ailesi; sonuç başka araçlara kendiliğinden taşınmaz.
- Güç arttıkça sahne de değişir; %70 ve %100'de "aynı fotoğrafın sahtesi" denemez. Bu güçlerde ton eşitleme görüntüyü daha çok bozabilir.
- Gerçekler GenImage'ın büyük fotoğraflarından seçildi; resmî testin tamamını temsil etmez.
