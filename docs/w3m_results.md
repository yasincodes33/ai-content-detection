# W3-M — Jürinin iki testi G3-W3 ile: Sonuçlar

**19 Aralık 2026.** Protokol ve beklentiler sonuçlardan önce yazıldı: [w3m_protocol.md](w3m_protocol.md). Yalnız bilgi amaçlıdır; model, sınırlar ve site değişmedi. Aynı koşuda G3-W2 yeniden ölçüldü ve 13 Aralık kaydıyla aynı çıktı (en büyük fark 0,000003 puan). Boş karıştırma da temizle aynı.

**Dört beklenti ve dört T2 kuralı tuttu.** Sayılar sitenin "yapay zekâ" cevabının yüzdesidir (aksi yazmıyorsa).

## T1 — Parçaları karıştırınca karar değişiyor mu?

| Parça boyu | Gerçeğe yanlış alarm: G3-W2 → G3-W3 | Yakalama: G3-W2 → G3-W3 | AUC: G3-W2 → G3-W3 |
|---|---:|---:|---:|
| Özgün | 0,5 → 0,3 | 99,2 → 98,5 | 99,97 → 99,97 |
| 128 piksel | 0,8 → 0,4 | 97,7 → 96,1 | 99,90 → 99,90 |
| 64 piksel | 2,6 → 1,1 | 96,8 → 93,6 | 99,64 → 99,69 |
| 32 piksel | 27,9 → 14,7 | 97,9 → 94,1 | 96,02 → 96,74 |
| 16 piksel | 80,9 → **64,3** | 99,3 → 97,1 | 79,91 → **82,54** |

- **Büyük parçalarda karar neredeyse değişmiyor.** Model sahnenin bütününden çok yerel dokuya bakıyor.
- **16 pikselde gerçeklerin çoğuna hâlâ "yapay zekâ" deniyor.** Yüzlerce yapay kenar eğitimde görülmemiş bir girdi. G3 ile yapılan deneyde (§8.24) eğitime az sayıda karıştırılmış gerçek eklemek bunu büyük ölçüde düzeltmişti; G3-W3'ün eğitimine eklenmedi.
- **G3-W3 bu zayıflıkta daha iyi ama çözmüş değil.** İyileşmenin bir kısmı sitenin sınırının yükselmesinden geliyor; yakalama da 2–4 puan azaldı. Ortak eşikte de yanlış alarm 82,8 → 71,3 ve AUC +2,6 puan, yani ayırma gücü de biraz arttı. Nedeni ayrıca sınanmadı.

## T2 — Sahtenin renkleri gerçeğinkine eşitlenince ne oluyor?

1.000 çift. "Sahte" burada aynı gerçek fotoğrafın SD 1.4'ün kod çözücüsünden (VAE) geçmiş halidir; içerik aynı, yalnız ince doku farklı.

| Görüntü | G3-W2 | G3-W3 [%95] |
|---|---:|---:|
| Gerçek (R) | 0,3 | 0,1 [0,0, 0,3] |
| Gerçek + sahtenin tonları (R_kanalF) | 0,8 | 0,2 [0,0, 0,5] |
| Gerçek + sahtenin renkleri, 16 px blok (R_b16F) | 1,6 | 1,1 [0,6, 1,8] |
| Sahte (F) | 17,0 | 13,9 [11,7, 16,3] |
| Sahte + gerçeğin tonları (F_kanal) | 18,4 | **15,3** [13,1, 17,6] |
| Sahte + gerçeğin renkleri, 16 px blok (F_b16) | 6,6 | 5,0 [3,7, 6,3] |

| Kural | G3-W3 | Sonuç |
|---|---:|---|
| 1. AUC(R, F) aralığının alt ucu en az %80 | 83,2 [82,0, 84,5] | Test bilgilendirici |
| 2. F_kanal − F, ±5 puan içinde | +1,4 [0,6, 2,3] | Kanal tonu belirleyici değil |
| 3. F_b16 − R_b16F sıfırdan büyük | +3,9 [2,7, 5,1] | Diziliş renkten daha belirleyici |
| 4. Eşitleme işleminin etkisi en fazla 5 puan | en çok +1,0 [0,5, 1,6] | İşlem tek başına yanıltmıyor |

- **Bu testte karar renk tonundan gelmiyor.** (Sonradan yapılan [yeniden üretim deneyinde](w3n_results.md) tonun küçük, rengin ise belirgin bir payı çıktı.) Gerçeğin tonlarını birebir taşıyan sahteye "yapay zekâ" deme oranı düşmüyor.
- **Küçük bloklarda renkler eşitlenince oran üçte bire iniyor.** Bu işlem ince dokuyu da gerçeğe yaklaştırıyor; sonuç, kararın birkaç piksellik dokuda olmasıyla uyumlu.
- **Olumsuz sonuç:** Sitenin modeli bu sahtelerin yalnız %13,9'una "yapay zekâ" diyor (G3-W2'de %17,0), %77'sine "gerçek" diyor. Yalnız kod çözücüden geçmiş gerçek bir fotoğraf zor bir örnektir. AUC değişmedi (83,5 → 83,2); fark sınırın yükselmesinden.

## Sınırlar

- T2 sahteleri tam üretim değildir; yalnız SD ailesinin kod çözücü izini taşır. Oranlar başka üretken modellere taşınamaz.
- T1 yalnız GenImage'da ölçüldü.
- İki testin sonuçları G3 ve G3-W2 için önceden biliniyordu; beklentiler buna dayanır.

## Yeniden üretim

`python experiments/g3w3/w3m_jury_tests.py` (yaklaşık 80 saniye; kayıtlı özellikler gerekir). Tablolar `results/g3w3/w3m/`, şekiller `results/g3w3/figures/22_patch_shuffle.png` ve `23_color_match.png`.
