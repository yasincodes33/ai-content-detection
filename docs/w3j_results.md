# W3-J — Kilitli sınavın sonuçları

**19 Aralık 2026.** Sınav bir kez koşuldu. Betik, protokol, beklentiler ve eşikler önce GitHub'a gönderildi (`a1ca391`). Sonuçlardan sonra model, eşik veya beklenti değişmedi. Protokol: [w3j_protocol.md](w3j_protocol.md). Şekiller: `results/g3w3/figures/` (`python experiments/g3w3/w3l_figures.py`).

## Beklentiler

| No | Beklenti | G3-W2 | G3-W3 | Fark (%95 aralık) | Durum |
|---|---|---:|---:|---:|---|
| 1 | Qwen testinde YZ yakalama, en az +5 | %88,89 | %96,33 | +7,44 (6,00 ile 8,97) | Tuttu |
| 2 | Sekiz gerçek kaynakta ortalama yanlış alarm, en fazla +1 | %3,71 | %4,09 | +0,38 (−0,07 ile 0,91) | Tuttu |
| 3 | FODB telefonlarında yanlış alarm, en fazla %3 | %1,85 | %2,20 | +0,35 (−1,97 ile 3,47) | Tuttu |
| 4 | Beş eski kaynakta ortalama YZ yakalama, kayıp en fazla 2 | %86,39 | %87,86 | +1,47 (0,86 ile 2,11) | Tuttu |
| 5 | GenImage resmî test AUC, kayıp en fazla 0,5 | %99,97 | %99,97 | 0,00 | Tuttu |
| 6 | Görülmemiş beş üretken modelde yakalama, düşük değil | %70,27 | %83,77 | +13,49 (7,16 ile 20,73) | Tuttu |
| 6b | Luma, Microsoft, Recraft (yalnız bilgi) | %62,78 | %81,97 | +19,19 (9,38 ile 30,53) | – |
| 7 | JPEG 50 / 384 pikselde ek kayıp, en fazla 1 | | | +0,68 | Tuttu |
| 8 | Sitedeki kararsız oranı, en fazla +2 | %5,49 | %6,57 | +1,08 | Tuttu |

Takvimdeki eski **+10 puan hedefi tutmadı** (+7,44). FODB aralığı geniştir: 864 görüntü yalnız 48 sahneden gelir, üst uç +3'ü aşar.

## Küme küme (ortak eşik)

| Küme | YZ yakalama: G3-W2 → G3-W3 | Yanlış alarm: G3-W2 → G3-W3 | AUC: G3-W2 → G3-W3 |
|---|---:|---:|---:|
| Qwen testi | %88,9 → **%96,3** | %3,6 → **%2,5** | %98,18 → **%99,62** |
| Frontier | %74,4 → **%84,5** | %3,3 → %4,9 | %93,78 → **%95,36** |
| OpenFake durağan / DOCCI | %83,5 → **%87,9** | %3,9 → %4,2 | %97,15 → %97,88 |
| OpenFake video / DOCCI | %96,6 → %96,8 | %3,9 → %4,2 | %99,51 → %99,46 |
| WildAIGC | %60,3 → %64,3 | %14,9 → %17,4 | %79,35 → %78,75 |
| GenImage resmî test | %99,4 → %99,1 | %0,7 → %0,5 | %99,97 → %99,97 |
| COCOAI | %92,2 → %91,2 | %0,9 → %0,6 | %99,43 → %99,48 |
| GenImage, 33 bozulma ortalaması | %96,3 → %95,7 | %3,2 → %2,9 | %99,46 → %99,46 |
| S2 (yalnız rapor) | %66,7 → %78,2 | 2 / 40 → 2 / 40 | – |
| Kendi 60 fotoğraf | – | 2 / 60 → 2 / 60 | – |

Qwen testinde en zayıf üretken model FLUX.2 Max %72,0'dan %91,5'e çıktı; G3-W3'ün en düşüğü gpt-image-2 (%91,0). Fotoğraf benzeri YZ'lerde yakalama %83,7'den %94,6'ya çıktı.

## Sitenin üç cevabıyla

| Görüntü grubu | G3-W2: YZ / kararsız / gerçek | G3-W3: YZ / kararsız / gerçek |
|---|---:|---:|
| Qwen testi YZ | %87,6 / 6,1 / 6,4 | **%93,8 / 4,1 / 2,2** |
| Frontier YZ | %72,4 / 9,1 / 18,5 | **%77,4 / 12,1 / 10,5** |
| OpenFake durağan YZ | %81,8 / 8,4 / 9,8 | %82,1 / 10,7 / 7,1 |
| WildAIGC YZ | %57,8 / 13,8 / 28,3 | %54,0 / 20,2 / 25,8 |
| COCOAI YZ | %91,1 / 5,0 / 3,9 | **%86,7 / 8,2 / 5,1** |
| GenImage YZ | %99,2 / 0,5 / 0,2 | %98,5 / 1,1 / 0,4 |
| Sekiz gerçek kaynak, yanlış "YZ" ortalaması | %3,2 | **%2,3** |

## Zayıf kalan veya gerileyen yerler

1. **COCOAI (2022–2024 modelleri):** Sitede "YZ" cevabı 4,5 puan azaldı (4,2 ile 4,7). Çoğu kararsıza kaydı, "gerçek" denenler 1,3 puan arttı. AUC değişmedi; model ayırma gücünü yitirmedi, sınır yükseldi.
2. **WildAIGC:** İki model için de en zor küme. Ortak eşikte yakalama ile yanlış alarm birlikte arttı, AUC 0,6 puan düştü. İlerleme yok.
3. **Frontier gerçekleri:** Ortak eşikte yanlış alarm 1,6 puan arttı (0,3 ile 3,1). Sitenin sınırında artış yok (%2,7 → %2,4).
4. **gpt-image-2, Frontier'de %52'de kaldı** (G3-W2 %50), oysa Qwen testinde %91. Yalnız 12 farklı görüntü var; yine de aynı üretken modelin başka kaynaktan gelen görüntülerine kazancın taşınmadığını gösteriyor.

## Kalibrasyon

Dondurulan Platt olasılıkları; gerçek ve YZ'ye eşit ağırlık, 10 aralık.

| Küme | ECE: G3-W2 → G3-W3 | %20'nin altında gösterilen YZ |
|---|---:|---:|
| Qwen testi | %4,1 → **%1,8** | %5,6 → %1,9 |
| Frontier | %11,9 → %8,6 | %15,8 → %9,8 |
| OpenFake / DOCCI | %6,5 → %5,5 | %8,3 → %5,9 |
| WildAIGC | %13,4 → %12,9 | %25,3 → %23,3 |
| GenImage | %0,7 → %1,0 | %0,2 → %0,3 |
| COCOAI | %4,1 → %6,0 | %3,3 → %4,2 |

## Yorum sınırları

- Tamamen taze tek küme Qwen testidir. Onun görüntüleri eğitimle aynı veri setinden ve aynı 18 üretken modelden gelir; istemler farklıdır. Yeni modellere genellemenin kanıtı bu değil, Frontier'dir.
- G3-W2'nin diğer kümelerdeki sonuçlarını biliyorduk. G3-W3'ün verisi ve tarifi bu kümelerdeki görüntülerle seçilmedi.
- Aralıklar eşikleri sabit kabul eder; çoklu karşılaştırma düzeltmesi yoktur.

## Yeniden üretim

Ek tablolar kayıtlı skorlardan hesaplanır: `python experiments/g3w3/w3j_report.py`. Bütün çıktılar `results/g3w3/w3j/` klasöründedir.
