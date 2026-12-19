# W3-I — G3-W3 tam eğitimi ve doğrulama

**19 Aralık 2026.** Kilitli test açılmadı. Sitedeki model hâlâ G3-W2. Beklentiler: [w3i_expectations.md](w3i_expectations.md).

## Model

| | |
|---|---|
| Tarif | DINOv3 L18+L23+L24 ortalamaları → 256 nöronlu ağ; M2 eşleme, D1 biçim, A2 artırma, R3 payları |
| Eğitim satırı | 595.834 (GenImage 512.000, eski ek kaynaklar 40.634, Qwen ve eşleri 43.200); her görüntü iki görünümle |
| Ağlar | 5 ağın ortalaması (tohum 0–4), 8 tur |
| Dosya | `results/g3w3/w3i/params_g3w3.npz` (Git dışında), SHA-256 `0786f00b…deaae` |
| Denetim | Eski satırların ortalaması G3-W2'nin kayıtlı ortalamasıyla uyuştu (fark 4,8 × 10⁻⁶). Pilottan alınan özelliklerin 48 örneği yeniden hesaplandı, fark 0 |

Eşikler ve bölgeler `w3i_frozen.json` dosyasında donduruldu. G3-W2 için aynı kodla hesaplanan bölgeler sitedeki değerlerle aynı çıktı (−1,4007 / 1,0013).

| | G3-W2 | G3-W3 |
|---|---:|---:|
| Karşılaştırma eşiği | 0,5792 | 0,5995 |
| Site, alt sınır | −1,4007 | −0,9291 |
| Site, üst sınır | 1,0013 | 1,9804 |

## Ortak eşikle karşılaştırma

Üç gerçek kaynağın ortalama yanlış alarmı %5. Reddit ve OpenFake'te eşik bir yarıda kondu, yanlış alarm diğer yarıda ölçüldü.

| Ölçü | G3-W2 | R3 pilotu | G3-W3 |
|---|---:|---:|---:|
| Qwen YZ yakalama (18 model) | %86,72 | %94,21 | **%95,44** |
| En zayıf üretken model (FLUX.2 Max) | %62,0 | %83,5 | **%86,0** |
| Reddit YZ yakalama | %89,87 | %89,10 | %90,05 |
| OpenFake YZ yakalama | %94,12 | %92,21 | %92,91 |
| GenImage YZ yakalama | %99,33 | %98,47 | %99,13 |
| Yanlış alarm: Qwen eşleri / Reddit / OpenFake | %4,83 / 3,95 / 7,30 | %2,80 / 4,65 / 7,77 | %2,33 / 5,18 / 8,54 |
| GenImage AUC | %99,97 | %99,93 | %99,97 |

Tam eğitim bütün yakalama ölçülerinde pilottan iyi; bu beklenti tuttu. Reddit ve OpenFake yanlış alarmı ise pilottan 0,5 ve 0,8 puan yüksek.

## Sitenin üç bölgeli kararıyla

Aynı kural uygulandığı için iki modelin Reddit gerçeklerindeki yanlış alarmı %3,02'dir.

| Görüntü grubu | G3-W2: YZ / kararsız / gerçek | G3-W3: YZ / kararsız / gerçek |
|---|---:|---:|
| Qwen YZ | %85,9 / 6,0 / 8,1 | **%93,5 / 4,1 / 2,4** |
| Reddit durağan YZ | %94,3 / 2,6 / 3,1 | %92,6 / 4,3 / 3,1 |
| OpenFake YZ | %91,7 / 5,9 / 2,4 | **%88,4 / 9,5 / 2,1** |
| GenImage YZ | %99,2 / 0,5 / 0,3 | %98,5 / 1,1 / 0,4 |
| OpenFake gerçek | %6,1 / 8,2 / 85,8 | %4,1 / 10,3 / 85,6 |
| Qwen eşleri (gerçek) | %3,9 / 4,3 / 91,8 | %1,4 / 2,8 / 95,7 |
| FODB telefon (90 gerçek) | %0 / 0 / 100 | %0 / 0 / 100 |

OpenFake'teki kayıp, kesin "YZ" cevabının "kararsız"a kaymasıdır; "gerçek" denen YZ oranı artmadı (%2,4 → %2,1).

## Beklentilerin doğrulamadaki durumu

| No | Beklenti | Doğrulamada |
|---|---|---:|
| 1 | Qwen yakalama en az +5 | +8,7 |
| 2 | Ortalama yanlış alarm en fazla +1 | 0,0 |
| 3 | FODB yanlış alarm en fazla %3 | %0 (90 fotoğraf) |
| 4 | Eski YZ yakalama kaybı en fazla 2 | −0,4 |
| 5 | GenImage AUC kaybı en fazla 0,5 | 0,0 |
| 6 | Görülmemiş üretken modeller | Testte ölçülecek |
| 7 | JPEG 50 / 384 piksel ek kaybı en fazla 1 | Ek kayıp 0,2 / −0,2 |
| 8 | Kararsız oranı en fazla +2 | Dokuz grubun ortalamasında +0,4; OpenFake YZ'de +3,6 |

Eski takvimdeki +10 puan hedefi doğrulamada da tutmadı.

**Sınır:** Tarif bu doğrulama kümesinde seçildi, bu yüzden sayılar bir miktar iyimserdir. Asıl karşılaştırma W3-J'dedir.

## Yeniden üretim

```powershell
python experiments/g3w3/w3i_extract.py --repo . --project "D:/Bitirme Projesi"
python experiments/g3w3/w3i_train.py train
python experiments/g3w3/w3i_train.py validate
```
