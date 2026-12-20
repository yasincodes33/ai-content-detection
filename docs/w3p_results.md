# W3-P — Sitenin görüntü okuyucusu: sonuçlar

**20 Aralık 2026.** Protokol: [w3p_protocol.md](w3p_protocol.md). Aynı 4.809 geliştirme görüntüsü sitenin ve analiz ortamının okuyucusuyla açıldı, ikisi de G3-W3 ile puanlandı. Sınav görüntüsü kullanılmadı; model, sınırlar ve site değişmedi.

## Kısa cevap

**Okuyucu farkı sonuçları önemli ölçüde etkilemiyor.** 4.809 görüntünün 24'ünde (%0,50; %95 aralık %0,34–0,74) sitenin cevabı değişti. "Gerçek" ile "yapay zekâ" arasında doğrudan geçiş hiç yok; değişimlerin hepsi "kararsız" bölgesine giriş ya da oradan çıkış.

## Gruplara göre

| Grup | Görüntü | Değişen cevap | "Yapay zekâ" oranı, analiz → site |
|---|---:|---:|---:|
| Reddit gerçek | 1.390 | 6 | %3,0 → %3,0 |
| Reddit durağan YZ | 576 | 0 | %92,7 → %92,7 |
| Reddit video karesi | 529 | 5 | %77,9 → %78,6 |
| OpenFake gerçek | 561 | 10 | %4,3 → %4,5 |
| OpenFake YZ | 583 | 2 | %87,7 → %87,8 |
| FODB telefon | 90 | 0 | %0 → %0 |
| Qwen gerçek eşleri | 540 | 1 | %2,0 → %2,2 |
| Qwen YZ | 540 | 0 | %91,7 → %91,7 |

## Skor farkı nereden geliyor?

| Dosya biçimi | Görüntü | Pikseli birebir aynı | Ortanca skor farkı | En büyük skor farkı |
|---|---:|---:|---:|---:|
| JPEG | 4.116 | %7,8 | 0,065 | 3,37 |
| PNG | 678 | %100 | 0 | 0 |
| WebP | 15 | %100 | 0 | 0 |

- **Fark yalnız JPEG'lerde var.** PNG ve WebP'de pikseller aynı çıktı; küçültme adımı fark yaratmıyor.
- **Çoğu fark çok küçük:** Görüntülerin %99'unda 0,95 puanın altında. Kararsız bölgenin genişliği 2,91 puan.
- **En büyük fark (3,37) kararı değiştirmedi:** Analizde −9,98, sitede −6,62 alan bir gerçek fotoğraf; ikisinde de "gerçek". S2'de görülen 0,61 bu yüzden genel bir üst sınır değildir.
- **Küçük bir yön var:** Site ortalama 0,07 puan daha yüksek veriyor. Değişen 24 cevabın 21'i "yapay zekâ" yönünde. Etkisi küçük: hiçbir grupta "yapay zekâ" oranı 0,76 puandan fazla artmadı.

## Beklentiler

| No | Beklenti | Sonuç |
|---|---|---|
| 1 | Değişen karar en fazla %2 | Tuttu: %0,50 |
| 2 | "Gerçek" ile "yapay zekâ" arasında doğrudan geçiş yok | Tuttu: 0 |
| 3 | Her grupta "yapay zekâ" oranı en fazla 1 puan kayar | Tuttu: en çok 0,76 |
| 4 | PNG'de pikseller birebir aynı | Tuttu: 678 / 678 |

3. beklentinin gerekçesi ("fark tek yönlü değil") ise doğru çıkmadı; yukarıdaki küçük yön var.

## Sınırlar

- Site kabul etmediği için 2 gerçek fotoğraf ölçüm dışında kaldı (20 MB üstü).
- HEIC dosyaları ölçülmedi.
- Ölçüm geliştirme kümelerinde yapıldı. Sınav kümelerinden yalnız S2 ve kendi 60 fotoğraf (S1) iki okuyucuyla karşılaştırıldı.
- **Düzeltme (20 Aralık):** Farkın daha önce yalnız S2'de ölçüldüğü söylenmişti; bu eksikti. 10 Aralık'ta, o günkü G3 modeliyle 791 seçim görüntüsü (değişen karar yok) ve kendi 60 fotoğraf (bir kararsız sonuç "yapay zekâ" oldu) da ölçülmüştü.

## Yeniden üretim

```powershell
realis/.venv/Scripts/python.exe experiments/g3w3/w3p_reader_gap.py read site
python experiments/g3w3/w3p_reader_gap.py read analysis
python experiments/g3w3/w3p_reader_gap.py score
```

Çıktılar: `results/g3w3/w3p/` (`w3p_images.csv.gz`, `w3p_groups.csv`, `w3p_run.json`).
