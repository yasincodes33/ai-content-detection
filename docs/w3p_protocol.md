# W3-P — Sitenin görüntü okuyucusu kararları değiştiriyor mu?

**20 Aralık 2026.** Bu metin ölçümden önce yazıldı. Betik, dosyanın o anki özetini `results/g3w3/w3p/w3p_run.json` içine kaydeder.

## Neden?

Model ve site sınırları analiz ortamında açılan görüntülerle kuruldu. Site ise başka kütüphane sürümleri kullanıyor:

| | Analiz ortamı | Site |
|---|---|---|
| Pillow | 10.4.0 | 13.0.0 |
| JPEG okuyucu | libjpeg 9 | libjpeg-turbo |
| WebP okuyucu | 1.3.2 | 1.6.0 |

Aynı JPEG dosyası iki ortamda biraz farklı piksellere açılıyor. Etkisi şimdiye kadar yalnız S2'nin 118 görüntüsünde ölçüldü: G3-W2'de en büyük skor farkı 0,61, değişen karar 0. G3-W3 için bu ölçüm yok.

**Model, sınırlar ve site bu sonuca göre kendiliğinden değişmez.** Sınav kümelerine bakılmaz.

## Yöntem

Aynı dosyalar aynı kodla iki ortamda açılır, EXIF yönüne göre düzeltilir ve 256 × 256'ya indirilir. İki piksel kümesi tek ortamda, aynı modelle (G3-W3) puanlanır. Böylece fark yalnız okuma ve küçültmeden gelir. Site ortamında ayrıca bu okumanın sitenin kendi koduyla (`realis/photo.py`) birebir aynı olduğu denetlenir; aynı değilse durulur.

Yalnız geliştirme görüntüleri kullanılır. Kısa kenarı 128 pikselden küçük olanlar, site kabul etmediği için çıkarılır.

| Grup | Görüntü |
|---|---|
| Reddit geliştirme | Bütün gerçekler, durağan YZ ve video kareleri |
| OpenFake geliştirme | Bütün gerçekler ve YZ, özgün dosya |
| FODB geliştirme | 90 özgün telefon fotoğrafı |
| Qwen seçim bölümü | 30 istem × 18 model YZ (özgün dosya) ve gerçek eşleri |

**Ölçüler:** Sitenin üç cevabından (gerçek / kararsız / yapay zekâ) kaçı değişiyor; "gerçek" ile "yapay zekâ" arasında doğrudan geçiş var mı; her grupta "yapay zekâ" oranı ne kadar kayıyor; skor farkının dağılımı. JPEG ve JPEG olmayan dosyalar ayrı verilir: JPEG olmayanlar, farkın JPEG okuyucusundan gelip gelmediğini gösteren denetimdir.

**Ek (skorlardan önce):** İlk okumada 20 MB sınırını aşan bir dosya çıktı ve okuma durdu. Sitenin kabul etmediği dosyalar ölçümden çıkarılır, sayıları ve nedenleri kaydedilir.

## Okuma kuralı

Değişen karar oranı en fazla %2 **ve** her grupta "yapay zekâ" oranındaki kayma en fazla 1 puan ise "Okuyucu farkı sonuçları önemli ölçüde etkilemiyor" denir. Değilse etki raporlanır ve ne yapılacağı (örneğin sitenin okuyucusunu eşitlemek) kullanıcıyla ayrıca kararlaştırılır.

## Beklentiler

| No | Beklenti | Neden? |
|---|---|---|
| 1 | Değişen karar en fazla %2 | S2'de 118'de 0; sınıra yakın görüntü az |
| 2 | "Gerçek" ile "yapay zekâ" arasında doğrudan geçiş yok | Arada yaklaşık 2,9 puanlık kararsız bölge var |
| 3 | Her grupta "yapay zekâ" oranı en fazla 1 puan kayar | Fark rastgele, tek yönlü değil |
| 4 | PNG dosyalarında pikseller birebir aynı | PNG kayıpsızdır; küçültme yöntemi değişmedi |
