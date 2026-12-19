# W3-I / W3-J — Beklentiler ve karar yöntemi

**Yazıldığı tarih:** 19 Aralık 2026, tam eğitimden ve kilitli test açılmadan önce.

Takvimdeki kabul ölçütlerinin (18 Aralık) yerini bu belge alır. Aşağıdaki maddeler **kabul şartı değil, beklentidir**. Siteye G3-W3'ün mü G3-W2'nin mi konacağına bütün sonuçlar birlikte incelenerek karar verilir.

## Değişmeyecek kurallar

1. Beklentiler test açıldıktan sonra değiştirilmez. Tutmayanlar da raporlanır.
2. Test bir kez açılır. Sonuca bakılarak model, ağırlık veya eşik değiştirilmez.
3. G3-W2 ve G3-W3 aynı görüntülerde, aynı eşik yöntemiyle karşılaştırılır.
4. Karar, gerekçesi ve bilinen kayıplarıyla birlikte yazılır.

## Eğitim tarifi

DINOv3 L18+L23+L24 ortalamaları, 256 nöronlu sinir ağı, beş tohum. M2 eşleme, D1 biçim, A2 artırma. Kaynak payları R3: GenImage %32,5, eski ek kaynaklar %32,5, Qwen %35. Her kaynakta gerçek ve YZ payı eşittir.

## Eşik yöntemi

Karşılaştırma eşiği, üç gerçek geliştirme kaynağına eşit pay verir: Qwen kalibrasyon eşleri, Reddit ve OpenFake. Üçünün ortalama yanlış alarmı %5 olacak şekilde konur ve teste değiştirilmeden taşınır. Önceki aşamalarda eşik yalnız Qwen eşlerine göre konmuştu; R3'ün Reddit yanlış alarmı bu yüzden %8,9'a çıkmıştı (G3-W2 %5,8).

Sitenin üç bölgeli kararı için G3-W2'deki kural aynen uygulanır ve ayrı raporlanır.

## Beklentiler (G3-W2'ye göre)

| No | Ölçü | Beklenti | Doğrulamadaki R3 pilotu |
|---|---|---|---:|
| 1 | Qwen testinde 18 modelin ortalama YZ yakalaması | En az +5 puan | +7,5 |
| 2 | Gerçek kaynakların ortalama yanlış alarmı | En fazla +1 puan | −0,3 |
| 3 | FODB telefon fotoğraflarında yanlış alarm | En fazla %3 | %0 (90 fotoğraf) |
| 4 | Eski kaynaklarda ortalama YZ yakalama | Kayıp en fazla 2 puan | −1,2 |
| 5 | GenImage resmî test AUC | Kayıp en fazla 0,5 puan | −0,04 |
| 6 | Eğitimde olmayan üretken modeller (Frontier: Krea, Luma, MAI, Recraft, Grok) | G3-W2'den düşük değil | Ölçülmedi |
| 7 | JPEG 50 ve 384 piksele küçültmede dengeli doğruluk kaybı | G3-W2'nin kaybını en fazla 1 puan aşar | Ölçülmedi (bu eşikle) |
| 8 | Sitedeki kararsız oranı | En fazla +2 puan | Ölçülmedi |

İlk dört madde kararda en çok ağırlık taşır: Yeniyi yakala, gerçeği suçlama, eskiyi unutma.

**Yalnız raporlanır:** Takvimdeki eski +10 puan hedefinin tutup tutmadığı, S2 (sonuçları daha önce görüldü), en zayıf üretken model ve kalibrasyon.

**Açıklama:** +5 beklentisi, doğrulama sonuçları görüldükten sonra fakat testten önce yazıldı. Eski +10 hedefi, G3-W2'nin doğrulamada %88,6 yakaladığı bilinmeden konmuştu; tutması için kaçırılan görüntülerin %87'sinin düzelmesi gerekirdi.

## Ek deneme: Gerçek fotoğrafların ağırlığı

Soru: Gerçeklerin eğitim ağırlığı artırılırsa yanlış alarm düşer mi? Beş kol, üçer tohum, yukarıdaki eşik yöntemi. Reddit ve OpenFake gerçekleri iki yarıya bölündü; eşik bir yarıda kondu, yanlış alarm diğerinde ölçüldü.

| Kol | Qwen yakalama | Reddit yakalama | OpenFake yakalama | Reddit yanlış alarm | OpenFake yanlış alarm | Qwen eşlerinde yanlış alarm |
|---|---:|---:|---:|---:|---:|---:|
| G3-W2 | %86,72 | %89,87 | %94,12 | %3,95 | %7,30 | %4,83 |
| R3 (gerçek %50) | %94,21 | %89,10 | %92,21 | %4,65 | %7,77 | %2,80 |
| Gerçek %60 | %94,19 | %88,98 | %92,56 | %4,70 | %7,89 | %2,84 |
| Gerçek %70 | %94,31 | %88,80 | %92,19 | %4,51 | %7,95 | %2,80 |
| Gerçek %50, eski ek gerçekler önde | %94,23 | %89,24 | %92,01 | %4,27 | %7,30 | %3,64 |
| Gerçek %60, eski ek gerçekler önde | %93,94 | %88,97 | %91,55 | %4,17 | %7,24 | %3,30 |

Hiçbir kolun Qwen yakalamasında R3'ten farkı belirgin değil (istem bazlı %95 aralıkların hepsi sıfırı içeriyor). Sınıf ağırlığı bütün skorları birlikte kaydırır; eşik sonradan konduğu için sonuç değişmez. Kaynak ağırlığı yanlış alarmı azaltmaz, kaynaklar arasında taşır. **R3 korunur.**

```powershell
python experiments/g3w3/real_weight_pilot.py --repo .
```

Çıktılar: `results/g3w3/w3i_prep/real_weight_metrics.csv` ve `real_weight_summary.csv`.

## Ek deneme: Üretici ailesini eğitimden çıkarma

Sonuçlardan önce yazıldı (19 Aralık 2026).

**Soru:** Model, eğitimde hiç görmediği bir şirketin üretken modellerini yakalayabilir mi? Yeni Qwen verisi buna yardım eder mi?

Qwen'deki sekiz aile sırayla çıkarılır: OpenAI, Google, ByteDance, Alibaba, Black Forest Labs, Zhipu, Kuaishou, Tencent. Aile hem Qwen'den (gerçek eşleriyle) hem de adı bilinen eski kaynaklardan (OpenFake, GPTtrace, Reddit'in nanobananasfw bölümü) çıkarılır. Her kol üç tohumla eğitilir, aile yalnız seçim bölümünde ölçülür.

| Kol | Eğitim |
|---|---|
| `without_qwen` | Aile yok, Qwen verisi hiç yok; GenImage %50, eski ek kaynaklar %50 |
| `family_out` | Aile yok, Qwen'in kalan aileleri var; paylar R3 |
| `r3` | Bütün aileler var (üst referans) |
| `g3w2` | Sitedeki model; bazı aileleri eski kaynaklarda gördü |

**Beklentiler:**
1. `family_out` aile ortalamasında `without_qwen`'den yüksek olur ve %95 aralığın alt ucu sıfırın üstünde kalır.
2. `family_out` aile ortalamasında `r3`'ten düşük olur; kayıp en fazla 5 puan.
3. `family_out` aile ortalamasında `g3w2`'den düşük olmaz.

**Sınır:** Reddit'teki 2.391 YZ görüntüsünün hangi modelle üretildiği bilinmiyor. Çıkarılan ailenin örnekleri orada kalmış olabilir. Bu belirsizlik bütün kollarda aynıdır.

### Sonuç

Üç tohum ortalaması, üç kaynaklı %5 eşiği, Qwen seçim bölümü. Aile ortalaması sekiz aileye eşit ağırlık verir.

| Çıkarılan aile | Eski kaynaktan / Qwen'den çıkan YZ | G3-W2 | `without_qwen` | `family_out` | `r3` |
|---|---:|---:|---:|---:|---:|
| OpenAI | 1.442 / 600 | %92,7 | %92,6 | %96,2 | %97,0 |
| Google | 2.219 / 800 | %83,8 | %80,4 | %90,5 | %93,1 |
| ByteDance | 15 / 600 | %80,7 | %81,1 | %90,6 | %93,2 |
| Alibaba | 261 / 600 | %91,7 | %91,0 | %95,0 | %95,9 |
| Black Forest Labs | 2.064 / 400 | %71,5 | %70,5 | %82,8 | %87,0 |
| Zhipu | 0 / 200 | %94,0 | %92,7 | %96,7 | %96,7 |
| Kuaishou | 8 / 200 | %94,0 | %93,0 | %95,0 | %94,3 |
| Tencent | 0 / 200 | %100,0 | %100,0 | %100,0 | %100,0 |
| **Ortalama** | | **%88,5** | **%87,7** | **%93,4** | **%94,7** |

| Fark | Puan | %95 aralık (istem bazlı, 2.000 tekrar) | Beklenti |
|---|---:|---:|---|
| `family_out` − `without_qwen` | +5,69 | +4,28 ile +7,20 | Tuttu |
| `family_out` − `r3` | −1,30 | −1,82 ile −0,75 | Tuttu (sınır −5) |
| `family_out` − `g3w2` | +4,82 | +3,48 ile +6,31 | Tuttu |

Yeni verinin kazancının yaklaşık %81'i (5,69 / 6,99) aile eğitimde hiç yokken de korunuyor. En zayıf aile yine FLUX (%82,8).

**Yorum sınırı:** Aile yeni, fakat görüntüler aynı veri setinden (Qwen-Image-Bench) geliyor: aynı boyut, aynı hazırlık, aynı gerçek fotoğraf havuzu. Kazancın bir kısmı bu ortak özelliklerden gelebilir. Başka bir veri setindeki görülmemiş modeller (Frontier) W3-J'de ayrıca sınanır. Aralıklar yalnız istem değişkenliğini kapsar; eşik sabit tutulmuştur.

```powershell
python experiments/g3w3/family_out_pilot.py --repo .
```

Çıktılar: `results/g3w3/w3i_prep/family_out_metrics.csv`, `family_out_bootstrap.csv`, `family_out_removed.csv`.

## W3-I tam eğitim: önceden yazılanlar

Eğitimden önce yazıldı (19 Aralık 2026). Tarif yukarıdaki gibidir; pilotla farkı yalnız veri miktarı ve ağ sayısıdır.

| | Pilot (R3) | Tam eğitim (G3-W3) |
|---|---:|---:|
| GenImage görüntüsü | 64.000 | 256.000 |
| Eski ek kaynak görüntüsü | 20.317 | 20.317 |
| Qwen ve gerçek eşleri | 7.200 (200 istem) | 21.600 (600 istem) |
| Ağ sayısı | 1 (üç ayrı tohum) | 5 (ortalama) |

**Beklenti:** Doğrulamada Qwen yakalaması ve eski kaynaklardaki YZ yakalaması R3 pilotundan düşük olmaz. Olursa tarif yine değiştirilmez, fark raporlanır. Eşikler yalnız geliştirme verisinde konur ve model dosyasının özetiyle birlikte dondurulur.
