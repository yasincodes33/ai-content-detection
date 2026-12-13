# Realis · Yapay zekâ ile üretilmiş görüntülerin tespiti

**Bir görüntü dedektörü, eğitimde karşılaşmadığı bir üretim aracıyla veya internette yeniden paylaşılmış bir fotoğrafla karşılaştığında ne kadar başarılı olur?** Bu depo, 2026–2027 bitirme projesinin görüntü aşamasında bu soruyu inceleyen deneyleri ve yerel çalışan Realis uygulamasını içerir.

Realis, fotoğrafın piksellerinden bir tahmin üretir ve varsa dosyanın üretim kaydını ayrıca okur. Kullanıcı **gerçek**, **kararsız** ve **yapay zekâ** kararlarından birini görür. Bir görüntünün kaynağı hakkında kesin hüküm vermek için bu tahmin tek başına yeterli değildir.

**Kapsam** — Görüntü ve video tespiti projesinin bu sürümü tek görüntü inceler. Deneylerde videolardan alınan kareler de vardır. Uygulama video dosyası veya kareler arası hareket analizi yapmaz.

## Nereden başlamalı?

| Amacım | İlk bakacağım yer |
|---|---|
| Realis'i bilgisayarımda çalıştırmak | [Kurulum ve model dosyaları](docs/setup.md) |
| Bir fotoğrafın nasıl değerlendirildiğini anlamak | [G3-W2 model kartı](docs/model_card_g3w2.md) |
| Deneylerin hangi soruları cevapladığını görmek | [Deney rehberi](docs/experiments.md) |
| Sonuçları dosyalardan kontrol etmek veya yeniden üretmek | [Yeniden üretim rehberi](docs/reproduction.md) |
| GenImage havuzunun nasıl hazırlandığını incelemek | [Veri kartı](docs/data_card.md) |
| Uygulamayı kendi yazılımımdan çağırmak | [Realis ve API](realis/README.md) · [OpenAPI](realis/openapi.json) |
| Kod değişikliğinden sonra sistemi sınamak | [Test rehberi](docs/testing.md) |

## Realis'i çalıştırma

**İlk kurulumda** [kurulum rehberini](docs/setup.md) izleyin. Git kopyası DINOv3 ağırlıklarını ve eğitilmiş `params_g3w2.npz` dosyasını içermez. İki dosya grubuna da erişim gerekir. Yalnız sonuç tablolarını okumak için model kurmanız gerekmez.

**Kurulu Windows ortamında** depo kökünde PowerShell açın.

```powershell
.\realis\.venv\Scripts\python.exe -B scripts\check_setup.py --smoke
.\realis\Realis.bat
```

İlk komut ağırlıkların bütünlüğünü kontrol eder ve CPU üzerinde deneme kartı üretir. İkinci komut uygulamayı açar. Model yüklenirken sayfa görüntülenebilir. Analiz için modelin hazır olmasını bekleyin.

Tekli veya toplu incelemede JPEG, PNG, WebP ve HEIC dosyaları kullanılabilir. Uygulama yüklenen görüntüyü yerel bellekte işler. Arayüz Türkçe ve İngilizce sunulur. Örnek görseller için GenImage gerekir, kendi fotoğraflarınızı incelemek için gerekmez.

## Bir fotoğrafın izlediği yol

```mermaid
flowchart TD
    A["Görüntü dosyası"] --> B["Biçim ve boyut denetimi"]
    B --> C["Yön düzeltme ve merkezden 256 × 256 kırpma"]
    C --> D["DINOv3-L/16 · 3.072 özellik"]
    D --> E["Beş sinir ağının ortalama skoru"]
    E --> F["İki eşik ve model kararı"]
    B --> G["C2PA ve diğer dosya etiketleri"]
    F --> H["Sonuç kartı"]
    G --> H
```

Kartta model tahminiyle dosya kaydı farklı olabilir. Örneğin model gerçek yönünde karar verse bile desteklenen bir yapay zekâ üretim veya düzenleme etiketi ana kararı değiştirebilir. İmzasız bilgiler sonradan eklenebilir. [Örnek kararlar ve güven sınırları](docs/model_card_g3w2.md) bu ayrımı açıklar.

## Öne çıkan bulgu

G3-W2, GenImage'ın resmî testinde gerçek ve yapay zekâ görüntülerini çok iyi ayırdı. İnternetten toplanan WildAIGC görüntülerinde ayrım daha zordu. Aşağıdaki oranlar yalnız piksel modeline aittir. Dosya etiketi bu ölçümlere dahil edilmedi.

| Değerlendirme | Gerçek / YZ sayısı | AUC | Gerçeklere yanlış YZ kararı | YZ görüntülerini yakalama |
|---|---:|---:|---:|---:|
| GenImage resmî test | 50.000 / 49.989 | %99,97 | %0,55 | %99,22 |
| DOCCI / OpenFake durağan YZ | 1.179 / 3.024 | %97,15 | %2,88 | %81,78 |
| Frontier özgün dosyalar | 486 / 261 | %93,11 | %3,09 | %71,26 |
| WildAIGC | 638 / 600 | %79,35 | %13,95 | %57,83 |

**AUC** rastgele seçilmiş bir YZ görüntüsüne gerçek bir fotoğraftan daha yüksek skor verme başarısını ölçer. Son iki sütun, uygulamanın sabit eşiklerinde kaç görüntüye YZ dediğini gösterir. Örneğin WildAIGC'deki 600 YZ görüntüsünün 347'si yakalandı, 83'ünde model kararsız kaldı ve 170'i gerçek olarak sınıflandırıldı.

[Ham sonuçlar](results/g3w/exam_results.csv) · [Üç kararın ayrı değerlendirilmesi](docs/model_card_g3w2.md) · [Deneyleri karşılaştırma](docs/experiments.md)

## Depo düzeni

| Konum | İçerik |
|---|---|
| [configs](configs/) | Varsayılan yollar ve eğitim, geliştirme, sınav listeleri |
| [notebooks](notebooks/) | Veri hazırlama, G1–G8 araştırmaları ve önceki kart deneyleri |
| [src/data](src/data/) ve [src/features](src/features/) | Veri denetimi, dönüşümler ve özellik çıkarımı |
| [src/models](src/models/) ve [src/eval](src/eval/) | Sınıflandırıcılar, eğitim ve değerlendirme |
| [experiments](experiments/) | Veri artırma, G3-W, G3-W2, G4-W ve etiket deneyleri |
| [src/app](src/app/) ve [src/explain](src/explain/) | Model çağrısı, dosya kaydı, eşikler ve kart metinleri |
| [realis](realis/) | Web sayfası, API, görüntü okuma, sunucu ve uygulama testleri |
| [results](results/) | Seçilen sonuç tabloları, grafikler, eşikler ve deney ayarları |
| [tests](tests/) ve [iş akışları](.github/workflows/) | Otomatik testler ve sürekli entegrasyon |

Kodda fonksiyon, değişken, dosya ve sütun adları İngilizce yazılır. Kod yorumları, açıklamalar ve terminal mesajları Türkçedir. [İsimlendirme denetimi](tests/test_naming.py) bu kuralların bir bölümünü otomatik kontrol eder.

## Veri ve kullanım sınırları

Bu çalışma akademik amaçlıdır. Ham veri setleri, kişisel fotoğraflar ve büyük özellik matrisleri depoda dağıtılmaz. Veri kartında GenImage için CC BY-NC-SA 4.0 kaydı bulunur. Diğer veri kaynaklarının ve model ağırlıklarının kullanım koşulları ayrı değerlendirilmelidir.

**Bir kişiyi suçlamak, bir eseri reddetmek veya bir fotoğrafın gerçekliğini onaylamak için tek başına Realis sonucuna dayanmayın.** Özellikle yeni üretim araçlarında düşük bir puan, fotoğrafın gerçek olduğunu kanıtlamaz.
