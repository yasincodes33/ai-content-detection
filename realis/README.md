# Realis

Bir fotoğrafın gerçek mi, yapay zekâ ürünü mü olduğunu tahmin eden web sitesi. Açmak için `Realis.bat` dosyasına çift
tıklanır; site kendi penceresinde açılır, siyah pencere kapatılınca kapanır.

## Kurulum (bir kez)

Yeni bilgisayar için [kurulum rehberini](../docs/setup.md) izleyin. DINOv3 ve G3-W3 ağırlıkları Git dışında tutulur. Aşağıdaki adımlar mevcut Anaconda düzeni içindir.

Sitenin paketleri kendi ortamındadır (`realis/.venv`); modelin eğitildiği ortama dokunulmaz. PyTorch ve Transformers o
ortamdan okunur. Repo kökünde:

```powershell
& "$env:USERPROFILE\anaconda3\python.exe" -m venv --system-site-packages realis\.venv
realis\.venv\Scripts\python.exe -m pip install -r realis\requirements.txt
```

Testler: `realis\.venv\Scripts\python.exe -m pytest tests realis`

## Klasör yapısı

```
ai-content-detection/
├── realis/               SİTE: kullanıcının gördüğü ve kullandığı her şey
│   ├── Realis.bat        Siteyi açan dosya (çift tıklanır)
│   ├── server.py         Siteyi başlatır ve penceresini açar
│   ├── api.py            REST API: fotoğrafı alır, modele verir, sonucu geri yollar
│   ├── openapi.json      API'nin belgesi
│   ├── security.py       Güvenlik kuralları: izinler, yasaklar, analiz sırası
│   ├── photo.py          Yüklenen dosyayı denetler ve okur (biçim, boyut, yön)
│   ├── samples.json      Ana sayfadaki üç örnek resmin listesi
│   ├── requirements.txt  Sitenin paketleri
│   ├── test_realis.py    Sitenin otomatik testleri
│   └── page/             Tarayıcıda görünen kısım
│       ├── index.html    Sayfanın iskeleti
│       ├── site.css      Görünüm: renkler, yazılar, animasyon
│       ├── site.js       Davranış: yükleme, dil ve tema, sonucu gösterme ve indirme
│       ├── theme.js      Seçilmiş temayı sayfa çizilmeden uygular
│       ├── text.json     Türkçe ve İngilizce bütün sayfa yazıları
│       └── logo.svg, icon-*.png, manifest.webmanifest   Logo ve uygulama simgesi
│
└── src/                  MODEL: sitenin arkasında çalışan kısım (sitenin kullandıkları)
    ├── features/         Fotoğrafı DINOv3 ile sayılara çevirir
    ├── app/analyze.py    Sayılardan puanı hesaplar
    └── explain/          Kararı verir (card.py), dosyadaki kaynak kaydını okur (provenance.py) ve cümlelere çevirir
                          (wording.py)
```

Site modeli kullanır, model siteyi bilmez: `realis/` silinse de model çalışmaya devam eder.

## REST API

Adres ve fiil ne yapılacağını söyler; sonuç JSON olarak döner. Ayrıntılı belge: `openapi.json`
(site açıkken `/api/v1/openapi.json`).

| İstek | Görevi |
|---|---|
| `GET /api/v1/health` | Model hazır mı? |
| `POST /api/v1/analyses` | Fotoğrafı inceler (gövde: dosyanın kendisi) |
| `POST /api/v1/previews` | HEIC için JPEG önizleme |
| `GET /api/v1/samples` | Örnek fotoğraflar |
| `GET /api/v1/samples/{id}/image` | Örneğin resmi |
| `POST /api/v1/samples/{id}/analyses` | Örneği inceler |

Hiçbir fotoğraf ya da sonuç saklanmadığı için "sonucu sonra getir" ya da "sil" adresi yoktur. Hatalar RFC 9457
biçimindedir: `{"title", "status", "code"}`.

### Yerel API örneği

Realis açıkken PowerShell üzerinden aşağıdaki örneği çalıştırabilirsiniz. Adres çubuğunda farklı bir port görüyorsanız `8765` yerine onu yazın. İlk istek modelin yüklenip yüklenmediğini sorgular. İkinci istek tek bir dosyanın baytlarını gönderir.

```powershell
$api = "http://127.0.0.1:8765/api/v1"
$health = Invoke-RestMethod -Uri "$api/health"
if (-not $health.ready) { throw "Model hazır değil. Sunucu penceresini kontrol edin." }

$photo = (Resolve-Path -LiteralPath ".\ornek.jpg").Path
$result = Invoke-RestMethod -Method Post -Uri "$api/analyses" -InFile $photo `
    -ContentType "application/octet-stream" -Headers @{ "X-Realis" = "1" }
$result.card | Select-Object model, score, p_ai, model_decision, decision, reason
$result.text.headline
```

`ornek.jpg` yerine kendi dosyanızın yolunu verin. `p_ai` değeri 0–1 aralığındadır. `model_decision` yalnız piksel tahminini, `decision` son kararı taşır. `reason` alanı `provenance` olduğunda dosya bilgisi ana kararı belirlemiştir. `boundary` iki eşik arasındaki bölgeyi, `model` ise doğrudan piksel kararını ifade eder. [Karar örnekleri](../docs/model_card_g3w2.md#model-ve-dosya-kaydı-çelişirse) ve [yanıt şeması](openapi.json) ayrıntıları gösterir.

## Güvenlik

- **Yalnız bu bilgisayar:** Sunucu 127.0.0.1'i dinler; başka adla ya da başka bir siteden gelen istek 403 alır.
- **Fotoğraf saklanmaz:** Yalnız bellekte açılır; diske yazılmaz, internete gönderilmez. Çerez, üyelik ve veritabanı yok.
- **Kaynak kaydı çevrimdışı okunur:** İnternetteki kayıt adresleri (remote manifest) ve sertifika iptal sorgusu (OCSP)
  kapalı; testi var. İmza ve görüntünün imzadan sonra değişmediği doğrulanır, sertifika bir güven listesine bakılmaz.
- **Dosya denetimi:** En çok 20 MB ve 120 milyon piksel; yalnız JPEG, PNG, WebP ve HEIC okuyucuları açık.
- **Analiz sırası:** Aynı anda tek fotoğraf açılır, en çok altı istek bekler; fazlası 429 alır. 12 adet 100 megapiksellik
  resimle bellek en çok 2,4 GB (sıradan önce 9,5 GB).
- **Tarayıcı kuralları:** CSP yalnız sitenin kendi dosyalarına izin verir; satır içi kod ve stil yasak. Kamera, mikrofon ve
  konum kapalı; site başka bir sayfaya gömülemez.
- **Paketler:** `security.yml` her pazartesi sitenin paketlerinde bilinen açık arar (pip-audit). PyTorch taramaya girmez: Site
  dışarıdan model dosyası açmaz.

## Bir fotoğraf yüklenince

1. `site.js` fotoğrafı API'ye yollar ve tarama animasyonunu başlatır; `api.py` isteği sıraya alır.
2. `photo.py` dosyayı açar; bozuk, çok büyük ya da desteklenmeyen dosyayı geri çevirir, yan duran fotoğrafı düzeltir.
3. `src/features/` kısa kenarı 256 piksele getirir, merkez kareyi alır ve DINOv3 ile 3.072 sayıya çevirir.
4. `src/app/analyze.py` bu sayılardan G3-W3'ün puanını hesaplar: Beş küçük sinir ağının ortalaması (dosyanın SHA256'sı
   denetlenir, değişmişse model yüklenmez).
5. `src/explain/card.py` puanı iki sınırla karşılaştırır (`results/g3w3/w3i/zones_g3w3.json`): Üst sınıra eşit veya daha yüksek puan yapay zekâ,
   alt sınıra eşit veya daha düşük puan gerçek, arası kararsız.
6. `src/explain/provenance.py` dosyanın içindeki kaynak kaydına (C2PA) ve meta veriye bakar: IPTC "yapay zekâ üretti"
   alanı, Çin'in zorunlu AIGC etiketi (GB 45438-2025), Stable Diffusion / ComfyUI / InvokeAI / Fooocus / SwarmUI notları,
   Midjourney'nin Job ID'si ve yazılım adı. Hangi aracın ne yazdığı dosyanın başındaki açıklamada. İmzalı ya da imzasız bir
   yapay zekâ üretim ya da düzenleme etiketi varsa karar "yapay zekâ" olur, modelin kendi kararı da kartta kalır. Kamera imzası ve diğer kayıtlar
   yalnız gösterilir. Etiket yoksa bu hiçbir şey söylemez: yeniden paylaşma ve ekran görüntüsü alma kaydı silebilir.
7. `src/explain/wording.py` kararı Türkçe ve İngilizce cümlelere çevirir.
8. `site.js` sonucu ekranda gösterir.

**Toplu inceleme:** Birden çok fotoğraf seçilir, bırakılır ya da yapıştırılırsa en çok 10'u alınır (`MAX_BATCH`, `site.js`).
Fotoğraflar API'ye yine tek tek ve sırayla gider; sunucu tarafında yeni bir uç nokta yok. Sonuçlar küçük resimli bir
listede görünür; birine tıklanınca yukarıdaki tek sonuç kartı açılır. Karar dosyadaki yapay zekâ etiketinden
geldiyse satırda iki sonuç yazar: "Etiket: Yapay zekâ · Kling" ve altında modelin kendi kararı ("Model: Gerçek"). Sunucunun sırası (aynı anda bir fotoğraf, en çok 6
bekleyen) değişmedi; sıra doluysa sayfa birkaç saniye bekleyip yeniden dener. Listenin üstündeki sayaçlar ("Tümü",
"Gerçek", "Kararsız", "Yapay zekâ") aynı zamanda süzgeçtir: Birine tıklanınca yalnız o sonuç görünür, yeniden
tıklanınca hepsi. "Başka fotoğraf dene" düğmesi başlığın yanında durur.

## Kullanılan teknolojiler

| Katman | Teknoloji | Görevi |
|---|---|---|
| Sayfa | HTML, CSS, JavaScript | Görünüm ve davranış; hazır arayüz kütüphanesi kullanılmadı |
| Sunucu | Python 3.12, Flask, waitress | REST API; sayfa ile model arasındaki bağlantı |
| Fotoğraf okuma | Pillow, pillow-heif | JPG, PNG, WebP ve iPhone'un HEIC biçimi |
| Kaynak kaydı | c2pa-python (C2PA) | Dosyadaki imzalı kaydı okur ve imzayı doğrular; internete bağlanmaz |
| Model | PyTorch, Hugging Face Transformers, DINOv3-L/16 | Fotoğrafı sayılara çevirir |
| Karar | G3-W3 (PyTorch, beş küçük sinir ağının ortalama skoru), NumPy | Sayılardan puanı hesaplar |
| Test | pytest, GitHub Actions, pip-audit | Kodun bozulup bozulmadığını ve paketlerde açık olup olmadığını denetler |

Veritabanı ve bulut hizmeti yok; site internet olmadan çalışır. Fotoğraf yalnız bellekte işlenir, diske yazılmaz.
