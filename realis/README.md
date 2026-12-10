# Realis

Bir fotoğrafın gerçek mi, yapay zekâ ürünü mü olduğunu tahmin eden web sitesi. Açmak için `Realis.bat` dosyasına çift
tıklanır; site kendi penceresinde açılır, siyah pencere kapatılınca kapanır.

## Kurulum (bir kez)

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
│   ├── sunucu.py         Siteyi başlatır ve penceresini açar
│   ├── api.py            REST API: fotoğrafı alır, modele verir, sonucu geri yollar
│   ├── openapi.json      API'nin belgesi
│   ├── guvenlik.py       Güvenlik kuralları: izinler, yasaklar, analiz sırası
│   ├── fotograf.py       Yüklenen dosyayı denetler ve okur (biçim, boyut, yön)
│   ├── ornekler.json     Ana sayfadaki üç örnek resmin listesi
│   ├── requirements.txt  Sitenin paketleri
│   ├── test_realis.py    Sitenin otomatik testleri
│   └── sayfa/            Tarayıcıda görünen kısım
│       ├── index.html    Sayfanın iskeleti
│       ├── site.css      Görünüm: renkler, yazılar, animasyon
│       ├── site.js       Davranış: yükleme, dil ve tema, sonucu gösterme ve indirme
│       ├── tema.js       Seçilmiş temayı sayfa çizilmeden uygular
│       ├── metin.json    Türkçe ve İngilizce bütün sayfa yazıları
│       └── logo.svg, simge-*.png, manifest.webmanifest   Logo ve uygulama simgesi
│
└── src/                  MODEL: sitenin arkasında çalışan kısım (sitenin kullandıkları)
    ├── features/         Fotoğrafı DINOv3 ile sayılara çevirir
    ├── app/analyze.py    Sayılardan puanı hesaplar
    └── explain/          Kararı verir (card.py) ve cümlelere çevirir (anlatim.py)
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
| `GET /api/v1/score-distribution` | Puan grafiğinin verisi |

Hiçbir fotoğraf ya da sonuç saklanmadığı için "sonucu sonra getir" ya da "sil" adresi yoktur. Hatalar RFC 9457
biçimindedir: `{"title", "status", "code"}`.

## Güvenlik

- **Yalnız bu bilgisayar:** Sunucu 127.0.0.1'i dinler; başka adla ya da başka bir siteden gelen istek 403 alır.
- **Fotoğraf saklanmaz:** Yalnız bellekte açılır; diske yazılmaz, internete gönderilmez. Çerez, üyelik ve veritabanı yok.
- **Dosya denetimi:** En çok 20 MB ve 120 milyon piksel; yalnız JPEG, PNG, WebP ve HEIC okuyucuları açık.
- **Analiz sırası:** Aynı anda tek fotoğraf açılır, en çok altı istek bekler; fazlası 429 alır. 12 adet 100 megapiksellik
  resimle bellek en çok 2,4 GB (sıradan önce 9,5 GB).
- **Tarayıcı kuralları:** CSP yalnız sitenin kendi dosyalarına izin verir; satır içi kod ve stil yasak. Kamera, mikrofon ve
  konum kapalı; site başka bir sayfaya gömülemez.
- **Paketler:** `guvenlik.yml` her pazartesi sitenin paketlerinde bilinen açık arar (pip-audit). PyTorch taramaya girmez: Site
  dışarıdan model dosyası açmaz.

## Bir fotoğraf yüklenince

1. `site.js` fotoğrafı API'ye yollar ve tarama animasyonunu başlatır; `api.py` isteği sıraya alır.
2. `fotograf.py` dosyayı açar; bozuk, çok büyük ya da desteklenmeyen dosyayı geri çevirir, yan duran fotoğrafı düzeltir.
3. `src/features/` fotoğrafı küçültür ve DINOv3 ile 3.072 sayıya çevirir.
4. `src/app/analyze.py` bu sayılardan iki modelin puanını hesaplar.
5. `src/explain/card.py` puana göre kararı verir: gerçek, kararsız ya da yapay zekâ.
6. `src/explain/anlatim.py` kararı Türkçe ve İngilizce cümlelere çevirir.
7. `site.js` sonucu ekranda gösterir.

## Kullanılan teknolojiler

| Katman | Teknoloji | Görevi |
|---|---|---|
| Sayfa | HTML, CSS, JavaScript | Görünüm ve davranış; hazır arayüz kütüphanesi kullanılmadı |
| Sunucu | Python 3.12, Flask, waitress | REST API; sayfa ile model arasındaki bağlantı |
| Fotoğraf okuma | Pillow, pillow-heif | JPG, PNG, WebP ve iPhone'un HEIC biçimi |
| Model | PyTorch, Hugging Face Transformers, DINOv3-L/16 | Fotoğrafı sayılara çevirir |
| Karar | Lojistik regresyon (scikit-learn ile eğitildi), NumPy | Sayılardan puanı hesaplar |
| Test | pytest, GitHub Actions, pip-audit | Kodun bozulup bozulmadığını ve paketlerde açık olup olmadığını denetler |

Veritabanı ve bulut hizmeti yok; site internet olmadan çalışır. Fotoğraf yalnız bellekte işlenir, diske yazılmaz.
