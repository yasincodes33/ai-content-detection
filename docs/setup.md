# Realis kurulumu ve model dosyaları

## Çalışan bilgisayarı kontrol etme

Depo kökünde PowerShell açın. Aşağıdaki denetim paket kurmaz, internet kullanmaz ve sunucu başlatmaz.

```powershell
realis\.venv\Scripts\python.exe -B scripts\check_setup.py --smoke
```

Hızlı denetim için `--smoke` seçeneğini kaldırın. Denetim paket sürümlerini karşılaştırır, G3-W3 ağırlığını eşik dosyasındaki SHA-256 ile doğrular ve DINOv3 dosyalarının özetlerini kontrol eder. `--smoke` ayrıca CPU üzerinde yapay bir gri görüntüden kart üretir. Bu işlem sınıflandırma başarısını ölçmez.

## İkinci bilgisayara taşıma

1. Depoyu alın. Klasör adı ve sürücü harfi değişebilir. Mevcut ortamı taşımayın.
2. Python 3.12 ile yeni bir ortam oluşturun. Aşağıdaki örnek Windows ve CPU içindir. Halihazırda çalışan bir ortamınız varsa o ortamda kurulum yapmayın.
3. Model dosyalarını aşağıdaki konumlara yerleştirin. Veriler başka diskteyse yerel yol ayarını yapın.
4. Denetimi çalıştırın. Başarılıysa `realis\Realis.bat` dosyasını açın.

```powershell
py -3.12 -m venv realis\.venv
realis\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
realis\.venv\Scripts\python.exe -m pip install -r requirements\realis.txt
realis\.venv\Scripts\python.exe -B scripts\check_setup.py --smoke
```

Çalışan referans ortamı Python 3.12.7, PyTorch 2.6.0+cu124 ve torchvision 0.21.0+cu124 kullanıyor. Aynı CUDA kurulumunu hedefliyorsanız CPU paketleri yerine uygun donanımda `https://download.pytorch.org/whl/cu124` dizinini kullanın.

`requirements/model.txt` ortak model paketlerini, `requirements/realis.txt` siteyi, `requirements/train.txt` G3-W2 ve G3-W3 deneylerinde kullanılan temel paketleri listeler. Eğitim ve site ayrı ortamlarda tutulur. Pillow sürümleri farklıdır. Bunlar doğrudan bağımlılıkların sürüm kayıtlarıdır. Tüm dolaylı bağımlılıklar ve geçmiş notebook ortamları kapsam dışındadır.

## Gerekli dosyalar

- **G3-W3** için özgün `params_g3w3.npz` dosyasını güvenilir proje yedeğinden `results/g3w3/w3i/` altına kopyalayın. Git içindeki `zones_g3w3.json` dosyasını aynı klasörde koruyun. Başka bir eğitim çalışmasının dosyalarıyla karıştırmayın. Tek başına Git kopyası bu ağırlığı içermez.
- **DINOv3** için `facebook/dinov3-vitl16-pretrain-lvd1689m` modelinin `ea8dc2863c51be0a264bab82070e3e8836b02d51` revizyonu kullanılır. Erişiminiz olan Hugging Face önbelleğini kullanın. Varsayılan konum deponun üstünde `modeller/hf_hub` klasörüdür. Aktarımda `models--facebook--dinov3-vitl16-pretrain-lvd1689m` klasörünü, varsa `blobs` ve `snapshots` bağlantılarını koruyarak taşıyın. İlgili revizyon klasöründe `config.json` ve `model.safetensors` okunabilmelidir. Realis otomatik indirme yapmaz.
- **Örnekler** için GenImage isteğe bağlıdır. Örnekler eksik olsa da kendi fotoğraflarınızı inceleyebilirsiniz. Eğitim veri setlerini, kişisel fotoğrafları ve özellik matrislerini site için kopyalamanız gerekmez.

## Yerel yollar

Mevcut dizilimde ek ayar gerekmez. Farklı bir düzen için `configs/paths.local.example.yaml` dosyasını `configs/paths.local.yaml` adıyla kopyalayın. Yalnız değişen alanları yazın. Örnek ayar:

```yaml
data_root: "E:/Veriler"
paths:
  hf_cache: "F:/Modeller/hf_hub"
  genimage_pool: "E:/Goruntuler/GenImage"
```

`data_root` depoya göre çözülür. Varsayılanı üst klasördür. Göreli veri yolları bu köke, `features` ve `results` ise depoya göre çözülür. Mutlak yollar doğrudan kullanılır. `HF_HUB_CACHE` ortam değişkeni varsa `hf_cache` ayarına göre önceliklidir. Bir ana klasörün altındaki özel yolları da taşıdıysanız `png_control` ve `tiny_genimage` gibi alanları ayrıca ayarlayın. Yerel dosya Git dışında kalır. Ayarları değiştirdikten sonra çalışan uygulamayı veya notebook çekirdeğini yeniden başlatın.
