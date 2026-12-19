# G3-W3 ve Realis testleri

Komutları depo kökünde çalıştırın. Testler eğitilmiş modeli değiştirmez. Küçük eğitim ve dosya yazma denemeleri geçici dizinlerde yapılır.

## Günlük denetim

Mevcut Realis ortamı Anaconda paketlerini de görüyor. Bu bilgisayarda tüm testler için şu komutu kullanın.

```powershell
realis\.venv\Scripts\python.exe -B -m pytest -q -rs tests realis
```

GitHub Actions hafif testleri ve site testlerini ayrı çalıştırır. PyTorch, Transformers, HEIF veya büyük yerel listeler gerektiren testler gerekli kaynaklar yoksa atlanır. Bağımsız site ortamında yalnız site paketleri kurulduysa tüm araştırma testleri için ek olarak test ve veri analizi paketleri gerekir. Farklı Pillow sürümlerini aynı ortama kurmayın.

## Gerçek modelle API denetimi

Aşağıdaki komut yalnızca başlattığı Python sürecinde gerçek model testini etkinleştirir. Üç GenImage örneği, G3-W3 ve sabitlenmiş DINOv3 revizyonu gerekir. Flask test istemcisi kullanılır, sunucu portu açılmaz. S2 görüntüleri kullanılmaz.

```powershell
realis\.venv\Scripts\python.exe -B -c "import os, pytest; os.environ['REALIS_INTEGRATION']='1'; raise SystemExit(pytest.main(['-q','-rs','tests','realis']))"
```

CPU referansı site ortamındaki (Pillow 13.0.0) ham puanlara dayanır. Balon 20,0857 (yapay zekâ), Göl kenarı −10,5161 (gerçek), Mercan 0,5383 (kararsız). Kabul edilen mutlak fark 0,01 puandır. Donanım veya kütüphane değişirse farkın kaynağını araştırın. Bu üç görüntü uygulama davranışını sınar, başarı oranını ölçmez.

## Kapsam

- `test_g3w_inference.py` beş ağın skor ortalamasını, ölçeklemeyi, katman sırasını, piksel ve EXIF işlemlerini, eşikleri, kaynak etiketlerini ve dosya bütünlüğünü denetler. İmzasız etiket testi mevcut davranışı kaydeder.
- `test_g3w_splits.py` GenImage, OpenFake, Reddit ve FODB listelerini inceler. Tam GenImage kontrolü yerel `configs/splits/v2_g1.csv` ve `v2_g2.csv` dosyalarını gerektirir. GenImage sınavında 99.989 satırın 99.960 farklı MD5 değeri vardır. 29 çiftin tamamı gerçek görüntülerdir. Sınav protokolü için bu satırlar korunur. Kayıtlı özetlerin ayrıklığı tüm görsel benzerlikleri dışlamaz.
- `test_notebook_imports.py` notebook kod hücrelerindeki proje içi import adlarını statik olarak inceler. Hücreleri çalıştırmaz. Arşivdeki 32 numaralı defterin eski sürüm bağlantısını kontrol eder.
