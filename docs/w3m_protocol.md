# W3-M — Jürinin iki testi (T1 ve T2), G3-W3 ile

**19 Aralık 2026.** Bu bölüm (Protokol) sonuçlardan önce yazıldı. Betik, bu dosyanın o anki özetini `results/g3w3/w3m/w3m_run.json` içine kaydeder.

## Protokol

**Soru:** Vize jürisi iki test istemişti. Cevapları G3 ve G3-W2 için ölçülmüştü; sitedeki model artık G3-W3.

- **T1, parça karıştırma:** GenImage resmî testi (99.989 görüntü). Modelin gördüğü 256 piksellik kare 128 / 64 / 32 / 16 piksellik parçalara bölünür, parçalar karıştırılır. Boş karıştırma denetimdir, temizle aynı çıkmalıdır.
- **T2, renk eşitleme:** 1.000 gerçek görüntü (R) ve aynı görüntünün SD 1.4'ün görüntü kod çözücüsünden (VAE) geçmiş hali (F). F'nin renk tonları R'ninkine eşitlenir (F_kanal: bütün karede; F_b: küçük bloklarda). R_kanalF ve R_b F tersidir: Gerçeğin dizilişi, sahtenin renkleri.

Yalnız kayıtlı özellikler okunur. Model, sınırlar ve eşikler değişmez; sonuçlar seçimde kullanılmaz. Ana ölçü sitenin "yapay zekâ" cevabıdır (üst sınırın üstü); ortak eşik ve AUC de raporlanır. T1'de sekiz üretken model klasörünün eşit ağırlıklı ortalaması alınır. Aralıklar görüntü çekilişiyle (1.000 tekrar) hesaplanır. G3-W2 aynı koşuda yeniden ölçülür ve 13 Aralık'taki kayıtla aynı çıkmalıdır; çıkmazsa durulur.

**T2 okuma kuralları (2 Aralık'ta G3 için yazılanların aynısı):**

1. Bilgilendirici mi? AUC(R, F) aralığının alt ucu en az %80 olmalı.
2. F_kanal − F farkının aralığı ±5 puan içindeyse kanal tonu belirleyici değildir.
3. F_b16 − R_b16F farkının alt ucu sıfırdan büyükse diziliş renkten daha belirleyicidir.
4. R_kanalF − R ve R_b16F − R farklarının üst ucu en fazla 5 puansa eşitleme işlemi tek başına "yapay zekâ" dedirtmiyordur.

**Beklentiler:**

| No | Beklenti | Neden? |
|---|---|---|
| 1 | T1, 128 piksel: Gerçeklere yanlış "yapay zekâ" en fazla %2, yakalama kaybı en fazla 4 puan | G3-W2'de %0,8 ve 1,5 puan |
| 2 | T1, 16 piksel: Gerçeklerin en az yarısına "yapay zekâ" denir | Eğitime karıştırılmış görüntü eklenmedi; zayıflık sürmeli |
| 3 | T2: F_kanal − F farkının aralığı ±5 puan içinde | G3 ve G3-W2'de de öyleydi |
| 4 | T2: Kural 3 ve 4 tutar | G3 ve G3-W2'de tuttu |
