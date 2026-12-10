"""Kanıt kartının Türkçe ve İngilizce anlatımı (§8.33). Yalnız karttaki bilgi ve ölçülmüş hata oranları; hiçbir şey uydurulmaz.

Kurallar (kullanıcı kararları): Özne modeldir, birinci tekil kişi kullanılmaz. Bölge adı ve görsel ayrıntı (el, yüz, gölge …)
söylenmez (§8.28 KX1–2). İki dilin metni aynı sayıları taşır (realis/test_realis.py denetler).

Hata oranları (100 görüntüde; %2 bütçeli son karar kuralıyla):
  16 / 1   internette dolaşan, kısa kenarı < 1.024 gerçekte yanlış alarm (WildAIGC, 256 görüntü) / val_rest gerçeklerinde
  33       kısa kenarı ≥ 1.024 gerçekte yanlış alarm (OpenFake, 600; §8.31)
  44 / 11  "gerçek" denen yapay zekâ görüntüsü: WildAIGC (600) / COCOAI'nin 5 üretken modelinin ortalaması (37.500)
  25 / 23  kararsız kalınan gerçek: WildAIGC (638) / OpenFake (600)
"""

ORAN = {"sahte": 16, "sahte_buyuk": 33, "gercek": 44, "kararsiz": 25, "kararsiz_buyuk": 23}

SOZ = {
    "tr": {
        "bas": {"gerçek": "Büyük olasılıkla gerçek", "emin değilim": "Model kararsız kaldı",
                "sahte": "Büyük olasılıkla yapay zekâ"},
        "bas_yakin": {"gerçek": "Gerçek olabilir", "sahte": "Yapay zekâ olabilir"},
        "alt": {"gerçek": "Model bu görüntüde yapay zekâ izi bulamadı.",
                "gerçek_yakin": "Model güçlü bir yapay zekâ izi bulamadı, ama puan karar sınırına yakın.",
                "sahte": "Model bu görüntüde yapay zekâ izi buldu.",
                "sahte_yakin": "Model yapay zekâ izi buldu, ama puan karar sınırına yakın.",
                "g4": "İki model farklı sonuç verdi, bu yüzden kesin cevap yok.",
                "sinir": "Puan tam karar sınırında kaldı, bu yüzden kesin cevap yok."},
        "guven": {"sahte": "Model, internette dolaşan 100 gerçek fotoğraftan yaklaşık 16’sını yapay zekâ sandı. Tanıdığı "
                           "türden fotoğraflarda bu sayı 1.",
                  "sahte_buyuk": "Bu büyük bir görüntü. Model, böyle 100 gerçek fotoğraftan yaklaşık 33’ünü yapay zekâ "
                                 "sandı.",
                  "gercek": "Model, internette dolaşan 100 yapay zekâ görüntüsünden yaklaşık 44’ünü gerçek sandı. Yeni "
                            "araçların doğrudan çıktılarında bu sayı ortalama 11.",
                  "kararsiz": "Bu bir suçlama değildir. Model, internette dolaşan 100 gerçek fotoğraftan yaklaşık 25’inde "
                              "kararsız kaldı.",
                  "kararsiz_buyuk": "Bu bir suçlama değildir. Model, böyle büyük 100 gerçek fotoğraftan yaklaşık 23’ünde "
                                    "kararsız kaldı."},
        "simdi": {"sahte": "Bu sonuçla kimse suçlanmamalı. Görüntünün ilk nerede paylaşıldığına bakın, mümkünse paylaşan "
                           "kişiye sorun.",
                  "gerçek": "Görüntü önemli bir iddiayı destekliyorsa ilk nerede paylaşıldığına da bakın.",
                  "emin değilim": "Görüntünün ilk nerede paylaşıldığına bakın ve başka bir kaynaktan doğrulayın."},
        "olasilik": "Yapay zekâ olasılığı", "ana": "Ana modele göre yapay zekâ olasılığı",
        "fazla": "{p} (yeni yapay zekâ araçlarında model fazla emin olabilir)",
        "arac": "En yakın araç", "arac_d": "{ad} (tahmin; modelin tanımadığı bir araç da olabilir)",
        "boyut": "Boyut", "boyut_d": "{w} × {h} piksel",
        "bicim": "Dosya biçimi", "WebP": "WebP (model bu biçimde daha sık yanılıyor)",
        "HEIC": "HEIC (model bu biçimle sınanmadı)",
        "kisim": "İncelenen kısım", "kisim_d": "Ortadaki kare; kenarlarda kalan %{pay} incelenmedi",
        "kisim_tam": "Görüntünün tamamı",
    },
    "en": {
        "bas": {"gerçek": "Likely real", "emin değilim": "The model is undecided", "sahte": "Likely AI-generated"},
        "bas_yakin": {"gerçek": "Possibly real", "sahte": "Possibly AI-generated"},
        "alt": {"gerçek": "The model found no signs of AI in this image.",
                "gerçek_yakin": "The model found no strong signs of AI, but the score is close to the decision line.",
                "sahte": "The model found signs of AI in this image.",
                "sahte_yakin": "The model found signs of AI, but the score is close to the decision line.",
                "g4": "Two models disagreed, so there is no clear answer.",
                "sinir": "The score fell right on the decision line, so there is no clear answer."},
        "guven": {"sahte": "Out of 100 real photos found online, the model mistook about 16 for AI. For photos of the kind "
                           "it knows, it mistook 1.",
                  "sahte_buyuk": "This is a large image. Out of 100 real photos like this, the model mistook about 33 "
                                 "for AI.",
                  "gercek": "Out of 100 AI images found online, the model mistook about 44 for real. For images straight "
                            "from newer AI tools, the average is 11.",
                  "kararsiz": "This is not an accusation. Out of 100 real photos found online, the model was undecided "
                              "about roughly 25.",
                  "kararsiz_buyuk": "This is not an accusation. Out of 100 real photos this large, the model was undecided "
                                    "about roughly 23."},
        "simdi": {"sahte": "Do not accuse anyone based on this result. Check where the image first appeared and, if you "
                           "can, ask the person who shared it.",
                  "gerçek": "If the image backs up an important claim, also check where it first appeared.",
                  "emin değilim": "Check where the image first appeared and confirm it with another source."},
        "olasilik": "Chance it is AI", "ana": "Chance it is AI, according to the main model",
        "fazla": "{p} (the model can be overconfident with newer AI tools)",
        "arac": "Closest tool", "arac_d": "{ad} (a guess; it may also be a tool the model does not know)",
        "boyut": "Size", "boyut_d": "{w} × {h} pixels",
        "bicim": "File format", "WebP": "WebP (the model is wrong more often with this format)",
        "HEIC": "HEIC (the model was not tested on this format)",
        "kisim": "Area examined", "kisim_d": "The central square; the {pay}% at the edges was not examined",
        "kisim_tam": "The whole image",
    },
}


def yuzde(p: float, dil: str = "tr") -> str:
    if p >= 0.99:
        return "%99'un üzerinde" if dil == "tr" else "Above 99%"
    if p < 0.01:
        return "%1'in altında" if dil == "tr" else "Below 1%"
    return f"%{round(100 * p)}" if dil == "tr" else f"{round(100 * p)}%"


def metin(k: dict, dil: str = "tr") -> dict:
    """Kart → {"baslik", "govde": [karar cümlesi, güven cümlesi], "uyarilar": [öneri], "nokta": 100'de kaç | None,
    "ayrinti": [[etiket, değer]]}."""
    z, karar, g = SOZ[dil], k["karar"], k["goruntu"]
    if karar == "emin değilim":
        bas, alt = z["bas"][karar], z["alt"]["g4" if k["neden"] == "g4" else "sinir"]
        oran, nokta = "kararsiz_buyuk" if g["buyuk"] else "kararsiz", None
    else:
        yakin = k["sinira_yakin"]
        temkin = yakin or (karar == "sahte" and g["buyuk"])         # büyük gerçek fotoğrafların üçte biri "sahte" çıkıyor
        bas, alt = z["bas_yakin" if temkin else "bas"][karar], z["alt"][karar + "_yakin" * yakin]
        oran = "gercek" if karar == "gerçek" else "sahte_buyuk" if g["buyuk"] else "sahte"
        nokta = ORAN[oran]
    p = z["fazla"].format(p=yuzde(k["p_sahte"], dil))
    a = [[z["ana" if karar == "emin değilim" else "olasilik"], p]]
    if k["aile"]:
        a.append([z["arac"], z["arac_d"].format(ad=k["aile"]["ad"])])
    a.append([z["boyut"], z["boyut_d"].format(w=g["genislik"], h=g["yukseklik"])])
    if g.get("bicim") in ("WebP", "HEIC"):
        a.append([z["bicim"], z[g["bicim"]]])
    pay = round(100 * g["gorulmeyen_pay"])
    a.append([z["kisim"], z["kisim_d"].format(pay=pay) if pay else z["kisim_tam"]])
    return {"baslik": bas, "govde": [alt, z["guven"][oran]], "uyarilar": [z["simdi"][karar]], "nokta": nokta, "ayrinti": a}
