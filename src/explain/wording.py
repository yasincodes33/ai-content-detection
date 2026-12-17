"""Kanıt kartının Türkçe ve İngilizce anlatımı (§8.33). Yalnız karttaki bilgi ve ölçülmüş hata oranları kullanılır.

Kurallar (kullanıcı kararları): Özne modeldir, birinci tekil kişi kullanılmaz. Bölge adı ve görsel ayrıntı (el, yüz,
gölge …) söylenmez (§8.28 KX1–2). İki dilin metni aynı sayıları taşır (realis/test_realis.py denetler).

Hata oranları (100 görüntüde; G3-W2, büyük sınav, 12 Aralık, §8.40; sınırlar sınavdan önce seçildi):
  14 / 3   yanlış alarm: internette dolaşan gerçekler (WildAIGC, 638 görüntü; %13,9) / doğrudan fotoğraf makinesinden ya
           da telefondan gelen gerçekler (OpenFake DOCCI 1.179 görüntü %2,9; frontier özgün 486 %3,1; FODB 864 %1,3;
           büyüğü yuvarlandı)
  28 / 18  "gerçek" denen yapay zekâ görüntüsü: WildAIGC (600; %28,3) / en yeni araçların (2025–2026) doğrudan
           çıktıları (frontier özgün, 261; %18,4)
  14       kararsız kalınan gerçek: WildAIGC (638; %14,1)
Büyük görüntüye ayrı oran ve uyarı yok: G3-W2'de büyük gerçeklerde yanlış alarm küçüklerdekinden yüksek değil
(WildAIGC kısa kenar ≥ 1.024: %14,9, 382 görüntü; DOCCI %2,9).

Dosyada yapay zekâ etiketi varsa (kart nedeni "provenance") başlık ve ilk cümle etiketi, ikinci cümle modelin kendi
sonucunu söyler; hata oranı gösterilmez (etiket ölçülmüş bir model kararı değildir). Kaynak satırı her kartta durur.
"""

ERROR_RATES = {"ai": 14, "real": 28, "unsure": 14}

PHRASES = {
    "tr": {
        "headline": {
            "real": "Büyük olasılıkla gerçek",
            "unsure": "Model kararsız kaldı",
            "ai": "Büyük olasılıkla yapay zekâ",
        },
        "headline_near": {
            "real": "Gerçek olabilir",
            "ai": "Yapay zekâ olabilir",
        },
        "subtitle": {
            "real": "Model bu görüntüde yapay zekâ izi bulamadı.",
            "real_near": "Model güçlü bir yapay zekâ izi bulamadı, ama puan karar sınırına yakın.",
            "ai": "Model bu görüntüde yapay zekâ izi buldu.",
            "ai_near": "Model yapay zekâ izi buldu, ama puan karar sınırına yakın.",
            "boundary": "Puan iki sonucun arasındaki belirsiz bölgede kaldı, bu yüzden kesin cevap yok.",
        },
        "reliability": {
            "ai": (
                "Model, internette dolaşan 100 gerçek fotoğraftan yaklaşık 14’ünü yapay zekâ sandı. Doğrudan "
                "fotoğraf makinesinden ya da telefondan gelen fotoğraflarda bu sayı 3."
            ),
            "real": (
                "Model, internette dolaşan 100 yapay zekâ görüntüsünden yaklaşık 28’ini gerçek sandı. En yeni "
                "araçların (2025–2026) doğrudan çıktılarında bu sayı 18."
            ),
            "unsure": (
                "Bu bir suçlama değildir. Model, internette dolaşan 100 gerçek fotoğraftan yaklaşık 14’ünde "
                "kararsız kaldı."
            ),
        },
        "advice": {
            "ai": (
                "Bu sonuçla kimse suçlanmamalı. Görüntünün ilk nerede paylaşıldığına bakın, mümkünse paylaşan "
                "kişiye sorun."
            ),
            "real": "Görüntü önemli bir iddiayı destekliyorsa ilk nerede paylaşıldığına da bakın.",
            "unsure": "Görüntünün ilk nerede paylaşıldığına bakın ve başka bir kaynaktan doğrulayın.",
        },
        "probability": "Yapay zekâ olasılığı",
        "main_model": "Modele göre yapay zekâ olasılığı",
        "overconfident": "{p} (yeni yapay zekâ araçlarında model fazla emin olabilir)",
        "size": "Boyut",
        "size_value": "{w} × {h} piksel",
        "format": "Dosya biçimi",
        "WebP": "WebP (model bu biçimle az sınandı)",
        "HEIC": "HEIC (model bu biçimle sınanmadı)",
        "area": "İncelenen kısım",
        "area_value": "Ortadaki kare; kenarlarda kalan %{share} incelenmedi",
        "area_full": "Görüntünün tamamı",
        "label_headline": {
            "ai": "Dosyada yapay zekâ etiketi var",
            "ai_edited": "Dosyada yapay zekâ düzenlemesi etiketi var",
        },
        "label_subtitle": {
            "ai_signed": "Dosyanın içindeki imzalı kayda göre görüntü {tool} ile üretildi.",
            "ai_edited_signed": "Dosyanın içindeki imzalı kayda göre görüntü {tool} ile, yapay zekâ kullanılarak düzenlendi.",
            "ai_unsigned": (
                "Dosyanın bilgilerinde görüntünün {tool} ile üretildiği yazıyor. Bu bilgi imzasız, sonradan eklenmiş "
                "olabilir."
            ),
            "ai_edited_unsigned": (
                "Dosyanın bilgilerinde görüntünün {tool} ile, yapay zekâ kullanılarak düzenlendiği yazıyor. Bu bilgi "
                "imzasız, sonradan eklenmiş olabilir."
            ),
        },
        "signed_by": "Kaydı imzalayan: {issuer}.",
        "some_tool": "bir yapay zekâ aracı",
        "label_model": {
            "ai": "Model piksellerde yapay zekâ izi buldu.",
            "unsure": "Piksel incelemesinde model kararsız kaldı.",
            "real": "Model piksellerde yapay zekâ izi bulamadı.",
        },
        "label_advice": "Görüntünün ilk paylaşımını ve paylaşan kişinin kaynak açıklamasını kontrol edin.",
        "valid_record": "C2PA imzası geçerli.",
        "trusted_record": "C2PA okuyucusu etkin kaydı güvenilir olarak doğruladı.",
        "provenance": "Dosya kaynağı",
        "provenance_value": {
            "ai": "Yapay zekâ etiketi: {who}",
            "ai_edited": "Yapay zekâ düzenlemesi etiketi: {who}",
            "camera": "Kamera imzalı: {who}; görüntü imzadan sonra değişmemiş",
            "other": "Kaynak kaydı var ({who}); yapay zekâ ya da kamera bilgisi yok",
            "invalid": "Kaynak kaydı var ama doğrulanamadı; görüntü kayıttan sonra değiştirilmiş olabilir",
            "remote": "Kaynak kaydı internette; gizlilik için açılmadı",
            "none": "Etiket yok (bu, görüntünün gerçek olduğu anlamına gelmez)",
        },
        "who_signed": "{tool}, {issuer} imzalı",
        "who_signed_anonymous": "{tool}, imzalı",
        "who_unsigned": "{tool}, imzasız",
        "unknown_tool": "aracın adı yazmıyor",
    },
    "en": {
        "headline": {
            "real": "Likely real",
            "unsure": "The model is undecided",
            "ai": "Likely AI-generated",
        },
        "headline_near": {
            "real": "Possibly real",
            "ai": "Possibly AI-generated",
        },
        "subtitle": {
            "real": "The model found no signs of AI in this image.",
            "real_near": "The model found no strong signs of AI, but the score is close to the decision line.",
            "ai": "The model found signs of AI in this image.",
            "ai_near": "The model found signs of AI, but the score is close to the decision line.",
            "boundary": "The score fell in the uncertain zone between the two answers, so there is no clear answer.",
        },
        "reliability": {
            "ai": (
                "Out of 100 real photos found online, the model mistook about 14 for AI. For photos straight from "
                "a camera or phone, it mistook 3."
            ),
            "real": (
                "Out of 100 AI images found online, the model mistook about 28 for real. For images straight from"
                " the newest AI tools (2025–2026), it mistook 18."
            ),
            "unsure": (
                "This is not an accusation. Out of 100 real photos found online, the model was undecided about "
                "roughly 14."
            ),
        },
        "advice": {
            "ai": (
                "Do not accuse anyone based on this result. Check where the image first appeared and, if you can,"
                " ask the person who shared it."
            ),
            "real": "If the image backs up an important claim, also check where it first appeared.",
            "unsure": "Check where the image first appeared and confirm it with another source.",
        },
        "probability": "Chance it is AI",
        "main_model": "Chance it is AI, according to the model",
        "overconfident": "{p} (the model can be overconfident with newer AI tools)",
        "size": "Size",
        "size_value": "{w} × {h} pixels",
        "format": "File format",
        "WebP": "WebP (the model was tested little on this format)",
        "HEIC": "HEIC (the model was not tested on this format)",
        "area": "Area examined",
        "area_value": "The central square; the {share}% at the edges was not examined",
        "area_full": "The whole image",
        "label_headline": {
            "ai": "The file carries an AI label",
            "ai_edited": "The file carries an AI-editing label",
        },
        "label_subtitle": {
            "ai_signed": "According to a signed record inside the file, the image was made with {tool}.",
            "ai_edited_signed": "According to a signed record inside the file, the image was edited with AI using {tool}.",
            "ai_unsigned": (
                "The file's information says the image was made with {tool}. This information is unsigned and may "
                "have been added later."
            ),
            "ai_edited_unsigned": (
                "The file's information says the image was edited with AI using {tool}. This information is unsigned"
                " and may have been added later."
            ),
        },
        "signed_by": "The record was signed by {issuer}.",
        "some_tool": "an AI tool",
        "label_model": {
            "ai": "The model found signs of AI in the pixels.",
            "unsure": "The pixel analysis was inconclusive.",
            "real": "The model found no signs of AI in the pixels.",
        },
        "label_advice": "Check the original publication and the source information provided by the person who shared it.",
        "valid_record": "The C2PA signature is valid.",
        "trusted_record": "The C2PA reader verified the active record as trusted.",
        "provenance": "File provenance",
        "provenance_value": {
            "ai": "AI label: {who}",
            "ai_edited": "AI-editing label: {who}",
            "camera": "Signed by a camera: {who}; the image has not changed since it was signed",
            "other": "Provenance record found ({who}); no AI or camera information",
            "invalid": "Provenance record found but could not be verified; the image may have changed after it was recorded",
            "remote": "The provenance record is online; it was not opened, for privacy",
            "none": "No label (this does not mean the image is real)",
        },
        "who_signed": "{tool}, signed by {issuer}",
        "who_signed_anonymous": "{tool}, signed",
        "who_unsigned": "{tool}, unsigned",
        "unknown_tool": "no tool name given",
    },
}


def percent(p: float, lang: str = "tr") -> str:
    if p >= 0.99:
        return "%99'un üzerinde" if lang == "tr" else "Above 99%"
    if p < 0.01:
        return "%1'in altında" if lang == "tr" else "Below 1%"
    return f"%{round(100 * p)}" if lang == "tr" else f"{round(100 * p)}%"


def end_sentence(text: str) -> str:
    """Ad zaten noktayla bitiyorsa ("Bytedance Pte. Ltd.") cümlenin kendi noktası ikinci kez eklenmez."""
    return text[:-1] if text.endswith("..") else text


def who(provenance: dict, lang: str = "tr") -> str:
    """Kaynak satırındaki "araç, imzalayan" kısmı."""
    text, tool, issuer = PHRASES[lang], provenance["tool"] or PHRASES[lang]["unknown_tool"], provenance["issuer"]
    if not provenance["signed"]:
        return text["who_unsigned"].format(tool=tool)
    return text["who_signed"].format(tool=tool, issuer=issuer) if issuer else text["who_signed_anonymous"].format(tool=tool)


def label_text(card: dict, lang: str) -> tuple[str, list[str], list[str]]:
    """Kararı dosyadaki yapay zekâ etiketi verdiyse (başlık, [etiket cümlesi, model cümlesi], [öneri])."""
    text, provenance = PHRASES[lang], card["provenance"]
    kind = provenance["kind"]
    subtitle = text["label_subtitle"][f"{kind}_{'signed' if provenance['signed'] else 'unsigned'}"]
    subtitle = subtitle.format(tool=provenance["tool"] or text["some_tool"])
    validation = provenance.get("validation_state")
    if validation in ("Valid", "Trusted"):
        subtitle += " " + text["trusted_record" if validation == "Trusted" else "valid_record"]
    if provenance["signed"] and provenance["issuer"]:
        subtitle += " " + end_sentence(text["signed_by"].format(issuer=provenance["issuer"]))
    return text["label_headline"][kind], [subtitle, text["label_model"][card["model_decision"]]], [text["label_advice"]]


def explain(card: dict, lang: str = "tr") -> dict:
    """Kart → {"headline", "body": [karar cümlesi, güven cümlesi], "advice": [öneri], "dots": 100'de kaç | None,
    "details": [[etiket, değer]]}."""
    text, decision, image = PHRASES[lang], card["decision"], card["image"]
    if decision == "unsure":
        headline = text["headline"][decision]
        subtitle = text["subtitle"]["boundary"]
        rate, dots = "unsure", None
    else:
        near = card["near_boundary"]
        headline = text["headline_near" if near else "headline"][decision]
        subtitle = text["subtitle"][decision + "_near" if near else decision]
        rate, dots = decision, ERROR_RATES[decision]
    probability = text["overconfident"].format(p=percent(card["p_ai"], lang))
    by_label = card["reason"] == "provenance"
    details = [[text["main_model" if decision == "unsure" or by_label else "probability"], probability]]
    provenance = card.get("provenance")
    source = text["provenance_value"][provenance["kind"] if provenance else "none"].format(
        who=who(provenance, lang) if provenance else "")
    if provenance:
        if provenance.get("validation_state") == "Trusted":
            source += ". " + text["trusted_record"]
        elif provenance.get("validation_state") == "Valid":
            source += ". " + text["valid_record"]
        details.append([text["provenance"], source])
    details.append([text["size"], text["size_value"].format(w=image["width"], h=image["height"])])
    if image.get("format") in ("WebP", "HEIC"):
        details.append([text["format"], text[image["format"]]])
    share = round(100 * image["unseen_share"])
    area = text["area_value"].format(share=share) if share else text["area_full"]
    photo_details = details[2 if provenance else 1:]
    details.append([text["area"], area])
    display = {"area": area, "source": source, "photo_details": photo_details}
    if by_label:
        headline, body, advice = label_text(card, lang)
        return {"headline": headline, "body": body, "advice": advice, "dots": None, "details": details, "display": display}
    return {"headline": headline, "body": [subtitle, text["reliability"][rate]], "advice": [text["advice"][decision]],
            "dots": dots, "details": details, "display": display}
