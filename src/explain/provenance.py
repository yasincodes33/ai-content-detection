"""Dosyanın kendi kaynak bilgisi (12 Aralık): C2PA kaydı ve meta verideki yapay zekâ etiketleri. torch gerekmez.

Okunan izler (§8.46'daki kaynak taramasından):
  - İmzalı C2PA kaydı: OpenAI (ChatGPT), Google (Gemini, Imagen), Adobe Firefly, Microsoft Designer, ByteDance
    (Dreamina, Seedream), xAI Grok.
  - IPTC DigitalSourceType (XMP): Meta AI, Midjourney, Google. Araç adı dosyanın diğer alanlarından bulunur.
  - Çin'in zorunlu AIGC etiketi (GB 45438-2025): Kling, Tencent Yuanbao / Hunyuan, Alibaba Qwen / Wan, Z.AI. PNG'de
    "AIGC" adlı metin, JPEG'de EXIF UserComment ya da XMP; içinde JSON (Label "1" = yapay zekâ üretti; "2" olası,
    "3" şüpheli demektir ve karar vermek için kullanılmaz). Araç, ContentProducer'daki şirket kodundan bulunur.
  - Üretim arayüzlerinin notları: Stable Diffusion WebUI (A1111, Forge), ComfyUI, InvokeAI, Fooocus, SwarmUI,
    NovelAI, Draw Things, Civitai; Midjourney açıklamasındaki "Job ID".
  - EXIF / XMP yazılım adı (aşağıdaki AI_TOOLS listesi).

Model pikselleri inceler; bu modül dosyanın içinde yazanı okur, ikisi birbirinden bağımsızdır. Etiket bulunması güçlü
bir kanıttır, bulunmaması hiçbir şey söylemez: WhatsApp, Instagram ve ekran görüntüsü etiketi siler.

Okuma yalnız bellekte ve bu bilgisayarda yapılır: İnternetteki kayıtlar (remote manifest) ve sertifika iptal sorgusu
(OCSP) kapalıdır. Sertifikalar bir güven listesiyle doğrulanmaz; imza ve görüntünün imzadan sonra değişmediği
doğrulanır.
C2PA okuyucusu (c2pa-python) yalnız sitenin ortamında kurulu; yoksa yalnız meta veriye bakılır.

Sonuç (JSON'a yazılabilir sözlük):
  kind    ai | ai_edited | camera | other | invalid | remote | none
            ai: yapay zekâ üretti; ai_edited: yapay zekâyla düzenlendi; camera: kamera imzaladı; other: kayıt var ama
            yapay zekâ ya da kamera bilgisi yok; invalid: kayıt doğrulanamadı; remote: kayıt internette, açılmadı
  method  c2pa | metadata | None
  tool    üreten ya da kaydeden yazılım (ör. "Dreamina 7.5.0") | None
  issuer  kaydı imzalayan kuruluş (yalnız C2PA) | None
  signed  imza geçerli ve görüntü imzadan sonra değişmemiş (meta veri her zaman imzasızdır)
"""
import html
import io
import json
import re

from PIL import Image

MIME = {"JPEG": "image/jpeg", "PNG": "image/png", "WebP": "image/webp", "HEIC": "image/heic"}
READER_SETTINGS = {"verify": {"remote_manifest_fetch": False, "ocsp_fetch": False}}
VALID_STATES = ("Valid", "Trusted")
IPTC_KINDS = {"trainedalgorithmicmedia": "ai", "compositewithtrainedalgorithmicmedia": "ai_edited",
              "compositesynthetic": "ai_edited", "digitalcapture": "camera", "computationalcapture": "camera"}
PRIORITY = ("ai", "ai_edited", "camera")
# Yalnız yapay zekâ görüntüsü üreten araçlar ve onların şirketleri (Latin adlar ad sınırında; Çince adlar sınırsız,
# çünkü "即梦AI" gibi bitişik yazılır). Büyük / küçük harf fark etmez. "google ai" Google'ın Credit alanı içindir.
AI_TOOLS = re.compile(
    r"\b(dreamina|jimeng|doubao|seedream|seededit|kling|kolors|hailuo|minimax|vidu|pixverse|chatgpt|openai|"
    r"dall[-·‧ ]?e|gpt[- ]?4o|gpt[- ]image|sora|firefly|midjourney|gemini|google ai|google imagen|imagen \d|"
    r"nano[- ]banana|image creator|microsoft designer|meta ai|imagine with meta|grok|ideogram|leonardo|"
    r"stable diffusion|stability ai|sdxl|black forest labs|flux|hidream|krea|recraft|runway|qwen|hunyuan|yuanbao|"
    r"wanx|tongyi|ernie|wenxin|cogview|zhipu|chatglm|image playground|novelai|comfyui|automatic1111|invokeai|"
    r"fooocus|swarmui|draw things|diffusionbee|easy diffusion|sd\.next|civitai|tensor\.?art|seaart|pixai|nightcafe|"
    r"dreamstudio|starryai|craiyon)\b"
    r"|即梦|豆包|可灵|通义|万相|文心|元宝|混元|海螺|智谱|清言", re.IGNORECASE)
# Çin AIGC etiketinde ContentProducer: şirketin kodu (USCC, 18 karakter) ya da adı
AIGC_PRODUCERS = {
    "91110108335469089C": "Kling",                       # Beijing Kuaishou Technology (Kling IMAGE 3.0)
    "91440300708461136T": "Tencent Yuanbao / Hunyuan",   # Shenzhen Tencent Computer Systems
    "91330106MA2CFLDG4R": "Alibaba Qwen / Wan",          # Qwen-Image ve Wan API çıktılarında ölçülen kod
    "kling": "Kling",
}
AIGC_KEY = b"ContentProducer"
AIGC_JSON = re.compile(rb'\{[^{}]{0,2000}?"ContentProducer"[^{}]{0,2000}?\}')
XMP_PACKET = re.compile(rb"<x:xmpmeta.{0,200000}?</x:xmpmeta>", re.DOTALL)
XMP_AIGC = re.compile(r"""[\w.-]+:AIGC\s*=\s*(["'])(.*?)\1|<([\w.-]+):AIGC>(.*?)</\3:AIGC>""", re.DOTALL)
XMP_SOFTWARE = re.compile(r'(?:xmp:CreatorTool|tiff:Software)\s*=\s*"([^"]{1,200})"'
                          r"|<(xmp:CreatorTool|tiff:Software)>([^<]{1,200})</\2>")
GOOGLE_CREDIT = re.compile(rb"(?:Made|Edited) with Google AI")     # Google'ın IPTC'yle birlikte yazdığı Credit
MIDJOURNEY_JOB = re.compile(rb"Job ID: [0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# Yerel arayüzlerin PNG not anahtarları: anahtarın varlığı yeter
NOTE_KEYS = {"invokeai_metadata": "InvokeAI", "invokeai_graph": "InvokeAI", "sd-metadata": "InvokeAI",
             "fooocus_scheme": "Fooocus"}
IPTC_TYPE = re.compile(rb"digitalsourcetype/([A-Za-z]+)", re.IGNORECASE)
EXIF_TEXT = (0x0131, 0x010F, 0x0110)            # Software, Make, Model
EXIF_IFD, USER_COMMENT = 0x8769, 0x9286
MAX_TEXT = 60                                    # dosyadan gelen adlar kısaltılır
SHORT_VERSION = re.compile(r"[\w.\-]{1,15}")      # "2.0" gösterilir, "1041230941:1041230941" gösterilmez
LIBRARY = re.compile(r"c2pa|library|sdk", re.IGNORECASE)    # kaydı yazan kitaplık (Google'ınki gibi), aracın adı değil


def none() -> dict:
    return {"kind": "none", "method": None, "tool": None, "issuer": None, "signed": False}


def clean(text) -> str | None:
    """Dosyadan gelen metin: kontrol karakterleri atılır, kısaltılır; "Dreamina/7.5.0" → "Dreamina 7.5.0",
    "Microsoft_Designer" → "Microsoft Designer"."""
    if isinstance(text, dict):
        name, version = text.get("name"), str(text.get("version") or "")
        text = f"{name} {version}" if name and SHORT_VERSION.fullmatch(version) else name
    if not isinstance(text, str):
        return None
    text = " ".join(re.sub(r"[\x00-\x1f\x7f]", " ", text).replace("/", " ").replace("_", " ").split())
    return text[:MAX_TEXT] or None


def iptc_kind(url) -> str | None:
    return IPTC_KINDS.get(str(url).rstrip("/").rsplit("/", 1)[-1].lower()) if url else None


def actions_of(manifest: dict) -> list[dict]:
    return [a for x in manifest.get("assertions", []) if str(x.get("label", "")).startswith("c2pa.actions")
            for a in (x.get("data") or {}).get("actions", []) if isinstance(a, dict)]


def generator_of(manifest: dict) -> str | None:
    info = manifest.get("claim_generator_info") or []
    return clean(info[0]) if info else clean(manifest.get("claim_generator"))


def interpret_store(store: dict, state: str | None) -> dict:
    """C2PA kayıt deposu (okuyucunun JSON'u) → sonuç. Zincirdeki bütün kayıtlara bakılır: Dreamina önce "oluşturdu",
    sonra ByteDance sunucusu "yeniden kodladı" diye iki kayıt yazıyor; oluşturma kaydı içteki kayıtta kalıyor."""
    manifests = store.get("manifests") or {}
    active = manifests.get(store.get("active_manifest")) or {}
    found = {}
    for manifest in [active] + [m for m in manifests.values() if m is not active]:
        generator, issuer = generator_of(manifest), clean((manifest.get("signature_info") or {}).get("issuer"))
        for action in actions_of(manifest):
            agent = clean(action.get("softwareAgent")) or (None if LIBRARY.search(generator or "") else generator)
            kind = iptc_kind(action.get("digitalSourceType"))
            if kind == "camera" and action.get("action") != "c2pa.created":
                kind = None
            if kind is None and action.get("action") == "c2pa.created" and AI_TOOLS.search(agent or ""):
                kind = "ai"
            if kind and kind not in found:
                found[kind] = (agent, issuer)
    kind = next((k for k in PRIORITY if k in found), "other")
    tool, issuer = found.get(kind, (generator_of(active), clean((active.get("signature_info") or {}).get("issuer"))))
    signed = state in VALID_STATES
    return {"kind": kind if signed else "invalid", "method": "c2pa", "tool": tool, "issuer": issuer, "signed": signed,
            "validation_state": state if signed else "Invalid"}


def read_c2pa(data: bytes, file_format: str) -> dict | None:
    """C2PA kaydı yoksa ya da okuyucu kurulu değilse None."""
    try:
        import c2pa
    except ImportError:
        return None
    context = c2pa.Context(c2pa.Settings.from_dict(READER_SETTINGS))
    try:
        reader = c2pa.Reader.try_create(MIME.get(file_format, "image/jpeg"), io.BytesIO(data), context=context)
    except c2pa.C2paError as e:
        if "remote" in str(e).lower():
            return {**none(), "kind": "remote", "method": "c2pa"}
        return {**none(), "kind": "invalid", "method": "c2pa"}
    if reader is None:
        return None
    with reader:
        return interpret_store(json.loads(reader.json()), reader.get_validation_state())


def tool_name(text) -> str | None:
    """Yazılım alanı bir yapay zekâ aracını adıyla anıyorsa alanın kendisi ("Dreamina 7.5.0"). Yalnız yazılım
    alanlarına bakılır; açıklama, Credit gibi serbest metinlerde "Leonardo" bir kişinin adı olabilir."""
    if not isinstance(text, str):
        return None
    try:                                                     # EXIF'teki UTF-8 ad Pillow'dan Latin-1 diye bozuk gelir
        text = text.encode("latin-1").decode("utf-8")
    except UnicodeError:
        pass
    return clean(text) if AI_TOOLS.search(text) else None


def user_comment(exif) -> str | None:
    """EXIF UserComment: Başta 8 baytlık karakter takımı adı (UNICODE ya da ASCII), sonra metin."""
    raw = exif.get_ifd(EXIF_IFD).get(USER_COMMENT) if exif else None
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, bytes) or len(raw) <= 8:
        return None
    head, body = raw[:8], raw[8:]
    if head.startswith(b"UNICODE"):
        big_endian = body[:1] == b"\0" or body[1:2] != b"\0"
        return body.decode("utf-16-be" if big_endian else "utf-16-le", "ignore")
    return body.decode("utf-8", "ignore")


def xmp_packets(data: bytes, info: dict) -> list[str]:
    packets = [m.group(0) for m in XMP_PACKET.finditer(data)] + [info.get(k) for k in ("xmp", "XML:com.adobe.xmp")]
    return [p.decode("utf-8", "ignore") if isinstance(p, bytes) else p for p in packets if p]


def aigc_label(text) -> dict | None:
    """Çin AIGC etiketi metni → {"Label", "ContentProducer", ...}. JSON bazen {"AIGC": {...}} içinde, XMP'de kaçışlı
    (&quot;) ya da başka metnin arasında olur."""
    if not isinstance(text, str) or "Label" not in text and "ContentProducer" not in text:
        return None
    text = html.unescape(text).strip()
    try:
        label = json.loads(text)
    except ValueError:
        found = AIGC_JSON.search(text.encode("utf-8", "ignore"))
        inner = found.group(0).decode("utf-8", "ignore") if found else None
        return aigc_label(inner) if inner and inner != text else None
    if isinstance(label, dict) and "AIGC" in label:
        label = label["AIGC"]
        label = aigc_label(label) if isinstance(label, str) else label
    return label if isinstance(label, dict) and ("Label" in label or "ContentProducer" in label) else None


def aigc_producer(producer) -> str | None:
    if not isinstance(producer, str):
        return None
    return next((name for code, name in AIGC_PRODUCERS.items() if code in producer), None)


def raw_aigc(data: bytes) -> list[str]:
    """Dosyanın içinde düz yazılmış etiket JSON'u (ör. WebP'nin kendi meta veri bölümü). Yalnız "ContentProducer"
    geçen yerlerin çevresine bakılır; bütün dosyada düzenli ifade aramak büyük dosyada yavaş olur."""
    texts, start = [], data.find(AIGC_KEY)
    while start != -1 and len(texts) < 10:
        found = AIGC_JSON.search(data[max(0, start - 2100):start + 2100])
        if found:
            texts.append(found.group(0).decode("utf-8", "ignore"))
        start = data.find(AIGC_KEY, start + 1)
    return texts


def find_aigc(data: bytes, info: dict, exif, packets: list[str]) -> dict | None:
    """Dosyadaki Çin AIGC etiketi: PNG metni, EXIF UserComment, XMP ya da düz JSON. Önce "yapay zekâ üretti" (Label 1)
    diyen etiket aranır."""
    texts = [v for k, v in info.items() if "aigc" in str(k).lower()] + [user_comment(exif)]
    texts += [m.group(2) if m.group(2) is not None else m.group(4) for p in packets for m in XMP_AIGC.finditer(p)]
    labels = [label for label in map(aigc_label, texts + raw_aigc(data)) if label]
    return next((x for x in labels if str(x.get("Label", "")).strip() == "1"), labels[0] if labels else None)


def generation_note(data: bytes, info: dict, exif) -> str | None:
    """Yerel üretim arayüzlerinin ve Midjourney'nin dosyaya yazdığı not → arayüzün adı."""
    for key, name in NOTE_KEYS.items():
        if key in info:
            return name
    parameters, comment = str(info.get("parameters", "")), user_comment(exif) or ""
    notes = parameters + "\n" + comment
    if "sui_image_params" in notes:
        return "SwarmUI"
    if "Civitai resources:" in notes or '"modelVersionId"' in notes and '"resources"' in notes:
        return "Civitai"                                     # Civitai'nin sitedeki üreticisi (Flux, Grok, Nano Banana da)
    if "Steps:" in parameters or "Steps:" in comment and ("Sampler:" in comment or "CFG scale:" in comment):
        return "ComfyUI" if "Version: ComfyUI" in notes else "Stable Diffusion WebUI"   # A1111 / Forge biçimi
    if "class_type" in str(info.get("prompt", "")) or "workflow" in info:
        return "ComfyUI"
    for tag in (0x010F, 0x0110):                             # ComfyUI WebP: Make "workflow:{...}", Model "prompt:{...}"
        text = exif.get(tag) if exif else None
        if isinstance(text, str) and text.startswith(("workflow:", "prompt:")) and ("class_type" in text or "nodes" in text):
            return "ComfyUI"
    if MIDJOURNEY_JOB.search(data) or MIDJOURNEY_JOB.search(str(info.get("Description", "")).encode()):
        return "Midjourney"
    return None


def named_tool(info: dict, exif, packets: list[str]) -> str | None:
    """Yazılım alanlarında (EXIF Software / Make / Model, PNG Software, XMP CreatorTool / Software) adı geçen yapay
    zekâ aracı."""
    texts = [exif.get(tag) for tag in EXIF_TEXT] if exif else []
    texts += [info.get("Software")]
    texts += [html.unescape(m.group(1) or m.group(3)) for p in packets for m in XMP_SOFTWARE.finditer(p)]
    return next((name for name in map(tool_name, texts) if name), None)


def read_metadata(data: bytes) -> dict | None:
    """İmzasız izler, güçlüden zayıfa: Çin AIGC etiketi, IPTC DigitalSourceType, yerel arayüz notu, yazılım adı."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            info, exif = dict(im.info), im.getexif()
    except Exception:
        info, exif = {}, None
    packets = xmp_packets(data, info)
    label = find_aigc(data, info, exif, packets)
    if label and str(label.get("Label", "")).strip() == "1":
        tool = aigc_producer(label.get("ContentProducer")) or named_tool(info, exif, packets)
        return {**none(), "kind": "ai", "method": "metadata", "tool": tool}
    found = IPTC_TYPE.search(data)
    if found and iptc_kind(found.group(1).decode()) in ("ai", "ai_edited"):
        google = "Google AI" if GOOGLE_CREDIT.search(data) else None
        tool = named_tool(info, exif, packets) or google or generation_note(data, info, exif)
        return {**none(), "kind": iptc_kind(found.group(1).decode()), "method": "metadata", "tool": tool}
    tool = generation_note(data, info, exif) or named_tool(info, exif, packets)
    return {**none(), "kind": "ai", "method": "metadata", "tool": tool} if tool else None


def read_provenance(data: bytes, file_format: str) -> dict:
    """Yüklenen dosyanın baytları → sonuç. Önce imzalı C2PA kaydı, yoksa imzasız meta veri."""
    try:
        signed = read_c2pa(data, file_format)
    except Exception:                               # bozuk kayıt okuyucuyu beklenmedik biçimde durdurursa
        signed = {**none(), "kind": "invalid", "method": "c2pa"}
    if signed and signed["kind"] not in ("other", "remote"):
        return signed
    return read_metadata(data) or signed or none()
