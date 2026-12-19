"""Site testleri (§8.33): iki dil, dosya hazırlama, sunucu. torch, model ve veri seti gerekmez."""
import io
import json
import re
import threading
import time
import urllib.request

import numpy as np
import pytest
from PIL import Image

from realis.api import ERRORS, HERE, API_ROOT, create_app
from realis.photo import MAX_BYTES, InputError, read_photo, make_preview
from realis.security import Queue
from src.explain.wording import ERROR_RATES, PHRASES, explain, percent
from src.explain.card import load_thresholds, make_card, with_provenance
from src.explain.provenance import interpret_store, read_provenance

PAGE = HERE / "page"
SCORES = (-9.0, -2.0, 0.0, 2.0, 9.0)      # G3-W3: gerçek, sınıra yakın gerçek, kararsız, sınıra yakın yapay zekâ, yapay zekâ


def image_bytes(w=300, h=200, mode="RGB", fmt="JPEG", **k):
    rng = np.random.default_rng(0)
    a = {"RGB": (h, w, 3), "RGBA": (h, w, 4), "L": (h, w)}[mode]
    b = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, a, dtype=np.uint8), mode).save(b, fmt, **k)
    return b.getvalue()


def numbers(s):
    return sorted(re.findall(r"\d+", re.sub(r"(\d+)(,000| bin)\b", r"\1", s.replace("16 × 16", ""))))


def skeleton(x):
    """Metinleri atıp yalnız iskeleti ve metinlerdeki sayıları bırakır."""
    if isinstance(x, dict):
        return {k: skeleton(v) for k, v in x.items()}
    if isinstance(x, list):
        return [skeleton(v) for v in x]
    return numbers(x) if isinstance(x, str) else x


def all_cards():
    e = load_thresholds()
    for s in SCORES:
        for wh in ((300, 300), (500, 375), (4000, 3000)):
            for file_format in (None, "JPEG", "PNG", "WebP", "HEIC"):
                yield make_card(s, wh, e, file_format)


def test_page_texts_match_in_both_languages():
    t = json.loads((PAGE / "text.json").read_text(encoding="utf-8"))
    assert list(t) == ["tr", "en"]
    # "bin" / "2,7 milyon" gibi yazım farkları dışında iki dilin iskeleti ve sayıları aynı
    tr, en = skeleton(t["tr"]), skeleton(t["en"])
    assert tr == en
    for d in ("tr", "en"):
        assert t[d]["headlines"] == [PHRASES[d]["headline"][k] for k in ("real", "unsure", "ai")]
        everything = json.dumps(t[d], ensure_ascii=False)
        assert "{name}" not in everything and "sahte " not in everything.lower().replace("sahte bir parça", "")
        assert not re.search(r"\b(bulamadım|değilim|kaldım|yanılıyorum)\b", everything)


def test_page_keys_exist():
    t = json.loads((PAGE / "text.json").read_text(encoding="utf-8"))
    js, html = (PAGE / "site.js").read_text(encoding="utf-8"), (PAGE / "index.html").read_text(encoding="utf-8")
    for k in set(re.findall(r"\bL\.(\w+)", js)) | set(re.findall(r'data-t="(\w+)"', html)):
        assert k in t["tr"], k
    ids = set(re.findall(r'id="(\w+)"', html))
    assert set(re.findall(r"\$\('(\w+)'\)", js)) <= ids
    assert "http://" not in html + js and "https://" not in html + js           # dış kaynak yok (çevrimdışı çalışır)
    assert "style=" not in html and not re.search(r'style="[^…]', js)           # sıkı CSP: satır içi stil yok
    assert "<script>" not in html and not re.search(r"\son\w+=", html)          # satır içi kod yok
    assert set(ERRORS) <= set(t["tr"]["errors"]) and set(ERRORS) <= set(t["en"]["errors"])    # her hatanın cümlesi var



def test_accuracy_s2_totals():
    """Public S2 charts and headline figures use the same counts."""
    metrics = json.loads((PAGE / "accuracy.json").read_text(encoding="utf-8"))
    s2 = metrics["s2"]
    assert metrics["model"] == "G3-W3"
    texts = json.loads((PAGE / "text.json").read_text(encoding="utf-8"))
    for language in texts.values():                                             # her çubuğun bir adı olmalı
        assert [len(names) for names in language["accuracy"][5:7]] == [len(metrics["real"]), len(metrics["generated"])]
    assert sum(s2["ai_counts"]) == s2["ai_total"]
    assert sum(s2["real_counts"]) == s2["real_total"]
    assert s2["ai_counts"][2] == s2["hits"]
    assert s2["real_counts"][2] == s2["false_alarms"]
    assert 0 <= s2["auc"] <= 1
    assert s2["original_hits"] <= s2["with_record"] <= s2["ai_total"]


def test_batch_limit():
    """Toplu incelemenin sınırı tek yerde (site.js); SSS aynı sayıyı söyler, metinler sayıyı yer tutucudan alır."""
    t = json.loads((PAGE / "text.json").read_text(encoding="utf-8"))
    limit = re.search(r"const MAX_BATCH = (\d+);", (PAGE / "site.js").read_text(encoding="utf-8")).group(1)
    assert 1 < int(limit) <= 20
    for d in ("tr", "en"):
        files = next(a for q, a in t[d]["faq"][2] if "HEIC" in a and "20 MB" in a)
        assert f" {limit} " in files
        assert "{max}" in t[d]["batch"][2] and "{max}" in t[d]["batch"][7] and not re.search(r"\d", "".join(t[d]["batch"]))
    assert 'id="file"' in (PAGE / "index.html").read_text(encoding="utf-8") and " multiple " in (PAGE / "index.html").read_text(encoding="utf-8")

def test_result_texts():
    n, headlines = 0, set()
    for k in all_cards():
        tr, en = explain(k), explain(k, "en")
        assert skeleton(tr) == skeleton(en), (tr, en)
        assert [len(tr[a]) for a in ("body", "advice")] == [2, 1]
        everything = json.dumps(tr, ensure_ascii=False)
        assert "{" not in tr["body"][1] and percent(k["p_ai"]) in everything and percent(k["p_ai"], "en") in str(en)
        assert not re.search(r"\b\w+(adım|edim|ıyorum|iyorum)\b|[Ss]ahte|kesinlikle", everything)
        if tr["dots"]:
            assert str(tr["dots"]) in tr["body"][1]
        assert (tr["dots"] is None) == (k["decision"] == "unsure")
        assert ("WebP" in everything) == (k["image"].get("format") == "WebP")
        headlines.add(tr["headline"])
        if k["decision"] != "unsure":
            assert tr["headline"] == PHRASES["tr"]["headline_near" if k["near_boundary"] else "headline"][k["decision"]]
        n += 1
    assert n == 75 and headlines == {"Büyük olasılıkla gerçek", "Gerçek olabilir", "Model kararsız kaldı", "Yapay zekâ olabilir",
                                "Büyük olasılıkla yapay zekâ"}
    for name, v in ERROR_RATES.items():
        assert all(str(v) in PHRASES[d]["reliability"][name] for d in PHRASES)


@pytest.mark.parametrize("fmt,k,file_format", [("JPEG", {}, "JPEG"), ("PNG", {}, "PNG"), ("WEBP", {"lossless": True}, "WebP"),
                                         ("HEIF", {"quality": 80}, "HEIC"), ("MPO", {}, "JPEG")])
def test_input_formats(fmt, k, file_format):
    g = read_photo(image_bytes(fmt=fmt, **k))
    assert (g.img.mode, g.img.size, g.file_format, g.rotated) == ("RGB", (300, 200), file_format, False)


def test_input_errors():
    def code(b):
        with pytest.raises(InputError) as error:
            read_photo(b)
        return error.value.code
    assert code(b"") == "empty" and code(b"\0" * (MAX_BYTES + 1)) == "too_large" and code(b"merhaba dunya") == "unsupported_format"
    assert code(image_bytes(fmt="GIF")) == "unsupported_format" and code(image_bytes(100, 300)) == "too_small"
    assert code(image_bytes()[:2000]) == "damaged" and code(image_bytes(fmt="PNG")[:3000]) == "damaged"
    b = io.BytesIO()
    Image.new("1", (12_000, 11_000)).save(b, "PNG")             # küçük dosya, 132 milyon piksel
    assert code(b.getvalue()) == "too_many_pixels"
    b = io.BytesIO()
    Image.new("1", (30_000, 30_000)).save(b, "PNG")             # açma bombası
    assert code(b.getvalue()) == "too_many_pixels"


def test_input_orientation():
    """EXIF yönü 6 olan (yan çekilmiş) fotoğraf düz okunur; HEIC'te iki kez çevrilmez."""
    im = Image.new("RGB", (300, 200), "blue")
    im.paste("red", (0, 0, 150, 200))                           # sol yarı kırmızı
    for fmt in ("JPEG", "HEIF"):
        for orientation, size, red in ((1, (300, 200), (30, 100)), (6, (200, 300), (100, 30)), (3, (300, 200), (270, 100)),
                                     (8, (200, 300), (100, 270))):
            ex = Image.Exif()
            ex[0x0112] = orientation
            b = io.BytesIO()
            im.save(b, fmt, exif=ex.tobytes(), quality=95)
            g = read_photo(b.getvalue())
            assert g.img.size == size and g.img.getpixel(red)[0] > 180, (fmt, orientation, g.img.size)
            assert g.img.getpixel((size[0] - 1 - red[0], size[1] - 1 - red[1]))[2] > 180
    ex = Image.Exif()
    ex[0x0112] = 6
    b = io.BytesIO()
    im.save(b, "JPEG", exif=ex)
    assert read_photo(b.getvalue()).rotated and not read_photo(b.getvalue(), fix_orientation=False).rotated


def test_input_color_modes():
    for mode, fmt in (("L", "JPEG"), ("RGBA", "PNG")):
        assert read_photo(image_bytes(mode=mode, fmt=fmt)).img.mode == "RGB"
    b = io.BytesIO()
    Image.fromarray(np.full((200, 300), 32_768, np.uint16)).save(b, "PNG")      # 16 bit gri
    assert abs(read_photo(b.getvalue()).img.getpixel((5, 5))[0] - 128) <= 1
    b = io.BytesIO()
    Image.new("CMYK", (300, 200)).save(b, "JPEG")
    assert read_photo(b.getvalue()).img.mode == "RGB"


def test_preview():
    with Image.open(io.BytesIO(make_preview(Image.new("RGB", (4000, 3000))))) as im:
        assert im.format == "JPEG" and max(im.size) == 1600


# ---------- sunucu ----------
def fake_analyzer():
    e = load_thresholds()

    def analyze(img, file_format):
        k = make_card(-9.0, img.size, e, file_format)
        return {"card": k, "text": explain(k), "text_en": explain(k, "en")}
    return analyze


@pytest.fixture
def samples(tmp_path):
    (tmp_path / "o.jpg").write_bytes(image_bytes())
    return [{"id": "demo", "name": {"tr": "a", "en": "b"}, "truth": "real", "file": tmp_path / "o.jpg"}]


@pytest.fixture
def client(samples):
    return create_app(fake_analyzer, samples).test_client()


POST_HEADERS = {"X-Realis": "1", "Content-Type": "application/octet-stream"}


def is_error(r, status, code):
    """Yanıt, RFC 9457 biçiminde beklenen hata mı?"""
    assert r.mimetype == "application/problem+json" and r.json["status"] == r.status_code, r.data
    return (r.status_code, r.json["code"]) == (status, code)


def test_page_and_files(client):
    r = client.get("/")
    assert r.status_code == 200 and "Realis" in r.text
    for y, mime in (("site.css", "text/css"), ("site.js", "text/javascript"), ("theme.js", "text/javascript"),
                   ("text.json", "application/json"), ("logo.svg", "image/svg+xml"), ("icon-512.png", "image/png"),
                   ("manifest.webmanifest", "application/manifest+json")):
        r = client.get("/static/" + y)
        assert r.status_code == 200 and r.mimetype == mime, (y, r.mimetype)
    m = json.loads((PAGE / "manifest.webmanifest").read_text(encoding="utf-8"))
    assert all(client.get(i["src"]).status_code == 200 for i in m["icons"])


def test_security_headers(client):
    for path in ("/", "/static/site.js", API_ROOT + "/health", "/missing"):
        b = client.get(path).headers
        assert "unsafe" not in b["Content-Security-Policy"] and "default-src 'none'" in b["Content-Security-Policy"]
        assert b["X-Frame-Options"] == "DENY" and b["X-Content-Type-Options"] == "nosniff"
        assert "camera=()" in b["Permissions-Policy"] and b["Referrer-Policy"] == "no-referrer"
        assert "Set-Cookie" not in b and "Access-Control-Allow-Origin" not in b


def test_only_this_computer(client):
    assert is_error(client.get("/", headers={"Host": "kotu.example"}), 403, "forbidden")
    assert client.get("/", headers={"Host": "127.0.0.1:8765"}).status_code == 200
    assert is_error(client.post(API_ROOT + "/analyses", data=image_bytes()), 403, "forbidden")                # başka bir sitenin formu
    for s, status in (("cross-site", 403), ("same-site", 403), ("same-origin", 200), ("none", 200)):
        assert client.get(API_ROOT + "/samples", headers={"Sec-Fetch-Site": s}).status_code == status
    assert client.get("/", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200      # bağlantıya tıklayıp gelmek serbest


@pytest.mark.parametrize("path", ["/static/../api.py", "/static/..%2fapi.py", "/static/%2e%2e/%2e%2e/README.md", "/.git/config",
                                 "/static/CON", "/static/NUL.txt", "/static/site.css::$DATA", "/static/..%5capi.py", "/api.py", API_ROOT + "/samples/..%2f..%2fapi.py/image"])
def test_other_files_do_not_leak(client, path):
    assert client.get(path).status_code == 404


def test_api_samples(client):
    assert client.get(API_ROOT + "/score-distribution").status_code == 404     # puan grafiği yerine olasılık ölçeği (§8.45)
    o = client.get(API_ROOT + "/samples").json
    assert o == [{"id": "demo", "name": {"tr": "a", "en": "b"}, "truth": "real"}]         # dosya yolu sızmaz
    assert client.get(API_ROOT + "/samples/demo/image").data == image_bytes()
    assert client.post(API_ROOT + "/samples/demo/analyses", headers=POST_HEADERS).json["card"]["decision"] == "real"
    assert is_error(client.get(API_ROOT + "/samples/missing/image"), 404, "bad_request")
    assert is_error(client.post(API_ROOT + "/samples/missing/analyses", headers=POST_HEADERS), 404, "bad_request")


def test_api_analysis(client):
    r = client.post(API_ROOT + "/analyses", data=image_bytes(fmt="WEBP"), headers=POST_HEADERS)
    assert r.status_code == 200 and r.json["card"]["decision"] == "real" and r.json["card"]["image"]["format"] == "WebP"
    assert r.headers["Cache-Control"] == "no-store"
    for data, status, code in ((b"merhaba", 415, "unsupported_format"), (b"", 400, "empty"), (image_bytes()[:2000], 422, "damaged"),
                             (image_bytes(90, 90), 422, "too_small"), (b"\0" * (MAX_BYTES + 2000), 413, "too_large")):
        assert is_error(client.post(API_ROOT + "/analyses", data=data, headers=POST_HEADERS), status, code)
    r = client.get(API_ROOT + "/analyses")
    assert is_error(r, 405, "bad_request") and "POST" in r.headers["Allow"]
    assert client.post(API_ROOT + "/previews", data=image_bytes(fmt="HEIF"), headers=POST_HEADERS).data[:2] == b"\xff\xd8"


def test_api_document(client):
    """openapi.json, sunucudaki bütün adresleri ve yalnız onları anlatır."""
    documented = {(y.replace("{id}", "<sample_id>"), m.upper()) for y, x in client.get(API_ROOT + "/openapi.json").json["paths"].items() for m in x}
    served = {(r.rule, m) for r in client.application.url_map.iter_rules() if r.rule.startswith("/api/")
              for m in r.methods - {"HEAD", "OPTIONS"}}
    assert documented == served


def test_model_fails_to_load():
    def explode():
        raise RuntimeError("ağırlık yok")
    c = create_app(explode, []).test_client()
    r = c.post(API_ROOT + "/analyses", data=image_bytes(), headers=POST_HEADERS)
    assert is_error(r, 503, "model") and "ağırlık" not in r.text                             # iç ayrıntı sızmaz
    assert c.get(API_ROOT + "/health").json == {"service": "realis", "ready": False, "failed": True}


def test_unexpected_error_hides_details(samples):
    def load():
        def analyze(img, file_format):
            raise ValueError("gizli yol D:/")
        return analyze
    r = create_app(load, samples).test_client().post(API_ROOT + "/analyses", data=image_bytes(), headers=POST_HEADERS)
    assert is_error(r, 500, "model") and "gizli" not in r.text


def test_analysis_queue(samples):
    """Aynı anda tek fotoğraf işlenir; sıra dolunca 429 döner, sonra yeniden kabul edilir."""
    started, release, active, peak = threading.Event(), threading.Event(), [0], [0]
    inner = fake_analyzer()

    def load():
        def analyze(img, file_format):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            started.set()
            release.wait(10)
            active[0] -= 1
            return inner(img, file_format)
        return analyze
    queue = Queue(3)
    app = create_app(load, samples, queue)
    statuses = []

    def send():
        statuses.append(app.test_client().post(API_ROOT + "/analyses", data=image_bytes(), headers=POST_HEADERS).status_code)
    T = [threading.Thread(target=send, daemon=True) for _ in range(3)]
    for x in T:
        x.start()
    assert started.wait(10)
    deadline = time.monotonic() + 10
    while queue._slots._value and time.monotonic() < deadline:         # üç istek de sıraya girene kadar
        time.sleep(0.01)
    assert queue._slots._value == 0
    r = app.test_client().post(API_ROOT + "/analyses", data=image_bytes(), headers=POST_HEADERS)
    assert is_error(r, 429, "busy") and r.headers["Retry-After"] == "5"
    release.set()
    for x in T:
        x.join()
    assert statuses == [200] * 3 and peak[0] == 1
    assert app.test_client().post(API_ROOT + "/analyses", data=image_bytes(), headers=POST_HEADERS).status_code == 200


def test_upload_is_not_written_to_disk(samples, monkeypatch):
    """Gerçek sunucuyla büyük dosya: waitress geçici dosya açmamalı."""
    server = pytest.importorskip("realis.server", reason="waitress yalnız sitenin ortamında")
    import waitress.buffers

    def forbidden(*a, **k):
        raise AssertionError("diske yazıldı")
    monkeypatch.setattr(waitress.buffers.TempfileBasedBuffer, "__init__", forbidden)
    port = server.free_port(18765)
    s = server.build_server(create_app(fake_analyzer, samples), port)
    threading.Thread(target=s.run, daemon=True).start()
    data = image_bytes(2400, 2400, fmt="PNG")
    assert 15_000_000 < len(data) < MAX_BYTES
    r = urllib.request.Request(f"http://127.0.0.1:{port}{API_ROOT}/analyses", data=data, headers=POST_HEADERS)
    with urllib.request.urlopen(r, timeout=30) as y:
        assert json.load(y)["card"]["decision"] == "real" and "Server" not in y.headers
    s.close()


# ---------- dosyanın kaynak kaydı (C2PA ve meta veri) ----------
IPTC = "http://cv.iptc.org/newscodes/digitalsourcetype/"
KINDS = ("ai", "ai_edited", "camera", "other", "invalid", "remote", "none")


def signed_jpeg(actions):
    """Geçici sertifikayla imzalı C2PA kayıtlı JPEG. Sertifika gerçek bir kuruluşun değildir ve testte üretilir."""
    c2pa = pytest.importorskip("c2pa")
    import datetime
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    def name(common):
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common),
                          x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Realis Test")])

    def certificate(subject, issuer, key, signing_key, ca):
        now = datetime.datetime.now(datetime.timezone.utc)
        usage = (x509.KeyUsage(False, False, False, False, False, True, True, False, False) if ca else
                 x509.KeyUsage(True, False, False, False, False, False, False, False, False))
        b = (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer).public_key(key.public_key())
             .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
             .not_valid_after(now + datetime.timedelta(days=30)).add_extension(x509.BasicConstraints(ca, None), True)
             .add_extension(usage, True).add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False))
        if not ca:
            b = b.add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), False).add_extension(
                x509.AuthorityKeyIdentifier.from_issuer_public_key(signing_key.public_key()), False)
        return b.sign(signing_key, hashes.SHA256())

    ca_key, key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    ca = certificate(name("Realis Test CA"), name("Realis Test CA"), ca_key, ca_key, True)
    leaf = certificate(name("Realis Test Signer"), ca.subject, key, ca_key, False)
    chain = b"".join(c.public_bytes(serialization.Encoding.PEM) for c in (leaf, ca))
    private = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    manifest = {"claim_generator_info": [{"name": "Realis Test Generator", "version": "1.0"}],
                "assertions": [{"label": "c2pa.actions", "data": {"actions": actions}}]}
    source, out = io.BytesIO(image_bytes()), io.BytesIO()
    with c2pa.Builder(json.dumps(manifest)) as builder:
        builder.sign(c2pa.Signer.from_info(c2pa.C2paSignerInfo(b"es256", chain, private, None)), "image/jpeg", source, out)
    return out.getvalue()


def xmp_jpeg(description):
    xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           f'<rdf:Description rdf:about="" {description}/></rdf:RDF></x:xmpmeta>')
    b = io.BytesIO()
    Image.open(io.BytesIO(image_bytes())).save(b, "JPEG", xmp=xmp.encode())
    return b.getvalue()


def manifest(actions, issuer="Example Org", generator=None):
    return {"claim_generator_info": [{"name": generator}] if generator else [], "signature_info": {"issuer": issuer},
            "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": actions}}]}


def store(*manifests):
    return {"active_manifest": "m0", "manifests": {f"m{i}": m for i, m in enumerate(manifests)}}


def test_provenance_signed_record():
    data = signed_jpeg([{"action": "c2pa.created", "softwareAgent": "Example Image AI/2.0",
                         "digitalSourceType": IPTC + "trainedAlgorithmicMedia"}])
    assert read_provenance(data, "JPEG") == {"kind": "ai", "method": "c2pa", "tool": "Example Image AI 2.0",
                                             "issuer": "Realis Test", "signed": True, "validation_state": "Valid"}
    camera = signed_jpeg([{"action": "c2pa.created", "digitalSourceType": IPTC + "digitalCapture"}])
    assert read_provenance(camera, "JPEG")["kind"] == "camera"
    changed = bytearray(data)
    changed[-300] ^= 0xFF                                       # imzadan sonra bir piksel baytı değişti
    assert read_provenance(bytes(changed), "JPEG")["kind"] == "invalid"


def test_provenance_chain():
    """Dreamina'nın yazdığı gibi: Dış kayıt yalnız "yeniden kodlandı", "oluşturuldu" içteki kayıtta."""
    transcode = manifest([{"action": "c2pa.opened"}, {"action": "c2pa.transcoded"}], generator="Transcode Service")
    created = manifest([{"action": "c2pa.created", "softwareAgent": "Dreamina/7.5.0"}])
    assert interpret_store(store(transcode, created), "Valid") == {
        "kind": "ai", "method": "c2pa", "tool": "Dreamina 7.5.0", "issuer": "Example Org", "signed": True, "validation_state": "Valid"}
    edited = manifest([{"action": "c2pa.created", "digitalSourceType": IPTC + "digitalCapture"},
                       {"action": "c2pa.edited", "digitalSourceType": IPTC + "compositeWithTrainedAlgorithmicMedia"}])
    assert interpret_store(store(edited), "Trusted")["validation_state"] == "Trusted"
    assert interpret_store(store(edited), "Trusted")["kind"] == "ai_edited"
    photo_edit = manifest([{"action": "c2pa.edited"}], generator="Photo Editor/25.0")
    assert interpret_store(store(photo_edit), "Valid")["kind"] == "other"
    assert interpret_store(store(photo_edit), "Valid")["tool"] == "Photo Editor 25.0"
    camera_app = manifest([{"action": "c2pa.created", "softwareAgent": "Camera App"}])
    assert interpret_store(store(camera_app), "Valid")["kind"] == "other"           # bilinmeyen araç yapay zekâ sayılmaz
    assert interpret_store(store(transcode, created), "Invalid")["kind"] == "invalid"
    library = manifest([{"action": "c2pa.created", "digitalSourceType": IPTC + "trainedAlgorithmicMedia"}],
                       issuer="Example LLC", generator="Example C2PA Core Generator Library")
    library["claim_generator_info"][0]["version"] = "1041230941:1041230941"           # Gemini'nin yazdığı gibi
    assert interpret_store(store(library), "Valid")["tool"] is None                  # kitaplık adı araç sayılmaz
    designer = manifest([{"action": "c2pa.created", "digitalSourceType": IPTC + "trainedAlgorithmicMedia"}])
    designer["claim_generator_info"] = [{"name": "Example_Designer", "version": "2.0"}]
    assert interpret_store(store(designer), "Valid")["tool"] == "Example Designer 2.0"
    assert interpret_store({}, None)["kind"] == "invalid"


def test_provenance_metadata():
    assert read_provenance(image_bytes(), "JPEG")["kind"] == "none"
    xmp = xmp_jpeg(f'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
                   f'Iptc4xmpExt:DigitalSourceType="{IPTC}trainedAlgorithmicMedia"')
    assert read_provenance(xmp, "JPEG") == {"kind": "ai", "method": "metadata", "tool": None, "issuer": None,
                                            "signed": False}
    from PIL.PngImagePlugin import PngInfo
    info, b = PngInfo(), io.BytesIO()
    info.add_text("parameters", "a cat\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1")
    Image.new("RGB", (200, 200)).save(b, "PNG", pnginfo=info)
    assert read_provenance(b.getvalue(), "PNG")["tool"] == "Stable Diffusion WebUI"
    for software, kind in (("Midjourney", "ai"), ("Adobe Photoshop 25.0", "none"), ("Canon EOS R5", "none")):
        exif, b = Image.Exif(), io.BytesIO()
        exif[0x0131] = software
        Image.open(io.BytesIO(image_bytes())).save(b, "JPEG", exif=exif)
        assert read_provenance(b.getvalue(), "JPEG")["kind"] == kind, software


def saved(fmt="PNG", text=None, exif=None, xmp=None):
    """Deneme dosyası: PNG metinleri, EXIF ({etiket: değer}; 0x9286 UserComment alt bölümde) ve XMP ile."""
    from PIL.PngImagePlugin import PngInfo
    k, b = {}, io.BytesIO()
    if text:
        k["pnginfo"] = PngInfo()
        for key, value in text.items():
            k["pnginfo"].add_text(key, value)
    if exif:
        e = Image.Exif()
        e[0x0112] = 1                                        # Pillow, PNG'ye üst düzeyi boş EXIF yazmıyor
        for tag, value in exif.items():
            (e.get_ifd(0x8769) if tag == 0x9286 else e)[tag] = value
        k["exif"] = e
    if xmp:
        k["xmp"] = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                    f'<rdf:Description rdf:about="" {xmp}/></rdf:RDF></x:xmpmeta>').encode()
    Image.open(io.BytesIO(image_bytes())).save(b, fmt, **k)
    return b.getvalue()


def aigc(producer, label="1"):
    return {"Label": label, "ContentProducer": producer, "ProduceID": "deneme-1", "ReservedCode1": "",
            "ContentPropagator": "", "PropagateID": "", "ReservedCode2": ""}


def test_provenance_china_label():
    """GB 45438-2025 AIGC etiketi: PNG metni (Kling), EXIF UserComment (Tencent, UTF-16 ve ASCII), XMP (kaçışlı)."""
    found = lambda data, fmt="PNG": (lambda r: (r["kind"], r["tool"]))(read_provenance(data, fmt))   # noqa: E731
    assert found(saved(text={"AIGC": json.dumps(aigc("kling"))})) == ("ai", "Kling")
    tencent = json.dumps({"AIGC": aigc("001191440300708461136T1WFUO")})
    assert found(saved(exif={0x9286: b"UNICODE\0" + tencent.encode("utf-16-be")}, fmt="JPEG"), "JPEG") == \
        ("ai", "Tencent Yuanbao / Hunyuan")
    assert found(saved(exif={0x9286: b"UNICODE\0" + tencent.encode("utf-16-le")}, fmt="WEBP"), "WebP")[0] == "ai"
    assert found(saved(exif={0x9286: b"ASCII\0\0\0" + tencent.encode()})) == ("ai", "Tencent Yuanbao / Hunyuan")
    alibaba = json.dumps(aigc("001191330106MA2CFLDG4R10001")).replace('"', "&quot;")
    assert found(saved(xmp=f'xmlns:TC260="http://www.tc260.org.cn/" TC260:AIGC="{alibaba}"', fmt="JPEG"), "JPEG") == \
        ("ai", "Alibaba Qwen / Wan")
    assert found(saved(text={"AIGC": json.dumps(aigc("0011" + "9111000000000000XX" + "00000"))})) == ("ai", None)
    assert found(saved(text={"AIGC": json.dumps(aigc("kling", label="3"))})) == ("none", None)     # yalnız "şüpheli"
    assert found(saved(text={"AIGC": "bozuk {"})) == ("none", None)


def test_provenance_local_tools():
    """Yerel arayüzlerin notları, Midjourney'nin Job ID'si ve IPTC'nin yanındaki araç adı."""
    tool = lambda data, fmt="PNG": read_provenance(data, fmt)["tool"]                                  # noqa: E731
    a1111 = "a cat\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1"
    assert tool(saved(exif={0x9286: b"UNICODE\0" + a1111.encode("utf-16-be")}, fmt="JPEG"), "JPEG") == \
        "Stable Diffusion WebUI"
    comfy = {0x010F: 'workflow:{"nodes": []}', 0x0110: 'prompt:{"3": {"class_type": "KSampler"}}'}
    assert tool(saved(exif=comfy, fmt="WEBP"), "WebP") == "ComfyUI"
    civitai = a1111 + ', Civitai resources: [{"type":"checkpoint","modelVersionId":1}], Civitai metadata: {}'
    assert tool(saved(exif={0x9286: b"UNICODE\0" + civitai.encode("utf-16-be")}, fmt="JPEG"), "JPEG") == "Civitai"
    assert tool(saved(text={"parameters": a1111 + ", Version: ComfyUI"})) == "ComfyUI"
    assert tool(saved(text={"invokeai_metadata": '{"positive_prompt": "a cat"}'})) == "InvokeAI"
    assert tool(saved(text={"parameters": '{"Prompt": "a cat"}', "fooocus_scheme": "fooocus"})) == "Fooocus"
    assert tool(saved(text={"parameters": '{"sui_image_params": {"prompt": "a cat"}}'})) == "SwarmUI"
    assert tool(saved(text={"Software": "NovelAI", "Source": "NovelAI Diffusion V4.5"})) == "NovelAI"
    job = "a cat --ar 3:2 --v 7 Job ID: 0f1e2d3c-4b5a-6978-8a9b-0c1d2e3f4a5b"
    assert tool(saved(text={"Description": job})) == "Midjourney"
    iptc = f'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" ' \
           f'Iptc4xmpExt:DigitalSourceType="{IPTC}trainedAlgorithmicMedia"'
    google = saved(xmp=iptc + ' xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" photoshop:Credit="Made with Google AI"',
                   fmt="JPEG")
    assert read_provenance(google, "JPEG") == {"kind": "ai", "method": "metadata", "tool": "Google AI", "issuer": None,
                                               "signed": False}
    draw = saved(xmp=iptc + ' xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreatorTool="Draw Things"', fmt="JPEG")
    assert tool(draw, "JPEG") == "Draw Things"
    edited = iptc.replace("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia")
    assert read_provenance(saved(xmp=edited, fmt="JPEG"), "JPEG")["kind"] == "ai_edited"


def test_provenance_no_false_labels():
    """Sıradan dosyalar: Serbest metinde geçen araç adı (bir kişinin adı olabilir) ya da yakın sözcükler etiket sayılmaz."""
    kind = lambda data, fmt="PNG": read_provenance(data, fmt)["kind"]                                  # noqa: E731
    assert kind(saved(text={"Comment": "Photo by Leonardo Rossi", "Source": "Flux Studio scan",
                            "Description": "Job ID: 42", "Title": "Gemini constellation"})) == "none"
    credit = 'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" photoshop:Credit="Leonardo Rossi / Midjourney fan"'
    assert kind(saved(xmp=credit, fmt="JPEG"), "JPEG") == "none"
    assert kind(saved(exif={0x0131: "Adobe Photoshop 26.0", 0x010F: "Canon", 0x0110: "Canon EOS R5"}, fmt="JPEG"),
                "JPEG") == "none"
    assert kind(saved(exif={0x9286: b"ASCII\0\0\0Steps: 10000 on the trail"}, fmt="JPEG"), "JPEG") == "none"
    assert kind(saved(text={"note": "AIGC Label ContentProducer"})) == "none"
    for software in ("Dreamina 7.5.0", "即梦AI".encode(), "Kling AI", "Image Playground"):           # Çince ad UTF-8 baytları
        assert kind(saved(exif={0x0131: software}, fmt="JPEG"), "JPEG") == "ai", software
    assert read_provenance(saved(exif={0x0131: "即梦AI".encode()}, fmt="JPEG"), "JPEG")["tool"] == "即梦AI"


def test_provenance_stays_offline():
    """Kayıt internetteki bir adresi gösterse bile o adres açılmaz."""
    pytest.importorskip("c2pa")
    import socket
    server, calls = socket.socket(), []
    server.bind(("127.0.0.1", 0))
    server.listen()
    server.settimeout(2)

    def listen():
        try:
            calls.append(server.accept())
        except OSError:
            pass
    t = threading.Thread(target=listen, daemon=True)
    t.start()
    data = xmp_jpeg(f'xmlns:dcterms="http://purl.org/dc/terms/" '
                    f'dcterms:provenance="http://127.0.0.1:{server.getsockname()[1]}/record.c2pa"')
    assert read_provenance(data, "JPEG")["kind"] == "remote"
    server.close()                                  # okuma bitti: O ana kadar bağlantı gelmediyse hiç gelmeyecek
    t.join(3)
    assert not calls


def test_provenance_texts():
    e, n = load_thresholds(), 0
    for s in (-9.0, 0.0, 9.0, -2.0):
        base = make_card(s, (500, 375), e, "JPEG")
        for kind in KINDS:
            for signed, issuer, tool in ((True, "Example Org 2", "Tool {x} 7.5"), (True, None, None), (False, None, "Tool 3")):
                k = with_provenance(base, {"kind": kind, "method": "c2pa", "tool": tool, "issuer": issuer, "signed": signed})
                tr, en = explain(k), explain(k, "en")
                assert skeleton(tr) == skeleton(en), (tr, en)
                assert [len(tr[a]) for a in ("body", "advice")] == [2, 1]
                everything = json.dumps(tr, ensure_ascii=False)
                assert not re.search(r"\b\w+(adım|edim|ıyorum|iyorum)\b|[Ss]ahte|kesinlikle", everything)
                assert k["model_decision"] == base["decision"] and k["version"] == 7
                assert [a for a, _ in tr["details"]][:2] == ["Modele göre yapay zekâ olasılığı" if base["decision"] ==
                                                             "unsure" or kind in ("ai", "ai_edited") else
                                                             "Yapay zekâ olasılığı", "Dosya kaynağı"]
                if kind in ("ai", "ai_edited"):
                    assert (k["decision"], k["reason"], tr["dots"]) == ("ai", "provenance", None) and "family" not in k
                    assert tr["headline"] == PHRASES["tr"]["label_headline"][kind]
                    assert tr["body"][1] == PHRASES["tr"]["label_model"][base["decision"]]
                    assert (tool or "bir yapay zekâ aracı") in tr["body"][0] and "PROVENANCE" in k["warnings"]
                else:
                    assert {x: k[x] for x in ("decision", "reason")} == {x: base[x] for x in ("decision", "reason")}
                n += 1
    assert n == 4 * len(KINDS) * 3


def test_issuer_ending_with_period():
    """İmzalayanın adı noktayla bitiyorsa cümle sonunda çift nokta kalmaz ("Pte. Ltd..")."""
    base = make_card(9.0, (500, 375), load_thresholds(), "JPEG")
    k = with_provenance(base, {"kind": "ai", "method": "c2pa", "tool": "Dreamina", "issuer": "Bytedance Pte. Ltd.",
                               "signed": True})
    for lang in ("tr", "en"):
        body = explain(k, lang)["body"][0]
        assert body.endswith("Bytedance Pte. Ltd.") and ".." not in body, body


def test_api_reads_provenance(client):
    r = client.post(API_ROOT + "/analyses", data=image_bytes(), headers=POST_HEADERS)
    assert r.json["card"]["provenance"]["kind"] == "none" and r.json["card"]["decision"] == "real"
    xmp = xmp_jpeg(f'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
                   f'Iptc4xmpExt:DigitalSourceType="{IPTC}trainedAlgorithmicMedia"')
    k = client.post(API_ROOT + "/analyses", data=xmp, headers=POST_HEADERS).json
    assert (k["card"]["decision"], k["card"]["reason"], k["card"]["model_decision"]) == ("ai", "provenance", "real")
    assert k["text"]["headline"] == "Dosyada yapay zekâ etiketi var" and k["text_en"]["headline"] == "The file carries an AI label"
