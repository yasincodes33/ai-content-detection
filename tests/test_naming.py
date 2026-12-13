"""Kod dili denetimi: tanımlayıcılar, dosya ve sütun adları İngilizce; yorumlar ve ekran mesajları Türkçe (README).

İki şeye bakar: Türkçe harf (ı, ş, ğ …) içeren adlar ve aşağıdaki Türkçe kelimeleri taşıyan adlar. İngilizcede de anlamı
olan kısa kelimeler (son, alt, ad …) listede yoktur; liste eksiksiz değil, en sık kullanılanları yakalar.
"""
import ast
import csv
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("src", "experiments", "realis", "scripts", "tests")
TABLE_DIRS = ("results/g3w", "results/aug_scan")
TURKISH = set("""
    adet adim adlar agirlik aile ayar ayna ayrinti baslik basla beklenti belge bicim bilesen bitir bolge bolum boyut bozuk
    bulanik buyuk cerceve ceviri ciz cizgi cozunurluk cubuk deger degisen deneme denetle denge dilim dogru dogruluk dogrulama
    don donusum dosya dur durum duyarlilik duz egit egitim ekle ekleme eksik eleme en eslesme esik esit ev fark fotograf
    gercek gerekce getir goruntu gorunum goster gosterge grup guc gurultu guven guvenlik hata harita hazir hazirla hedef
    hepsi hiz icerik incele indir isim isle kapi kapsama karar karisim karsi karsilastir kart kat kaydet kayit kaynak kenar
    kere kes kesif kesim kimlik kirp kirpma kisa kisi klasor kok kol kontrast kontrol kopya kos kosul kosinus kucuk kullan
    kume kural liste metin mesgul model_adi neden nokta olasilik olcek olcu olcum oku onay onisleme onizleme oran orijinal
    ornek ornekler ortalama ortme ozellik ozet parca parlak parlaklik pay pencere puan puanla renk resim rastgele sahne sahte
    satir sayfa sayi secim sekil sertlik sinav sinif sinir sira skor skorla sonuc sorun soru sozluk sure surum sutun
    taban tahmin tarih tekrar telefon tema temiz toplam tur ust uretken uyari uygula uygulama uygun uzun varsayilan veri
    video_sayisi yanlis yapay yaz yazi yedek yeni yer yigin yogunluk yol yontem yukle yuzde zeka
""".split()) - {"don", "dur", "en", "ev", "kat", "kok", "kol", "kos", "kontrast", "model_adi", "pay", "tema", "tur", "sure",
                "yol", "oran", "model", "video_sayisi"}


def words(name):
    """split_name, SplitName ve split2name → kelimeler."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [w for w in re.split(r"[^A-Za-zÇĞİÖŞÜçğıöşü]+", spaced.lower()) if w]


def is_turkish(name):
    return not name.isascii() or any(w in TURKISH for w in words(name))


def python_files():
    return [p for d in CODE_DIRS for p in sorted((ROOT / d).rglob("*.py")) if ".venv" not in p.parts]


def defined_names(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            yield node.id, node.lineno
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.name, node.lineno
        elif isinstance(node, ast.arg):
            yield node.arg, node.lineno
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            yield node.attr, node.lineno
        elif isinstance(node, ast.Dict):                    # sözlük anahtarları: JSON alanları ve sütun adları
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.isidentifier():
                    yield key.value, key.lineno


def test_word_list_works():
    assert is_turkish("esik_yukle") and is_turkish("kartYap") and is_turkish("görüntü")
    assert not any(map(is_turkish, ("load_thresholds", "make_card", "KEYS", "X32")))


@pytest.mark.parametrize("path", python_files(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_python_names_are_english(path):
    found = [f"{name} (satır {line})" for name, line in defined_names(ast.parse(path.read_text(encoding="utf-8")))
             if is_turkish(name)]
    found += [path.name] if is_turkish(path.stem) else []
    assert not found, f"Türkçe ad: {', '.join(sorted(set(found)))}"


def test_site_files_are_english():
    files = [p for p in (ROOT / "realis").rglob("*") if p.is_file() and ".venv" not in p.parts]
    assert not [p.name for p in files if is_turkish(p.stem)]
    js = re.sub(r"/\*.*?\*/", "", (ROOT / "realis" / "page" / "site.js").read_text(encoding="utf-8"), flags=re.S)
    names = re.findall(r"\b(?:const|let|function)\s+([A-Za-z_$][\w$]*)", js)
    assert not [n for n in names if is_turkish(n)]


@pytest.mark.parametrize("folder", TABLE_DIRS)
def test_table_columns_are_english(folder):
    found = []
    for path in sorted((ROOT / folder).glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            header = next(csv.reader(f), [])
        found += [f"{path.name}: {c}" for c in header if is_turkish(c)]
        found += [path.name] if is_turkish(path.stem) else []
    assert not found
