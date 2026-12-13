"""G3-W yolları. Hafif tutulur: özellik çıkarımının işçi süreçleri de içe aktarır."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent
RESULTS = ROOT / "results" / "g3w"
FEATURES = ROOT / "features" / "g3w"
MAIN_FEATURES = ROOT / "features" / "dinov3_l16" / "rc256"
SPLITS = ROOT / "configs" / "splits"
G3_PARAMS = ROOT / "results" / "g2_g3" / "params_g3.npz"
G4_DIR = ROOT / "results" / "g4" / "full"

REDDIT_PARQUET = DATA / "OpenFake_reddit" / "reddit" / "test-00000-of-00005.parquet"
OPENFAKE_DIR = DATA / "OpenFake_core"
FODB_ZIP = DATA / "FODB" / "part01.zip"
OWN_PHOTOS = DATA / "Kendi Fotoğraflarım"
GENIMAGE = DATA / "GenImage"
