"""G3-W yolları. İşçi süreçlerinde model paketlerini yüklemez."""
from src.config import ROOT, load_config

_cfg = load_config()
_paths = _cfg["paths"]
DATA = _cfg["data_root"]
RESULTS = _paths["results"] / "g3w"
FEATURES = _paths["features"] / "g3w"
MAIN_FEATURES = _paths["features"] / "dinov3_l16" / "rc256"
SPLITS = ROOT / "configs" / "splits"
G3_PARAMS = _paths["results"] / "g2_g3" / "params_g3.npz"
G4_DIR = _paths["results"] / "g4" / "full"

REDDIT_PARQUET = _paths["reddit_parquet"]
OPENFAKE_DIR = _paths["openfake_core"]
FODB_ZIP = _paths["fodb_zip"]
OWN_PHOTOS = _paths["own_photos"]
GENIMAGE = _paths["genimage_pool"]
