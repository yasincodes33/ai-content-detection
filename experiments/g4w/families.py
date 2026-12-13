"""G4-W'nin üretken model aileleri (§8.41).

Model adı → aile; eşleşmeyen ad None (eğitime girmez, sınavda "bilinmeyen aile").
"""
import re

FAMILIES = ("OpenAI", "Google", "Flux", "Stable Diffusion", "Midjourney",
            "Ideogram", "HiDream", "Qwen", "Reve", "Meta")

# Sıra önemli: ilk eşleşen kural kazanır.
RULES = (
    ("Meta", r"muse"),
    ("Reve", r"^reve"),
    ("Qwen", r"qwen"),
    ("HiDream", r"hidream"),
    ("Ideogram", r"ideogram"),
    ("Midjourney", r"midjourney"),
    ("OpenAI", r"gpt[- ]image|dall-?e"),
    ("Google", r"imagen|nano[- ]banana"),
    ("Flux", r"flux|chroma"),
    ("Stable Diffusion", r"^sd|stable[- ]diffusion|sdxl|realvis|juggernaut|dreamshaper|epicdream|cyberrealistic|"
                         r"pony|animagine|novaanime|noobai|one-obsession|realistic_vision|illustrious"),
)

# Sınavda sürümü eğitimde de olanlar (§8.41); kalan bilinen aile modelleri "yeni sürüm".
SEEN_VERSIONS = {"ideogram/v4.5", "hidream-o1-image", "meta/muse-image", "google/nano-banana-2.1",
                 "nano-banana-pro", "flux.2-klein-9b"}
VIDEO_MODELS = {"veo-3", "wan-video-2.5", "sora-2"}


def family_of(model) -> str | None:
    name = str(model).lower()
    for family, pattern in RULES:
        if re.search(pattern, name):
            return family
    return None
