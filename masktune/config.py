import tempfile
from pathlib import Path

APP_DIR = Path(tempfile.gettempdir()) / "masktune"
APP_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SR = 32000
MIN_SECONDS = 10
MAX_SECONDS = 120
DEFAULT_DURATION_SECONDS = 20
MAX_FILE_SIZE_MB = 80
MODEL_NAME = "facebook/musicgen-melody"

GENRE_PROMPTS = {
    "Chiptune": "8-bit chiptune with square wave synths, arpeggios, retro game console drums, bright melodic hooks",
    "Orchestra": "cinematic instrumental, epic orchestral cover of the original track, deep percussive impacts, spacious reverb, high-quality production, warm orchestral mix",
    "R&B": "smooth R&B production with warm electric piano, deep bass, soft drums, soulful groove",
    "Rap": "modern hip-hop instrumental with punchy drums, 808 bass, rhythmic melodic loop, clean mix",
}

MODEL_CACHE = {}
AUDIO_CACHE = {}
URL_CACHE = {}
STYLE_CACHE = {}

METRICS_LOG = APP_DIR / "masktune_metrics.jsonl"
HUMAN_RATINGS_LOG = APP_DIR / "human_ratings.jsonl"
