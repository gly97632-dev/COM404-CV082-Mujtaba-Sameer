"""Fetch the credited 224-pixel mirror of MWD (original data: Ajayi, 2018)."""
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
URL = "https://codeload.github.com/PerceptiLabs/Weather-Analysis/zip/ad78ac8fcf1b1aae229ca6e5310aa75b06783787"

if __name__ == "__main__":
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    archive = data / "weather_mirror.zip"
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            parts = Path(name).parts
            if len(parts) == 3 and parts[1] in {"cloud", "rain", "shine", "sunrise"} and name.lower().endswith((".jpg", ".jpeg", ".png")):
                target = data / parts[1] / parts[2]
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(z.read(name))
    archive.unlink()
    print("Images downloaded into data/.")
