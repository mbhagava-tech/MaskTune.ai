import re
import shutil
import yt_dlp
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse


class InstrumentalExtractor:
    def __init__(self):
        self.download_dir = Path("downloads")
        self.output_dir = Path("output")
        self.separated_dir = Path("separated")
        self.download_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)

    def clean_youtube_url(self, url):
        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        video_id = query.get("v", [None])[0]
        if not video_id:
            return url
        return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", urlencode({"v": video_id}), ""))

    def check_command(self, command):
        if shutil.which(command) is None:
            raise RuntimeError(f"{command} is not installed or not in PATH.")

    def download_audio(self, youtube_url):
        print("Downloading audio...")
        youtube_url = self.clean_youtube_url(youtube_url)
        ydl_opts = {"format": "bestaudio[ext=m4a]/bestaudio/best","outtmpl": str(self.download_dir / "%(id)s.%(ext)s"),"noplaylist": True,"quiet": False,"postprocessors": [{"key": "FFmpegExtractAudio","preferredcodec": "wav","preferredquality": "0"}]}
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=True)
            video_id = info["id"]
        wav_file = self.download_dir / f"{video_id}.wav"
        if not wav_file.exists():
            raise FileNotFoundError(f"WAV not found: {wav_file}")
        return wav_file

    def separate(self, wav_file):
        print("Extracting instrumental...")
        model_name = "mdx_extra_q"
        cmd = [sys.executable,"-m","demucs","--two-stems","vocals","-n",model_name,"--jobs","2",str(wav_file),]
        subprocess.run(cmd, check=True)
        instrumental = (self.separated_dir/model_name/wav_file.stem/"no_vocals.wav")
        if not instrumental.exists():
            raise FileNotFoundError(f"Instrumental not found: {instrumental}")
        return instrumental

    def convert_to_mp3(self, instrumental):
        print("Converting to MP3...")
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", instrumental.parent.name)
        output = self.output_dir / f"{safe_name}_instrumental.mp3"
        cmd = ["ffmpeg","-y","-i",str(instrumental),"-codec:a","libmp3lame","-qscale:a","2",str(output),]
        subprocess.run(cmd, check=True)
        return output

    def run(self, youtube_url):
        self.check_command("ffmpeg")
        wav = self.download_audio(youtube_url)
        instrumental = self.separate(wav)
        mp3 = self.convert_to_mp3(instrumental)
        print("\nDone!")
        print("Saved:", mp3)
        return mp3

if __name__ == "__main__":
    url = input("Enter YouTube URL:\n").strip()
    extractor = InstrumentalExtractor()
    try:
        extractor.run(url)
    except Exception as e:
        print("\nError:")
        print(e)