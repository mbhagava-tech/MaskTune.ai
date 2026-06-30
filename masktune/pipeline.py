import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from typing import Dict, Optional, Tuple

import gradio as gr
import librosa
import numpy as np
import soundfile as sf
import torch
from audiocraft.data.audio import audio_write
from audiocraft.models import MusicGen
from pydub import AudioSegment

from .config import (
    APP_DIR,
    AUDIO_CACHE,
    GENRE_PROMPTS,
    HUMAN_RATINGS_LOG,
    MAX_FILE_SIZE_MB,
    MIN_SECONDS,
    MAX_SECONDS,
    METRICS_LOG,
    MODEL_CACHE,
    MODEL_NAME,
    STYLE_CACHE,
    TARGET_SR,
    URL_CACHE,
)


def safe_progress(progress: Optional[gr.Progress], value: float, desc: str) -> None:
    if progress is None:
        return

    try:
        progress(value, desc=desc)
    except Exception:
        # Progress updates should never break the generation pipeline.
        pass


def format_elapsed(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    minutes, remaining_seconds = divmod(total_seconds, 60)
    return f"{minutes}m {remaining_seconds:02d}s"


def configure_runtime() -> None:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    else:
        # Maximise CPU parallelism for faster inference on CPU.
        # Both calls must happen before PyTorch initialises its thread pool;
        # wrap in try/except in case the pool is already running (e.g. hot-reload).
        cpu_count = os.cpu_count() or 4
        try:
            torch.set_num_threads(cpu_count)
        except RuntimeError:
            pass
        try:
            torch.set_num_interop_threads(max(1, cpu_count // 2))
        except RuntimeError:
            pass


def check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg is required. Install FFmpeg and ensure it is available on PATH.")


def is_url(value: Optional[str]) -> bool:
    return bool(value and re.match(r"^https?://", value.strip(), re.I))


def safe_path(prefix: str, suffix: str = ".wav") -> str:
    return str(APP_DIR / f"{prefix}_{uuid.uuid4().hex[:12]}{suffix}")


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_upload(path: str) -> None:
    size_mb = os.path.getsize(path) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise RuntimeError(f"File is {size_mb:.1f} MB. Limit is {MAX_FILE_SIZE_MB} MB.")


def download_youtube_audio(url: str) -> str:
    check_ffmpeg()
    key = hash_text(url.strip())

    if key in URL_CACHE and os.path.exists(URL_CACHE[key]):
        return URL_CACHE[key]

    output_template = str(APP_DIR / f"yt_{uuid.uuid4().hex[:12]}.%(ext)s")
    output_wav = safe_path("youtube")

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--extract-audio",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "--postprocessor-args",
        f"ffmpeg:-t {MAX_SECONDS}",
        "-o",
        output_template,
        url.strip(),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)

    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp failed:\n{result.stderr[-1200:]}")

    files = sorted(APP_DIR.glob("yt_*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise RuntimeError("YouTube download completed, but no WAV file was produced.")

    shutil.move(str(files[0]), output_wav)
    URL_CACHE[key] = output_wav
    return output_wav


def convert_to_wav(path: str) -> str:
    check_ffmpeg()
    validate_upload(path)

    key = hash_file(path)
    if key in AUDIO_CACHE and os.path.exists(AUDIO_CACHE[key]):
        return AUDIO_CACHE[key]

    output = safe_path("converted")

    try:
        audio = AudioSegment.from_file(path)
        audio = audio[: MAX_SECONDS * 1000]
        audio = audio.set_channels(1)
        audio = audio.set_frame_rate(TARGET_SR)
        audio.export(output, format="wav")
    except Exception as exc:
        raise RuntimeError(f"Audio conversion failed: {exc}") from exc

    AUDIO_CACHE[key] = output
    return output


def resolve_audio(upload_path: Optional[str], url: Optional[str], label: str) -> str:
    if upload_path:
        return convert_to_wav(upload_path)

    if is_url(url):
        return download_youtube_audio(url)

    raise RuntimeError(f"Provide uploaded audio or a valid YouTube URL for {label}.")


def preprocess_audio(path: str, duration: int) -> Tuple[str, np.ndarray]:
    key = f"{hash_file(path)}_{duration}"

    if key in AUDIO_CACHE and os.path.exists(AUDIO_CACHE[key]):
        y, _ = librosa.load(AUDIO_CACHE[key], sr=TARGET_SR, mono=True)
        return AUDIO_CACHE[key], y.astype(np.float32)

    y, _ = librosa.load(path, sr=TARGET_SR, mono=True, duration=duration)

    if y.size == 0:
        raise RuntimeError("Audio file is empty or unreadable.")

    y, _ = librosa.effects.trim(y, top_db=25)

    if len(y) < TARGET_SR:
        raise RuntimeError("Audio is too short after trimming silence.")

    y = librosa.util.normalize(y).astype(np.float32)

    output = safe_path("preprocessed")
    sf.write(output, y, TARGET_SR)

    AUDIO_CACHE[key] = output
    return output, y


def extract_audio_descriptors(y: np.ndarray) -> Dict:
    tempo, _ = librosa.beat.beat_track(y=y, sr=TARGET_SR)

    mel = librosa.feature.melspectrogram(y=y, sr=TARGET_SR)
    chroma = librosa.feature.chroma_cqt(y=y, sr=TARGET_SR)
    mfcc = librosa.feature.mfcc(y=y, sr=TARGET_SR, n_mfcc=20)
    centroid = librosa.feature.spectral_centroid(y=y, sr=TARGET_SR)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=TARGET_SR)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)

    return {
        "tempo": float(np.asarray(tempo).item()),
        "mel_mean": np.mean(mel, axis=1),
        "chroma_mean": np.mean(chroma, axis=1),
        "mfcc_mean": np.mean(mfcc, axis=1),
        "spectral_centroid": float(np.mean(centroid)),
        "spectral_rolloff": float(np.mean(rolloff)),
        "zero_crossing_rate": float(np.mean(zcr)),
        "rms_energy": float(np.mean(rms)),
    }


def describe_reference_track(reference_path: str) -> str:
    key = hash_file(reference_path)

    if key in STYLE_CACHE:
        return STYLE_CACHE[key]

    y, _ = librosa.load(reference_path, sr=TARGET_SR, mono=True, duration=MAX_SECONDS)
    features = extract_audio_descriptors(y)

    tempo = features["tempo"]
    centroid = features["spectral_centroid"]
    rolloff = features["spectral_rolloff"]
    zcr = features["zero_crossing_rate"]
    rms = features["rms_energy"]

    tempo_desc = "slow" if tempo < 85 else "mid-tempo" if tempo < 125 else "upbeat"
    brightness = "bright" if centroid > 2400 else "warm and dark" if centroid < 1400 else "balanced"
    density = "dense and layered" if rms > 0.08 else "sparse and delicate"
    attack = "crisp and percussive" if zcr > 0.08 else "smooth and legato"
    texture = "wide high-frequency texture" if rolloff > 7000 else "rounded acoustic texture"

    description = (
        f"{tempo_desc}, {brightness}, {density}, {attack}, {texture}. "
        f"Transfer instrumentation, timbre, arrangement density, and rhythmic feel while preserving melody."
    )

    STYLE_CACHE[key] = description
    return description


def build_reference_prompt(reference_description: str, user_prompt: str) -> str:
    prompt = (
        f"Reference-guided audio transformation. "
        f"Reference characteristics: {reference_description}. "
        f"{user_prompt or ''} "
        f"Preserve the source melody, rhythm, and structure. Transform only the instrumentation, timbre, texture, "
        f"and production style. Do not add new musical ideas, extra sections, countermelodies, or vocals. "
        f"High-quality music generation."
    )
    return " ".join(prompt.split())


def build_genre_prompt(genre: str, user_prompt: str) -> str:
    genre_text = GENRE_PROMPTS.get(genre, "")
    prompt = (
        f"{genre_text}. {user_prompt or ''} "
        f"Keep the original melody, rhythm, harmony, and structure. Re-orchestrate the existing material instead of "
        f"adding new sections or extra musical ideas. No countermelodies, intros, outros, or unrelated "
        f"instrumentation. Clean mix, coherent structure, high-quality music generation."
    )
    return " ".join(prompt.split())


def get_model() -> MusicGen:
    if MODEL_NAME not in MODEL_CACHE:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        MODEL_CACHE[MODEL_NAME] = MusicGen.get_pretrained(MODEL_NAME, device=device)

    return MODEL_CACHE[MODEL_NAME]


def generate_music(
    source_audio: np.ndarray,
    prompt: str,
    duration: int,
    temperature: float,
    top_k: int,
    cfg_coef: float,
    progress: Optional[gr.Progress] = None,
) -> Tuple[str, Dict]:
    safe_progress(progress, 0.45, "Loading MusicGen model")

    model = get_model()

    model.set_generation_params(
        duration=int(duration),
        temperature=float(temperature),
        top_k=int(top_k),
        cfg_coef=float(cfg_coef),
    )

    melody = torch.from_numpy(source_audio).float().unsqueeze(0).unsqueeze(0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.perf_counter()
    last_progress = {"time": start, "fraction": 0.0, "minute": -1}

    def progress_callback(generated_tokens: int, total_tokens: int) -> None:
        if total_tokens <= 0:
            return

        fraction = float(np.clip(generated_tokens / total_tokens, 0.0, 1.0))
        now = time.perf_counter()
        elapsed = now - start
        percent_complete = int(round(fraction * 100))
        current_minute = int(elapsed // 60)

        should_emit = (
            fraction >= 1.0
            or fraction - last_progress["fraction"] >= 0.05
            or now - last_progress["time"] >= 15.0
            or (device == "cpu" and current_minute > last_progress["minute"])
        )
        if not should_emit:
            return

        progress_value = 0.55 + (0.29 * fraction)
        if fraction > 0:
            estimated_total = elapsed / fraction
            eta = max(0.0, estimated_total - elapsed)
            desc = (
                f"Running generation on {device.upper()}: {percent_complete}% complete, "
                f"elapsed {format_elapsed(elapsed)}, ETA {format_elapsed(eta)}"
            )
        else:
            desc = f"Running generation on {device.upper()}: warming up model"

        safe_progress(progress, progress_value, desc)
        last_progress["time"] = now
        last_progress["fraction"] = fraction
        last_progress["minute"] = current_minute

    model.set_custom_progress_callback(progress_callback)

    if device == "cuda":
        safe_progress(progress, 0.55, "Running mixed-precision generation on GPU")
    else:
        safe_progress(
            progress,
            0.55,
            f"Running generation on CPU for {int(duration)}s of audio. First update appears once token generation starts.",
        )

    with torch.inference_mode():
        try:
            if torch.cuda.is_available():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    generated = model.generate_with_chroma(
                        descriptions=[prompt],
                        melody_wavs=melody,
                        melody_sample_rate=TARGET_SR,
                        progress=True,
                    )
            else:
                generated = model.generate_with_chroma(
                    descriptions=[prompt],
                    melody_wavs=melody,
                    melody_sample_rate=TARGET_SR,
                    progress=True,
                )
            melody_conditioned = True
        except (IndexError, ValueError, RuntimeError):
            safe_progress(progress, 0.60, "Retrying with prompt-only generation fallback")
            generated = model.generate(descriptions=[prompt], progress=True)
            melody_conditioned = False
        finally:
            model.set_custom_progress_callback(None)

    if generated is None or len(generated) == 0:
        raise RuntimeError("Music generation returned no audio output. Try a shorter duration or different source audio.")

    latency = time.perf_counter() - start

    output_base = str(APP_DIR / f"generated_{uuid.uuid4().hex[:12]}")

    safe_progress(progress, 0.85, "Writing generated audio")

    audio_write(output_base, generated[0].cpu(), model.sample_rate, strategy="loudness")

    return output_base + ".wav", {
        "generation_latency_seconds": round(latency, 3),
        "device": device,
        "mixed_precision_inference": bool(torch.cuda.is_available()),
        "melody_conditioned_generation": melody_conditioned,
        "model": MODEL_NAME,
        "requested_duration_seconds": int(duration),
        "audio_representation": "EnCodec-based AudioCraft neural audio tokens",
    }


def match_length(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = min(len(a), len(b))
    return a[:n], b[:n]


def wet_dry_blend(source_path: str, generated_path: str, wet: float) -> str:
    src, _ = librosa.load(source_path, sr=TARGET_SR, mono=True)
    gen, _ = librosa.load(generated_path, sr=TARGET_SR, mono=True)

    src, gen = match_length(src, gen)
    wet = float(np.clip(wet, 0.0, 1.0))

    mixed = ((1.0 - wet) * src) + (wet * gen)
    mixed = librosa.util.normalize(mixed)

    output = safe_path("blend")
    sf.write(output, mixed, TARGET_SR)

    return output


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def compute_snr(source: np.ndarray, generated: np.ndarray) -> float:
    source, generated = match_length(source, generated)
    noise = source - generated

    signal_power = np.mean(source ** 2) + 1e-8
    noise_power = np.mean(noise ** 2) + 1e-8

    return float(10 * np.log10(signal_power / noise_power))


def evaluate_audio(source_path: str, generated_path: str) -> Dict:
    src, _ = librosa.load(source_path, sr=TARGET_SR, mono=True)
    gen, _ = librosa.load(generated_path, sr=TARGET_SR, mono=True)

    src, gen = match_length(src, gen)

    src_features = extract_audio_descriptors(src)
    gen_features = extract_audio_descriptors(gen)

    mel_similarity = cosine_similarity(src_features["mel_mean"], gen_features["mel_mean"])
    chroma_alignment = cosine_similarity(src_features["chroma_mean"], gen_features["chroma_mean"])

    source_tempo = src_features["tempo"]
    generated_tempo = gen_features["tempo"]

    tempo_preservation = max(
        0.0,
        1.0 - abs(source_tempo - generated_tempo) / max(source_tempo, 1.0),
    )

    snr = compute_snr(src, gen)
    normalized_snr = float(np.clip((snr + 10) / 40, 0.0, 1.0))

    overall_score = (
        0.35 * mel_similarity
        + 0.30 * chroma_alignment
        + 0.25 * tempo_preservation
        + 0.10 * normalized_snr
    )

    return {
        "mel_spectrogram_similarity": round(float(mel_similarity), 4),
        "chroma_feature_alignment": round(float(chroma_alignment), 4),
        "tempo_preservation": round(float(tempo_preservation), 4),
        "snr_db": round(float(snr), 2),
        "overall_quality_score": round(float(overall_score), 4),
        "source_tempo_bpm": round(float(source_tempo), 2),
        "generated_tempo_bpm": round(float(generated_tempo), 2),
    }


def log_metrics(metrics: Dict) -> None:
    with open(METRICS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(metrics) + "\n")


def cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reference_guided_workflow(
    source_upload,
    source_url,
    reference_upload,
    reference_url,
    user_prompt,
    duration,
    wet_mix,
    temperature,
    top_k,
    cfg_coef,
    progress=gr.Progress(track_tqdm=False),
):
    try:
        stage = "initializing"
        safe_progress(progress, 0.02, "Starting reference-guided workflow")
        pipeline_start = time.perf_counter()
        duration_seconds = max(MIN_SECONDS, min(int(duration), MAX_SECONDS))

        stage = "resolving input audio"
        safe_progress(progress, 0.08, "Resolving source and reference audio")
        source_raw = resolve_audio(source_upload, source_url, "source audio")
        reference_raw = resolve_audio(reference_upload, reference_url, "reference audio")

        stage = "preprocessing source audio"
        safe_progress(progress, 0.18, "Preprocessing source audio")
        source_path, source_audio = preprocess_audio(source_raw, duration_seconds)
        stage = "preprocessing reference audio"
        safe_progress(progress, 0.26, "Preprocessing reference audio")
        reference_path, _ = preprocess_audio(reference_raw, duration_seconds)

        stage = "analyzing reference style"
        safe_progress(progress, 0.34, "Analyzing reference style")
        reference_description = describe_reference_track(reference_path)
        stage = "building prompt"
        safe_progress(progress, 0.40, "Building transformation prompt")
        prompt = build_reference_prompt(reference_description, user_prompt)

        stage = "generating transformed audio"
        generated_path, runtime_metrics = generate_music(
            source_audio=source_audio,
            prompt=prompt,
            duration=duration_seconds,
            temperature=temperature,
            top_k=top_k,
            cfg_coef=cfg_coef,
            progress=progress,
        )

        stage = "blending output"
        safe_progress(progress, 0.90, "Blending generated audio with source")
        final_path = wet_dry_blend(source_path, generated_path, wet_mix)
        stage = "evaluating output"
        safe_progress(progress, 0.95, "Computing quality metrics")
        evaluation = evaluate_audio(source_path, final_path)

        metrics = {
            "workflow": "reference_guided_audio_conversion",
            "total_pipeline_latency_seconds": round(time.perf_counter() - pipeline_start, 3),
            **runtime_metrics,
            **evaluation,
        }

        log_metrics(metrics)
        cleanup_memory()

        safe_progress(progress, 1.0, "Reference workflow complete")

        return final_path, generated_path, prompt, json.dumps(metrics, indent=2)

    except Exception as exc:
        cleanup_memory()
        safe_progress(progress, 1.0, "Reference workflow failed")
        raise gr.Error(f"Reference workflow failed during {stage}: {exc}")


def genre_workflow(
    source_upload,
    source_url,
    genre,
    user_prompt,
    duration,
    wet_mix,
    temperature,
    top_k,
    cfg_coef,
    progress=gr.Progress(track_tqdm=False),
):
    try:
        stage = "initializing"
        safe_progress(progress, 0.02, "Starting genre workflow")
        pipeline_start = time.perf_counter()
        duration_seconds = max(MIN_SECONDS, min(int(duration), MAX_SECONDS))

        stage = "resolving source audio"
        safe_progress(progress, 0.10, "Resolving source audio")
        source_raw = resolve_audio(source_upload, source_url, "source audio")
        stage = "preprocessing source audio"
        safe_progress(progress, 0.22, "Preprocessing source audio")
        source_path, source_audio = preprocess_audio(source_raw, duration_seconds)

        stage = "building genre prompt"
        safe_progress(progress, 0.32, "Building genre prompt")
        prompt = build_genre_prompt(genre, user_prompt)

        stage = "generating transformed audio"
        generated_path, runtime_metrics = generate_music(
            source_audio=source_audio,
            prompt=prompt,
            duration=duration_seconds,
            temperature=temperature,
            top_k=top_k,
            cfg_coef=cfg_coef,
            progress=progress,
        )

        stage = "blending output"
        safe_progress(progress, 0.90, "Blending generated audio with source")
        final_path = wet_dry_blend(source_path, generated_path, wet_mix)
        stage = "evaluating output"
        safe_progress(progress, 0.95, "Computing quality metrics")
        evaluation = evaluate_audio(source_path, final_path)

        metrics = {
            "workflow": "prompt_driven_genre_manipulation",
            "total_pipeline_latency_seconds": round(time.perf_counter() - pipeline_start, 3),
            **runtime_metrics,
            **evaluation,
        }

        log_metrics(metrics)
        cleanup_memory()

        safe_progress(progress, 1.0, "Genre workflow complete")

        return final_path, generated_path, prompt, json.dumps(metrics, indent=2)

    except Exception as exc:
        cleanup_memory()
        safe_progress(progress, 1.0, "Genre workflow failed")
        raise gr.Error(f"Genre workflow failed during {stage}: {exc}")


def save_human_rating(rating, notes, prompt):
    payload = {
        "timestamp": time.time(),
        "rating": int(rating),
        "notes": notes,
        "prompt": prompt,
    }

    with open(HUMAN_RATINGS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")

    return "Human evaluation saved."
