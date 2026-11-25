# AI VideoClipper

Local pipeline that turns a YouTube video into short-form clips with burn-in subtitles and social-media metadata. Everything runs on your machine: **yt-dlp** for download, **FFmpeg** for media, **MLX Whisper** for transcription (Apple Silicon), and **Ollama** for moment selection + captions.

> **Platform:** macOS (Apple Silicon recommended). Subtitle burn-in uses a Swift rasterizer, so macOS + Swift are required for the full pipeline.

---

## What it does

1. Downloads an authorized YouTube video  
2. Extracts audio and transcribes it with MLX Whisper  
3. Asks a local Ollama text model to pick 15–60s highlight moments (long videos are split into ~10‑minute transcript chunks so a 4–5 hour source still works)  
4. Optionally uses a local vision model to score gameplay/visual interest  
5. Renders vertical/short clips with FFmpeg  
6. Burns native subtitles onto the finals  
7. Generates titles, descriptions, hashtags, and keywords for social posts  

Artifacts for each run land under `output/runs/<run_id>/`.

---

## Prerequisites

Install these **system tools** before Python packages:

| Tool | Why | Install (Homebrew) |
|------|-----|--------------------|
| Python 3.11+ | Runtime | `brew install python` |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | YouTube download | `brew install yt-dlp` |
| [FFmpeg](https://ffmpeg.org/) | Audio extract, clip cut, encode | `brew install ffmpeg` |
| [Ollama](https://ollama.com/) | Local LLM + vision | `brew install ollama` |
| Xcode Command Line Tools / Swift | Subtitle PNG rasterizer | `xcode-select --install` |

Verify:

```bash
python3 --version
yt-dlp --version
ffmpeg -version | head -1
ollama --version
swift --version
```

### Ollama models

Start the Ollama service (if it is not already running):

```bash
ollama serve
```

In another terminal, pull the models the pipeline expects:

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5vl:3b
```

Confirm they are available:

```bash
ollama list
```

You should see both `qwen2.5:3b` and `qwen2.5vl:3b`.

---

## Setup (step by step)

### 1. Clone the repository

```bash
git clone https://github.com/little-douma/AI-VideoClipper.git
cd AI-VideoClipper
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows (unsupported for full subtitle path, but for reference):

```bash
.venv\Scripts\activate
```

### 3. Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Notes:

- `mlx` / `mlx-whisper` target **Apple Silicon**. First transcription may download the Whisper weights from Hugging Face.
- Keep the venv activated for every command below.

### 4. (Optional) Run unit tests

```bash
python -m unittest discover -s tests -v
```

---

## Run the full pipeline

From the project root, with the venv active and Ollama running:

```bash
python -m app.pipeline "https://www.youtube.com/watch?v=VIDEO_ID"
```

Example:

```bash
python -m app.pipeline "https://www.youtube.com/watch?v=RtghspIPQeU"
```

### What you get

Each run creates a folder like:

```text
output/runs/<run_id>/
  downloads/                  # copied/linked source video for the run
  transcript.json             # Whisper transcript + word timings
  clips_plan.json             # selected moments
  clips/                      # cut clips (no subtitles)
  clips_report.json           # render report
  final/                      # subtitled finals (clip_01.mp4, …)
  social_media_content.json   # titles, captions, hashtags, keywords
  run_report.json             # stage-by-stage status
```

Live logs also append to `logs/app.log`.

### Expected runtime

Depends on video length, disk speed, and whether models are cached.

- **~10–15 minute video:** often **15–40 minutes** end to end  
- **Multi-hour / up to ~4–5 hours:** transcription dominates; moment selection runs **per ~10‑minute chunk** (not one giant Ollama prompt), then merges the best highlights. Plan for **hours**, not minutes, and keep plenty of free disk for the download + renders.

Ollama timeouts alone are not the long-video strategy — chunking keeps each model call bounded while still covering the full timeline.

### Resume from local artifacts

If a stage already finished, you can resume without re-downloading:

```bash
python -m app.pipeline \
  --source-video path/to/video.mp4 \
  --transcript path/to/transcript.json \
  --clips-plan path/to/clips_plan.json \
  --clips-dir path/to/clips \
  --final-dir path/to/final
```

Use `--help` for every flag:

```bash
python -m app.pipeline --help
```

---

## Smaller entry points

Useful when debugging a single stage:

| Command | Purpose |
|---------|---------|
| `python -m app.main "URL"` | Download + transcribe only |
| `python -m app.moment_selector` | Build a clips plan from an existing transcript |
| `python -m app.clip_renderer` | Render clips from a plan |
| `python -m app.subtitle_generator` | Burn subtitles onto rendered clips |
| `python -m app.social_generator` | Generate social metadata JSON |
| `python -m app.clean` | Clear generated downloads, runs, logs, temp, caches |

Defaults for the stage CLIs point at files under `output/` (see each module’s argparse help).

### Clear generated files

After a run (or when disk is tight), wipe local artifacts without touching source code or `.venv`:

```bash
python -m app.clean
```

This empties `downloads/`, `output/` (including `output/runs/`), `temp/`, and `logs/`, restores `.gitkeep` placeholders, and removes `__pycache__` / `.pytest_cache` under the repo. Pass `--keep-caches` to leave Python caches alone.

---

## Project layout

```text
AI-VideoClipper/
├── app/
│   ├── pipeline.py              # Full orchestrator (preferred entry)
│   ├── main.py                  # Download + transcribe only
│   ├── downloader.py            # yt-dlp wrapper
│   ├── audio_extractor.py
│   ├── transcriber.py           # MLX Whisper
│   ├── moment_selector.py       # Ollama clip picking
│   ├── content_analyzer.py      # Frame extract + vision scoring
│   ├── clip_renderer.py
│   ├── subtitle_generator.py
│   ├── subtitle_rasterizer.swift
│   ├── social_generator.py
│   ├── clean.py                 # Clear generated artifacts
│   └── utils.py
├── tests/
├── downloads/                   # Local downloads (gitignored)
├── output/                      # Run artifacts (gitignored)
├── temp/                        # Scratch files (gitignored)
├── logs/                        # app.log (gitignored)
├── config/
├── requirements.txt
└── README.md
```

---

## Troubleshooting

**`yt-dlp was not found on PATH`**  
Install yt-dlp and reopen the terminal: `brew install yt-dlp`.

**`Download already exists`**  
The downloader refuses to overwrite. Delete the matching file under `downloads/` (or the run’s downloads folder) and retry.

**Ollama connection / timeout errors**  
Ensure `ollama serve` is running and models are pulled (`ollama list`). For long videos the selector chunks the transcript (~10 minutes each); a single timed-out chunk is skipped and the run continues. If every chunk fails, free RAM/CPU and resume from the saved transcript.

**`Swift is required for native subtitle rasterization`**  
Install Xcode Command Line Tools: `xcode-select --install`.

**Pipeline status `incomplete`**  
The media stages succeeded, but social metadata quality checks (hashtags/keywords/profanity filters) flagged gaps. Check `run_report.json` and `social_media_content.json` for warnings. Clips under `final/` are still usable.

**Pipeline status `failed` mid-subtitles**  
Inspect `logs/app.log` and the run’s `run_report.json`. Re-run with `--source-video`, `--transcript`, `--clips-plan`, and `--clips-dir` pointing at the completed artifacts to skip earlier stages.

**Disk space**  
Source videos and rendered clips can use several GB. Clear them with `python -m app.clean` when finished.

---

## Legal / usage notes

Only process videos you have the right to download and reuse. Respect YouTube’s Terms of Service and copyright law. This project is intended for authorized / personal local workflows.

---

## License

Add a license of your choice if you plan to publish the repository publicly.
