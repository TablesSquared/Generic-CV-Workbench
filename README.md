# Generic-CV-Thing V2

Standalone CV workbench and model factory. Spec: `SecondBallSaac/SideStuff/GenericCVRevamp/`.

## Prerequisites

- Python 3.11 or newer
- `ffmpeg` and `ffprobe` on `PATH` (test with `ffmpeg -version`)
- A browser (any modern one)

Pure-Python stack — Flask + Waitress + Pillow + imagehash + Typer. No compiled extensions, so Windows Smart App Control / WDAC does not block it.

## Install

Clone and install from source:

```bash
git clone https://github.com/TablesSquared/Generic-CV-V2.git
```

```bash
cd Generic-CV-V2
```

```bash
pip install -e .
```

For auto-labelling (OWLv2, LocateAnything-3B) also install the inference extras:

```bash
pip install -e .[inference]
```

This pulls `torch`, `transformers`, `accelerate`, `ultralytics`. Needs ~6 GB disk. Uses CUDA if available, falls back to CPU (slow).

### Pre-download the built-in models (optional, one-time)

So the first **Run** button click doesn't stall on a download:

```bash
python -m gcv pull
```

Downloads OWLv2 (~1.5 GB) and LocateAnything-3B (~6 GB) into the Hugging Face cache (`~/.cache/huggingface/hub/`). Already-cached models are skipped.

Pull specific models:

```bash
python -m gcv pull google/owlv2-base-patch16-ensemble some/other-repo
```

For a strict no-network guarantee at runtime, set `HF_HUB_OFFLINE=1` before `gcv serve`.

Optional — use a virtualenv:

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

Then `pip install -e .` inside it.

## Run

```bash
python -m gcv serve
```

Default: `http://127.0.0.1:8000`, served by waitress on 8 threads.

> **Windows note.** The `gcv` entry-point script (`gcv.exe` in `Scripts/`) is blocked by Smart App Control on some systems because pip's generated .exe wrappers aren't signed. Use `python -m gcv` instead; it works identically. If SAC is off on your machine, `gcv serve` also works.

Options:

```bash
python -m gcv serve --port 9000
```

```bash
python -m gcv serve --host 0.0.0.0
```

```bash
python -m gcv serve --debug
```

`--debug` uses Flask's dev server with auto-reload instead of waitress.

Data lives in a `projects/` folder under the current working directory by default. Override with `--data-dir <path>`:

```bash
python -m gcv serve --data-dir D:/gcv-data
```

## Workflow

1. Open `http://127.0.0.1:8000` in a browser.
2. **Label tab** — drop a video (≤ 60 s MP4/MOV/MKV) into the drop zone, or click **Choose file**. The server transcodes it to H.264 and extracts frames at 10 fps.
3. Add a class in the right panel (type a name, press Enter).
4. Click and drag on the video to draw a box. Drag corners to resize, drag inside to move.
5. Save is automatic (debounced 300 ms). The header shows `saving…` → `saved`.
6. Step through frames and keep annotating.
7. Click **Export COCO** on the right panel to download a zip containing `annotations.json` + referenced frames as JPEGs.

### Keyboard shortcuts

| Key | Action |
|---|---|
| `Space` | Play / pause |
| `←` `→` | Step one frame |
| `Shift + ← →` | Step ten frames |
| `1`–`9` | Pick that class |
| `Backspace` / `Delete` | Delete the selected box |

### Datasets tab

Lists every project. **Open** reloads a project back into the Label tab. **Export** downloads its COCO zip. **Delete** removes the project folder (irreversible).

### Auto-label (M3)

Right panel → **Auto-label** section:

1. Add the classes you want detected (names become prompts).
2. Pick a model.
3. Pick a confidence threshold and merge/replace mode.
4. Click **Run**. The server runs the model on every extracted frame and merges boxes back into the timeline.

Merge mode preserves manual boxes; replace mode wipes everything and starts fresh. Needs `[inference]` extras installed.

#### Built-in models

- **OWLv2** (`google/owlv2-large-patch14-ensemble`) — open-vocabulary, your class names become the prompts. Auto-downloads from HF on first run (~1.5 GB).
- **NVIDIA LocateAnything-3B** — generative VLM, open-vocabulary. Slow but very expressive.

#### Your own models

Drop Ultralytics YOLO `.pt` files into the `models/` folder (or wherever `--models-dir` points). Each file appears as a `YOLO · <filename>` entry in the model dropdown. Boxes are mapped to project classes by **class-name match** (case-insensitive) — so add a project class with the same name as the one the model was trained on. Detections whose class has no matching project class are silently skipped.

```
Generic-CV-Thing-V2/
├── models/                       # drop .pt files here
│   ├── can_detector_v3.pt
│   └── parts_yolov11n.pt
├── projects/                     # auto-created per uploaded video
└── exports/                      # every COCO export persisted here (<project>_<timestamp>.zip)
```

Override folders with `--models-dir`, `--data-dir`, `--exports-dir` or env `GCV_MODELS_DIR`, `GCV_DATA_DIR`, `GCV_EXPORTS_DIR`.

### Open folders from the UI

Header → **📁 projects / 📁 models / 📁 exports** buttons open the respective folder in your OS file manager (Explorer on Windows, Finder on macOS, xdg-open on Linux). Works because the server runs on the same machine as your browser.

## Status

Shipped: M0–M3. Not yet wired up:

- M4 — pHash dedup slider on export
- M5 — Train tab (Ultralytics YOLO, live loss/mAP)
- M6 — Convert tab (ONNX + Hailo HEF + IMX500 `.rpk`)

Full spec in the SecondBallSaac vault at `SideStuff/GenericCVRevamp/`.

## Stop the server

`Ctrl+C` in the terminal that `gcv serve` runs in. If running headless, find the `python.exe` process on port 8000 and kill it.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ffmpeg/ffprobe not found on PATH` | Install ffmpeg and ensure both are on PATH |
| Upload fails with `video too long` | Re-encode or trim to ≤ 60 seconds |
| Server runs but UI stuck on blank screen | Hard-refresh (`Ctrl+Shift+R`) to bust the JS cache |
| `gcv.exe` blocked by Application Control / `ResourceUnavailable` | Use `python -m gcv serve` instead — avoids the generated .exe wrapper |
| Smart App Control blocks something after a dep upgrade | This stack avoids compiled Python extensions; if it reappears, you upgraded into one — pin it back |
