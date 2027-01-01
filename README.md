# Generic-CV-Workbench

A local web workbench for labelling video frames and exporting object-detection datasets. The Python package and command are called `gcv`.

**Status:** ongoing development. Labelling, dataset management and COCO export work; training and model conversion are planned.

## Overview

I am building this as a standalone tool that turns short videos into training data, and later into trained and converted model files that other projects can use.

| Tab | Purpose | State |
|---|---|---|
| Label | Annotate video frames by hand or with a detection model, edit the clip, export COCO | Available |
| Datasets | Open, export and delete projects | Available |
| Train | Ultralytics YOLO training with live loss and mAP | Planned |
| Convert | Export to ONNX, Hailo `.hef` and IMX500 `.rpk` | Planned |

## Requirements

| Item | Detail |
|---|---|
| Python | 3.11 or newer |
| `ffmpeg` and `ffprobe` | On `PATH` (check with `ffmpeg -version`) |
| Browser | Any modern browser, with internet access (Alpine.js 3.14.1 is loaded from unpkg.com) |
| Core packages | `flask>=3.0`, `waitress>=3.0`, `pillow>=10.4`, `imagehash>=4.3` |
| Auto-labelling extras | `torch>=2.0`, `transformers>=4.46,<5`, `ultralytics>=8.0` and others in `pyproject.toml`; about 6 GB of disk |
| GPU | Optional; CUDA is used when available, otherwise CPU (slow) |

`transformers` is held below version 5 because version 5 breaks the remote code that LocateAnything-3B relies on.

## Setup

1. Clone the repository.

   ```bash
   git clone https://github.com/TablesSquared/Generic-CV-Workbench.git
   cd Generic-CV-Workbench
   ```

2. Optionally, create and activate a virtual environment (Windows shown).

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Install. Use the second command if you want auto-labelling.

   ```bash
   pip install -e .
   pip install -e .[inference]
   ```

4. Optionally, download the Hugging Face models in advance, so that the first run does not wait on them (needs the inference extras).

   ```bash
   python -m gcv pull
   ```

   This fetches both OWLv2 sizes, both Grounding DINO sizes and LocateAnything-3B (about 6 GB on its own) into the Hugging Face cache (`~/.cache/huggingface/hub/`). Cached models are skipped. YOLO-World weights are not included; Ultralytics downloads them on first use.

   To fetch specific repositories instead:

   ```bash
   python -m gcv pull google/owlv2-base-patch16-ensemble
   ```

5. Start the server and open `http://127.0.0.1:8000`.

   ```bash
   python -m gcv serve
   ```

## Operation

### Server options

| Option | Default | Notes |
|---|---|---|
| `--host` | `127.0.0.1` | |
| `--port` | `8000` | |
| `--debug` | off | Flask development server with auto-reload instead of Waitress (8 threads) |
| `--data-dir` | `./projects` | One folder per project |
| `--models-dir` | `./models` | Your own `.pt` weights |
| `--exports-dir` | `./exports` | Every COCO export is kept here |

Default folders are relative to the current working directory. Set them with the options above; `serve` overwrites any `GCV_DATA_DIR`, `GCV_MODELS_DIR` or `GCV_EXPORTS_DIR` already in the environment.

Stop the server with `Ctrl+C`. If it is running headless, end the `python` process that holds the port.

To block Hugging Face network access at run time, set `HF_HUB_OFFLINE=1` before starting.

### Labelling

1. On the **Label** tab, drop in an MP4, MOV or MKV file, or click **Choose file**. The server transcodes it to H.264 and extracts frames at 10 fps.
2. Type a class name in the right panel and press Enter.
3. Drag on the video to draw a box. Drag a corner to resize it, or drag inside to move it.
4. Step through the frames and continue. Changes save automatically after 300 ms.
5. Click **Export COCO**.

Right-click a box, the video or the timeline for more actions, such as copying boxes between frames, duplicating a box across 10 frames or changing its class.

| Key | Action |
|---|---|
| `Space` | Play or pause |
| `←` `→` | Step one frame |
| `Shift` + `←` `→` | Step ten frames |
| `1` to `9` | Select that class |
| `I` / `O` | Mark trim in / out point |
| `Backspace` / `Delete` | Delete the selected box |

### Auto-labelling

1. Add the classes to detect. Class names are used as prompts; the alias field under each class takes several comma-separated prompts that all map to that class (e.g. `cars, trucks`).
2. Pick a model, a confidence threshold (0.05 to 0.9, default 0.2) and a mode.
3. Click **Run**. Boxes appear on the timeline as frames are processed.

| Mode | Effect |
|---|---|
| Merge | Keeps manual boxes and replaces earlier model boxes on the processed frames |
| Replace all | Removes all existing boxes first |

| Model in the list | Weights | Notes |
|---|---|---|
| OWLv2 large, base | `google/owlv2-large-patch14-ensemble`, `google/owlv2-base-patch16-ensemble` | Open vocabulary; base is smaller and faster |
| Grounding DINO tiny, base | `IDEA-Research/grounding-dino-tiny`, `-base` | Open vocabulary |
| YOLO-World s, m | `yolov8s-worldv2.pt`, `yolov8m-worldv2.pt` | Open vocabulary, fastest option |
| NVIDIA LocateAnything-3B | `nvidia/LocateAnything-3B` | Generative vision-language model; slow, ignores the threshold |
| `YOLO · <filename>` | Your `.pt` files in the models folder | Matched to project classes by name, ignoring case |

For your own YOLO models, add a project class (or alias) with the same name as the class the model was trained on. Other detections are skipped.

### Trimming and joining clips

Each of these creates a new project and leaves the original in place.

| Action | How | Boxes |
|---|---|---|
| Trim | Mark in and out points, then **Trim** | Kept for the frames in range |
| Prepend or append | **Prepend…** / **Append…**, or drag a video onto the editor | Removed; label again. Output is 1280 × 720 at 30 fps before frames are extracted |

### Export and datasets

The export is a zip holding `annotations.json` (COCO) and `images/`, containing only frames that have boxes. The **Sampling** slider (10 to 100 %) drops near-duplicate frames, grouped by perceptual hash, keeping the frames with the most boxes.

On the **Datasets** tab, **Open** reloads a project, **Export** downloads all its labelled frames and **Delete** removes the project folder permanently. The folder buttons in the header open the projects, models and exports folders on the machine running the server.

## Architecture

The server is Flask behind Waitress. The interface is plain JavaScript with Alpine.js and a canvas, with no build step. Video processing is done by `ffmpeg`.

```
gcv/
├── cli.py            serve and pull commands
├── server/           app.py (HTTP API), video.py, storage.py, coco.py, dedup.py, jobs.py
├── plugins/          one module per labeller, plus base.py and registry.py
└── web/static/       index.html, app.js, style.css
```

Each project folder holds `video.mp4`, `frames/`, `annotations.json` and `meta.json`. To add a labeller, subclass `Labeller` in `gcv/plugins/base.py`, register it, and import the module in `gcv/plugins/__init__.py`.

## Debugging

| Problem | Fix |
|---|---|
| `ffmpeg/ffprobe not found on PATH` | Install ffmpeg and make sure both programs are on `PATH` |
| Upload fails with `video too long` | Trim or re-encode to 600 s or less |
| Interface stays blank | Hard-refresh (`Ctrl+Shift+R`) and check that unpkg.com is reachable |
| A model is greyed out as `missing ...` | Install the extras with `pip install -e .[inference]` |
| `gcv.exe` blocked by Smart App Control or Application Control (`ResourceUnavailable`) | Use `python -m gcv serve`; pip's generated `.exe` wrapper is unsigned |

## Limitations

- Training and conversion are not built yet; their tabs are disabled.
- Uploads are capped at 600 s and 2 GiB. The upload panel in the interface still says 60 s.
- Frames are extracted at 10 fps in the interface.
- There is no authentication. `--host 0.0.0.0` lets anyone on the network view and delete projects, so use it only on a network you trust.
- The interface is not fully offline, because Alpine.js comes from a CDN.
- LocateAnything-3B reports no real confidence (every box is 1.0), and skips a prompt on a frame if the GPU runs out of memory.
- Automated tests (`python -m pytest -q`) cover project storage, frame extraction and upload checks, not the interface or the models.
- Projects made before 2027-01 number their frame images one higher than the interface does. Import the video again to get matching frames.
