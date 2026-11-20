# Generic-CV-Thing V2

Standalone CV workbench and model factory. Spec: `SecondBallSaac/SideStuff/GenericCVRevamp/`.

## Install

```bash
uv venv
.venv\Scripts\activate         # Windows
uv pip install -e .
```

Requires `ffmpeg` on PATH.

## Run

```bash
gcv serve                       # http://127.0.0.1:8000
```

Then open the URL in a browser, drop a video in the Label tab, draw boxes, export COCO.

## Status

M0–M2 slice only: upload + manual bbox edit + COCO export. VLM pre-labelling (M3), dedup slider (M4), Train tab (M5), Convert tab (M6) are not yet wired up.
