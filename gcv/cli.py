import argparse
import os
from pathlib import Path


BUILTIN_HF_MODELS = [
    "google/owlv2-large-patch14-ensemble",
    "google/owlv2-base-patch16-ensemble",
    "IDEA-Research/grounding-dino-tiny",
    "IDEA-Research/grounding-dino-base",
    "nvidia/LocateAnything-3B",
]


def _pull(args: argparse.Namespace) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub not installed. Run:  pip install -e .[inference]")
        return
    targets = args.models or BUILTIN_HF_MODELS
    for repo in targets:
        print(f"→ {repo}")
        try:
            path = snapshot_download(repo_id=repo)
            print(f"  cached at {path}")
        except Exception as e:
            print(f"  FAILED: {e}")
    print("\nDone. transformers.from_pretrained() will load these offline on the next run.")
    print("For a hard offline guarantee, set env HF_HUB_OFFLINE=1 before `gcv serve`.")


def _serve(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).resolve()
    models_dir = Path(args.models_dir).resolve()
    exports_dir = Path(args.exports_dir).resolve()
    for d in (data_dir, models_dir, exports_dir):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["GCV_DATA_DIR"] = str(data_dir)
    os.environ["GCV_MODELS_DIR"] = str(models_dir)
    os.environ["GCV_EXPORTS_DIR"] = str(exports_dir)
    print(f"gcv projects  : {data_dir}")
    print(f"gcv models    : {models_dir}  (drop .pt files here)")
    print(f"gcv exports   : {exports_dir}")
    from .server.app import app as flask_app
    if args.debug:
        flask_app.run(host=args.host, port=args.port, debug=True, use_reloader=True)
    else:
        from waitress import serve as waitress_serve
        print(f"gcv serving on http://{args.host}:{args.port}")
        waitress_serve(flask_app, host=args.host, port=args.port, threads=8)


def app() -> None:
    p = argparse.ArgumentParser(prog="gcv", description="Generic-CV-Thing V2 CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="Start the web server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--debug", action="store_true", help="Flask dev server with reload")
    s.add_argument("--data-dir", default=str(Path.cwd() / "projects"))
    s.add_argument("--models-dir", default=str(Path.cwd() / "models"),
                   help="Folder scanned for .pt weights to expose as labellers")
    s.add_argument("--exports-dir", default=str(Path.cwd() / "exports"),
                   help="Folder where COCO exports are persisted")
    s.set_defaults(func=_serve)

    pull = sub.add_parser("pull", help="Pre-download built-in HF models to the local cache (offline afterwards)")
    pull.add_argument("models", nargs="*",
                      help=f"Optional HF repo IDs. Default: {', '.join(BUILTIN_HF_MODELS)}")
    pull.set_defaults(func=_pull)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    app()
