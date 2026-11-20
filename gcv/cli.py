import argparse
import os
from pathlib import Path


def _serve(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(args.models_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    os.environ["GCV_DATA_DIR"] = str(data_dir)
    os.environ["GCV_MODELS_DIR"] = str(models_dir)
    print(f"gcv data_dir   : {data_dir}")
    print(f"gcv models_dir : {models_dir}  (drop .pt files here)")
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
    s.set_defaults(func=_serve)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    app()
