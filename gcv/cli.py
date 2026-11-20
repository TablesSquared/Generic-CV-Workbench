import os
from pathlib import Path

import typer

app = typer.Typer(help="Generic-CV-Thing V2 CLI")


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    debug: bool = False,
    data_dir: Path = Path.cwd() / "projects",
):
    """Start the web server."""
    data_dir.mkdir(parents=True, exist_ok=True)
    os.environ["GCV_DATA_DIR"] = str(data_dir.resolve())
    from .server.app import app as flask_app
    if debug:
        flask_app.run(host=host, port=port, debug=True, use_reloader=True)
    else:
        from waitress import serve as waitress_serve
        print(f"gcv serving on http://{host}:{port}")
        waitress_serve(flask_app, host=host, port=port, threads=8)


if __name__ == "__main__":
    app()
