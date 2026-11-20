from pathlib import Path

import typer
import uvicorn

app = typer.Typer(help="Generic-CV-Thing V2 CLI")


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    reload: bool = False,
    data_dir: Path = Path.cwd() / "projects",
):
    """Start the web server."""
    data_dir.mkdir(parents=True, exist_ok=True)
    import os
    os.environ["GCV_DATA_DIR"] = str(data_dir.resolve())
    uvicorn.run("gcv.server.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
