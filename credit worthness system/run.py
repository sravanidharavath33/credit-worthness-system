import uvicorn
import sys
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

if __name__ == "__main__":
    # Create required directories
    directories = [
        BASE_DIR / "data" / "models",
        BASE_DIR / "logs",
        BASE_DIR / "backend" / "static" / "css",
        BASE_DIR / "backend" / "static" / "js",
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    # Open browser automatically
    webbrowser.open("http://127.0.0.1:8000")

    # Run FastAPI
    uvicorn.run(
        "backend.Main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )