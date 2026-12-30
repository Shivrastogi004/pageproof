"""Vercel entry point. Its rewrites replace the path, so vercel.json passes the real one as ?route=."""
import sys
from pathlib import Path
from urllib.parse import parse_qs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pageproof.api import app as service  # noqa: E402


async def app(scope, receive, send):
    if scope["type"] == "http":
        route = parse_qs(scope["query_string"].decode()).get("route", [""])[0]
        scope = {**scope, "path": f"/api/{route}", "raw_path": f"/api/{route}".encode()}
    await service(scope, receive, send)
