import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from liveedit_api.app import app, health, state
from liveedit_api.engine import LiveEditEngine


engine = LiveEditEngine(Path.cwd())
assert engine.calculate_model_frames(5.0625) == (21, 81)
assert engine.calculate_model_frames(29.8125) == (120, 477)

routes = {(route.path, tuple(sorted(route.methods or ()))) for route in app.routes}
assert ("/health", ("GET",)) in routes
assert ("/video/liveedit", ("POST",)) in routes

response = asyncio.run(health())
body = json.loads(response.body)
assert body == {
    "status": "loading",
    "services": {"liveedit": {"status": "loading", "model": "LiveEdit"}},
}
assert state.engine.pipeline is None
print("static API checks passed")
