"""FastAPI service exposing fleet telemetry over REST + WebSocket."""

from roboforge.api.app import create_app

__all__ = ["create_app"]
