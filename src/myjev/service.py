"""Production HTTP service: POST /v1/systemone, with optional bearer-token auth.

Serves either backend, chosen by MYJEV_BACKEND:
  torch  - TorchDecider (NVIDIA GPU / CPU), the default outside Apple silicon
  mlx    - the MLX Decider (Apple silicon only)

Configuration is environment-only so the same image runs locally, in a container and on a
cloud function: MODEL, ADAPTER, TEMPERATURE, DEVICE, DTYPE, API_KEY, HOST, PORT.
"""

import asyncio
import json
import logging
import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from myjev.decision_api import AuthError, RequestError, answer_request, check_api_key, parse_request

logger = logging.getLogger("myjev.service")

MAX_BODY_BYTES = 1_000_000
ENDPOINT = "/v1/systemone"


def build_decider():
    backend = os.environ.get("MYJEV_BACKEND", "torch").lower()
    model = os.environ.get("MODEL")
    adapter = os.environ.get("ADAPTER") or None
    temperature = os.environ.get("TEMPERATURE")
    temperature = float(temperature) if temperature else None
    if backend == "mlx":
        from myjev.decider import Decider

        return Decider(model_id=model or "mlx-community/Qwen3.5-4B-8bit", adapter_path=adapter, temperature=temperature)
    if backend != "torch":
        raise ValueError(f"unknown MYJEV_BACKEND {backend!r}; use 'torch' or 'mlx'")
    from myjev.torch_decider import TorchConfig, TorchDecider

    config = TorchConfig(
        model=model or "Qwen/Qwen3.5-4B-Base",
        adapter=adapter,
        temperature=temperature,
        device=os.environ.get("DEVICE"),
        dtype=os.environ.get("DTYPE"),
    )
    return TorchDecider(config)


def create_app(decider=None) -> FastAPI:
    app = FastAPI(title="myjev decision service", version="0.3.0")
    app.state.decider = decider
    # The model is not thread-safe; one decision batch at a time, queued in the event loop.
    app.state.lock = asyncio.Lock()
    app.state.api_key = os.environ.get("API_KEY") or None
    app.state.model_name = getattr(decider, "name", "")
    # MLX streams belong to the thread that loaded the model, so MLX must run on the event-loop
    # thread; torch is safe to offload.
    app.state.offload = os.environ.get("MYJEV_BACKEND", "torch").lower() != "mlx"

    def get_decider():
        if app.state.decider is None:  # loaded on first use so the process starts fast
            app.state.decider = build_decider()
            app.state.model_name = getattr(app.state.decider, "name", "")
            logger.info("decider ready: %s (T=%.4f)", app.state.model_name, app.state.decider.temperature)
        return app.state.decider

    @app.get("/healthz")
    async def healthz() -> dict:
        model = getattr(app.state.decider, "name", None) or app.state.model_name
        return {"ok": True, "model": model, "loaded": app.state.decider is not None}

    @app.post(ENDPOINT)
    async def systemone(request: Request):
        if not check_api_key(app.state.api_key, dict(request.headers)):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        raw = await request.body()
        if not raw or len(raw) > MAX_BODY_BYTES:
            return JSONResponse({"error": f"body must be 1..{MAX_BODY_BYTES} bytes"}, status_code=413 if raw else 400)
        try:
            parsed = parse_request(json.loads(raw))
        except json.JSONDecodeError:
            return JSONResponse({"error": "body is not valid JSON"}, status_code=400)
        except RequestError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        decider = get_decider()
        try:
            async with app.state.lock:
                if app.state.offload:
                    result = await asyncio.to_thread(answer_request, decider, parsed, app.state.model_name)
                else:
                    result = answer_request(decider, parsed, app.state.model_name)
            return JSONResponse(result)
        except Exception:
            logger.exception("decision failed")
            return JSONResponse({"error": "internal error while running the model"}, status_code=500)

    return app


app = create_app()


@app.on_event("shutdown")
async def _shutdown() -> None:
    decider = app.state.decider
    if decider is not None and hasattr(decider, "close"):
        decider.close()


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    uvicorn.run(
        "myjev.service:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8080")),
        workers=1,
        log_level="info",
    )


if __name__ == "__main__":
    main()