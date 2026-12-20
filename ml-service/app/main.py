from fastapi import FastAPI

app = FastAPI(title="SignBridge ML Service")


@app.get("/v1/health")
def health() -> dict[str, str]:
    """Return a minimal service health response for the P0 scaffold."""
    return {"status": "ok", "service": "ml-service"}
