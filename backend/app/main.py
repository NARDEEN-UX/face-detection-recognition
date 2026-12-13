"""FastAPI application entrypoint."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.phase4 import router as phase4_router
from app.api.phase6 import router as phase6_router
from app.api.phase5 import router as phase5_router
from app.api.phase1 import router as phase1_router
from app.api.phase2 import router as phase2_router
from app.api.phase3 import router as phase3_router
from app.config import dataset_accessible


app = FastAPI(title="Face Detection Recognition API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(phase1_router)
app.include_router(phase4_router)
app.include_router(phase6_router)
app.include_router(phase5_router)
app.include_router(phase2_router)
app.include_router(phase3_router)


@app.get("/health")
def health():
    accessible = dataset_accessible()
    return {"status": "ok" if accessible else "degraded", "dataset_accessible": accessible}
