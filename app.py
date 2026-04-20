"""
PetVision AI — Root Orchestrator (app.py)
FastAPI application serving the backend API and frontend static files.
"""

import os
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import backend modules
from backend.agent import PetPromptAgent
from backend.engine import ImageEngine
from backend.evaluator import Evaluator

# ---------------------------------------------------------------------------
# App initialization
# ---------------------------------------------------------------------------

app = FastAPI(
    title="PetVision AI",
    description="AI-powered veterinary health visualization using Stable Diffusion",
    version="1.0.0",
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    print(f"Validation Error: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={"status": "error", "message": "Validation Error", "detail": exc.errors()},
    )

# CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize backend components
agent = PetPromptAgent()
engine = ImageEngine()
evaluator = Evaluator()

# Global progress tracker for real-time UI updates
PROGRESS_STATE = {
    "status": "idle",
    "percentage": 0,
    "message": "",
    "timestamp": 0
}

def update_progress(percentage: int, total: int, message: str):
    """Callback to update global progress state."""
    PROGRESS_STATE["status"] = "processing"
    PROGRESS_STATE["percentage"] = percentage
    PROGRESS_STATE["message"] = message
    PROGRESS_STATE["timestamp"] = time.time()

# Ensure output directory exists
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Mount static files
FRONTEND_DIR = Path(__file__).parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    animal: str = Field(..., description="Type of animal (dog, cat, rabbit)")
    breed: str = Field("", description="Specific breed or empty for generic")
    condition: str = Field(..., description="Health condition key to visualize")
    environment: str = Field(..., description="Setting for the scene")
    severity: Union[str, int] = Field("moderate", description="Condition severity: mild, moderate, or 1-5")
    hf_token: Optional[str] = Field(None, description="Optional HuggingFace token override")


class PreviewRequest(BaseModel):
    animal: str = ""
    breed: str = ""
    condition: str = ""
    environment: str = ""
    severity: Union[str, int] = "moderate"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_frontend():
    """Serve the frontend index.html."""
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.post("/api/preview-prompt")
async def preview_prompt(req: PreviewRequest):
    """
    Real-time prompt preview — returns structured and naive prompts
    without generating any images.
    """
    try:
        preview = agent.preview_prompt(
            animal=req.animal or "dog",
            breed=req.breed or "Mixed breed",
            condition=req.condition or "general checkup",
            environment=req.environment or "veterinary clinic",
            severity=req.severity,
        )
        return JSONResponse(content={"status": "ok", "data": preview})
    except Exception as e:
        return JSONResponse(
            content={"status": "error", "message": str(e)},
            status_code=400,
        )


@app.get("/api/progress")
async def get_progress():
    """Poll endpoint for real-time generation progress."""
    return PROGRESS_STATE


@app.post("/api/generate")
def generate_images(req: GenerateRequest):
    """
    Generate veterinary visualization images using structured prompts.
    Returns generated image paths, prompts used, and evaluation metrics.
    """
    # Reset progress for new request
    update_progress(0, 100, "Starting generation...")
    
    try:
        # If user provided a token, create a new engine with it
        active_engine = engine
        if req.hf_token and req.hf_token.startswith("hf_"):
            active_engine = ImageEngine(hf_token=req.hf_token)

        # Step 1: Build prompts
        update_progress(5, 100, "Constructing expert clinical prompts...")
        bundle = agent.build_prompts(
            animal=req.animal,
            breed=req.breed,
            condition=req.condition,
            environment=req.environment,
            severity=req.severity,
        )

        # Step 2: Generate images with structured prompt
        batch = active_engine.generate(
            prompt=bundle.structured_prompt,
            negative_prompt=bundle.negative_prompt,
            num_images=1,
            progress_callback=update_progress
        )
        
        # Mark as complete
        update_progress(100, 100, "Finalizing visualization..." if not batch.error else f"Error: {batch.error}")

        # Step 3: Evaluate results
        image_paths = [r.filepath for r in batch.results]
        evaluation = evaluator.evaluate(
            structured_prompt=bundle.structured_prompt,
            naive_prompt=bundle.naive_prompt,
            input_data=bundle.input_summary,
            image_paths=image_paths,
            is_demo=batch.is_demo,
        )

        # Step 4: Build response
        images = []
        for result in batch.results:
            images.append({
                "url": f"/outputs/{result.filename}",
                "filename": result.filename,
                "generation_time_ms": result.generation_time_ms,
                "is_demo": result.is_demo,
            })

        return JSONResponse(content={
            "status": "ok",
            "data": {
                "images": images,
                "prompts": {
                    "structured": bundle.structured_prompt,
                    "negative": bundle.negative_prompt,
                    "naive": bundle.naive_prompt,
                },
                "input_summary": bundle.input_summary,
                "generation": {
                    "total_time_ms": batch.total_time_ms,
                    "model_used": batch.model_used,
                    "is_demo": batch.is_demo,
                    "source": batch.source,
                    "image_count": len(batch.results),
                },
                "evaluation": {
                    "prompt_alignment": evaluation.prompt_alignment,
                    "consistency": evaluation.consistency,
                    "diversity": evaluation.diversity,
                    "visual_quality": evaluation.visual_quality,
                    "overall_score": evaluation.overall_score,
                    "failure_analysis": evaluation.failure_analysis,
                },
            },
        })

    except Exception as e:
        return JSONResponse(
            content={"status": "error", "message": str(e)},
            status_code=500,
        )


@app.post("/api/compare")
def compare_prompts(req: GenerateRequest):
    """
    Compare naive vs structured prompt generation side-by-side.
    Generates images for both approaches and returns comparative metrics.
    """
    try:
        # If user provided a token, create a new engine with it
        active_engine = engine
        if req.hf_token and req.hf_token.startswith("hf_"):
            active_engine = ImageEngine(hf_token=req.hf_token)

        # Build prompts
        bundle = agent.build_prompts(
            animal=req.animal,
            breed=req.breed,
            condition=req.condition,
            environment=req.environment,
            severity=req.severity,
        )

        # Generate with NAIVE prompt
        naive_batch = active_engine.generate(
            prompt=bundle.naive_prompt,
            negative_prompt="",
            num_images=1,
        )

        # Generate with STRUCTURED prompt
        structured_batch = active_engine.generate(
            prompt=bundle.structured_prompt,
            negative_prompt=bundle.negative_prompt,
            num_images=1,
        )

        # Evaluate both
        naive_paths = [r.filepath for r in naive_batch.results]
        structured_paths = [r.filepath for r in structured_batch.results]

        evaluation = evaluator.evaluate(
            structured_prompt=bundle.structured_prompt,
            naive_prompt=bundle.naive_prompt,
            input_data=bundle.input_summary,
            image_paths=structured_paths,
            is_demo=structured_batch.is_demo,
        )

        # Build response
        naive_images = [{
            "url": f"/outputs/{r.filename}",
            "filename": r.filename,
            "generation_time_ms": r.generation_time_ms,
            "is_demo": r.is_demo,
        } for r in naive_batch.results]

        structured_images = [{
            "url": f"/outputs/{r.filename}",
            "filename": r.filename,
            "generation_time_ms": r.generation_time_ms,
            "is_demo": r.is_demo,
        } for r in structured_batch.results]

        return JSONResponse(content={
            "status": "ok",
            "data": {
                "naive": {
                    "images": naive_images,
                    "prompt": bundle.naive_prompt,
                    "total_time_ms": naive_batch.total_time_ms,
                },
                "structured": {
                    "images": structured_images,
                    "prompt": bundle.structured_prompt,
                    "negative_prompt": bundle.negative_prompt,
                    "total_time_ms": structured_batch.total_time_ms,
                },
                "comparison": evaluation.comparison,
                "evaluation": {
                    "prompt_alignment": evaluation.prompt_alignment,
                    "consistency": evaluation.consistency,
                    "diversity": evaluation.diversity,
                    "visual_quality": evaluation.visual_quality,
                    "overall_score": evaluation.overall_score,
                    "failure_analysis": evaluation.failure_analysis,
                },
            },
        })

    except Exception as e:
        return JSONResponse(
            content={"status": "error", "message": str(e)},
            status_code=500,
        )


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    can_local = engine._can_try_local()
    return {
        "status": "ok",
        "engine_mode": engine.mode,
        "local_model": engine.local_engine.model_id,
        "local_device": engine.local_engine.device,
        "local_pipeline_loaded": engine.local_engine.pipe is not None,
        "local_deps_available": can_local,
        "api_tokens_loaded": len(engine.api_engine.clients),
    }


# ---------------------------------------------------------------------------
# Run directly with: py app.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    print("\n[PetVision AI] Starting on http://localhost:8000\n")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
