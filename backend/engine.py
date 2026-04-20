"""
PetVision AI — Engine Layer
Generates veterinary health visualization images using the Stable Diffusion
pipeline from the HuggingFace `diffusers` library.

Execution Modes:
    local  — Runs the full diffusers pipeline on the local GPU/CPU.
             This is the PRIMARY mode and fulfills the academic requirement
             of using the Stable Diffusion Pipeline via the `diffusers` framework.
    api    — Calls HuggingFace Inference API (fallback for speed).
    demo   — Generates styled placeholder images (no model needed).
    auto   — Tries local → api → demo in order.
"""

import io
import os
import time
import uuid
import base64
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("PetVision.Engine")

# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    """Container for a single generated image result."""
    filepath: str
    filename: str
    prompt_used: str
    generation_time_ms: float
    is_demo: bool = False
    source: str = "unknown"  # 'local', 'api', or 'demo'


@dataclass
class GenerationBatch:
    """Container for a batch of generated images."""
    results: List[GenerationResult] = field(default_factory=list)
    total_time_ms: float = 0.0
    model_used: str = ""
    source: str = ""
    is_demo: bool = False
    error: Optional[str] = None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Local model — SD 1.5 is the most practical for CPU/low-VRAM machines.
# It is open-weight, supports negative prompts, and is the standard model
# used in academic Stable Diffusion research.
DEFAULT_LOCAL_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"

# API models (only used in 'api' mode)
DEFAULT_API_MODEL = "black-forest-labs/FLUX.1-schnell"
FALLBACK_API_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"

# Output directory
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

# ---------------------------------------------------------------------------
# Engine Implementations
# ---------------------------------------------------------------------------

class LocalDiffusersEngine:
    """
    Runs the Stable Diffusion pipeline locally using the `diffusers` library.

    This satisfies the academic requirement:
        "Stable Diffusion Pipeline — Use frameworks such as diffusers"

    Supports:
        - CUDA (NVIDIA GPU) — fast, recommended for Colab or GPU machines
        - CPU — slow (3-10 min/image) but works on any machine
    """

    def __init__(self, model_id: str = DEFAULT_LOCAL_MODEL, hf_token: Optional[str] = None):
        self.model_id = model_id
        self.hf_token = hf_token
        self.pipe = None
        self.device = "cpu"
        self.is_available = False
        self._loading = False

    def initialize(self):
        """
        Load the Stable Diffusion pipeline. This downloads model weights
        on the first call (~4GB for SD 1.5) and loads them into memory.
        """
        if self.pipe is not None:
            return  # Already loaded
        if self._loading:
            return  # Prevent concurrent init

        self._loading = True
        try:
            import torch
            from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

            # Determine the best available device
            if torch.cuda.is_available():
                self.device = "cuda"
                dtype = torch.float16
                logger.info(f"CUDA detected: {torch.cuda.get_device_name(0)}")
            else:
                self.device = "cpu"
                dtype = torch.float32
                logger.info("No CUDA detected. Running on CPU (this will be slow).")

            logger.info(f"Loading model: {self.model_id} ...")
            logger.info("(First run will download ~4GB of model weights)")

            # Choose the right pipeline class
            is_xl = "xl" in self.model_id.lower() or "sdxl" in self.model_id.lower()

            load_kwargs = {
                "torch_dtype": dtype,
            }
            # Use token if provided (needed for gated models)
            if self.hf_token:
                load_kwargs["token"] = self.hf_token

            if is_xl:
                self.pipe = StableDiffusionXLPipeline.from_pretrained(
                    self.model_id, **load_kwargs
                )
            else:
                self.pipe = StableDiffusionPipeline.from_pretrained(
                    self.model_id, **load_kwargs
                )

            # Move to device with appropriate optimizations
            if self.device == "cuda":
                self.pipe.to("cuda")
                # Enable memory optimizations for medium GPUs
                try:
                    self.pipe.enable_attention_slicing()
                    logger.info("Enabled attention slicing for VRAM optimization.")
                except Exception:
                    pass
            else:
                self.pipe.to("cpu")
                # For CPU, enable attention slicing to reduce RAM usage
                try:
                    self.pipe.enable_attention_slicing("max")
                    logger.info("Enabled max attention slicing for CPU.")
                except Exception:
                    pass

            self.is_available = True
            logger.info(f"Pipeline loaded successfully on {self.device}.")

        except Exception as e:
            logger.error(f"Failed to initialize local diffusers pipeline: {e}")
            self.is_available = False
        finally:
            self._loading = False

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_images: int = 1,
        width: int = 512,
        height: int = 512,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        progress_callback: Optional[callable] = None,
    ) -> List[Image.Image]:
        """
        Generate images using the local Stable Diffusion pipeline.
        """
        if not self.pipe:
            if progress_callback:
                # Explicitly warn about the 5GB download
                progress_callback(5, 100, "INITIAL SETUP: Downloading Stable Diffusion weights (5.2GB)... This can take 5-15 mins depending on your connection.")
            self.initialize()

        if not self.is_available or not self.pipe:
            raise RuntimeError("Local diffusers pipeline is not available.")

        images = []
        for i in range(num_images):
            prefix = f"Image {i+1}/{num_images}: "
            logger.info(f"Generating image {i+1}/{num_images} on {self.device}...")

            def pipe_callback(step, timestep, latents):
                if progress_callback:
                    # Map pipe steps to overall progress (0-100)
                    prog = int((step / num_inference_steps) * 100)
                    progress_callback(prog, 100, f"{prefix}Step {step}/{num_inference_steps}")

            result = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt if negative_prompt else None,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                callback=pipe_callback,
                callback_steps=1,
            )
            img = result.images[0]
            images.append(img)

        return images


class APIEngine:
    """
    Generates images via HuggingFace Inference API with multi-token rotation.
    This is the FALLBACK engine when local generation is too slow.
    """

    def __init__(self, tokens: List[str], model_id: str = DEFAULT_API_MODEL):
        self.tokens = [t for t in tokens if t and t.strip() and t != "your_token_here"]
        self.model_id = model_id
        self.clients = []
        self._current_idx = 0
        self._init_clients()

    def _init_clients(self):
        if not self.tokens:
            return
        try:
            from huggingface_hub import InferenceClient
            for token in self.tokens:
                self.clients.append(InferenceClient(token=token))
            logger.info(f"API engine: {len(self.clients)} token(s) loaded.")
        except ImportError:
            logger.warning("huggingface_hub not installed — API engine disabled.")

    def _rotate(self):
        if len(self.clients) > 1:
            self._current_idx = (self._current_idx + 1) % len(self.clients)
            logger.info(f"Rotated to API token #{self._current_idx}")
            return True
        return False

    def generate(
        self, prompt: str, negative_prompt: str = "", num_images: int = 1,
        width: int = 768, height: int = 768, progress_callback: Optional[callable] = None, **kwargs,
    ) -> List[Image.Image]:
        if not self.clients:
            raise RuntimeError("No API tokens available.")

        if progress_callback:
            progress_callback(10, 100, "Sending request to HuggingFace API...")

        is_flux = "flux" in self.model_id.lower()
        if is_flux:
            width, height = 1024, 1024

        images = []
        for i in range(num_images):
            generated = False
            last_error = None
            for _ in range(len(self.clients)):
                client = self.clients[self._current_idx]
                try:
                    params = {"prompt": prompt, "model": self.model_id, "width": width, "height": height}
                    if not is_flux and negative_prompt:
                        params["negative_prompt"] = negative_prompt
                    img = client.text_to_image(**params)
                    images.append(img)
                    generated = True
                    break
                except Exception as e:
                    last_error = e
                    err = str(e).lower()
                    if any(kw in err for kw in ["rate limit", "429", "too many", "quota"]):
                        if not self._rotate():
                            break
                    else:
                        break
            if not generated:
                raise RuntimeError(f"API generation failed: {last_error}")
        return images


class DemoEngine:
    """Generates professional-looking placeholder images for offline/demo use."""

    def generate(self, prompt: str, negative_prompt: str = "", num_images: int = 1,
                 width: int = 512, height: int = 512, progress_callback: Optional[callable] = None, **kwargs) -> List[Image.Image]:
        if progress_callback:
            progress_callback(20, 100, "Simulating demo generation...")
        return [self._create(prompt, i, width, height) for i in range(num_images)]

    def _create(self, prompt: str, index: int, w: int, h: int) -> Image.Image:
        palettes = [
            [(10, 14, 39), (0, 212, 255)],
            [(15, 10, 35), (15, 240, 179)],
            [(20, 10, 30), (180, 100, 255)],
            [(10, 20, 15), (0, 255, 150)],
            [(25, 10, 10), (255, 120, 80)],
        ]
        bg, accent = palettes[index % len(palettes)]
        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)

        # Gradient
        for y in range(h):
            r = y / h
            draw.line([(0, y), (w, y)], fill=(
                int(bg[0] + (accent[0] - bg[0]) * r * 0.3),
                int(bg[1] + (accent[1] - bg[1]) * r * 0.3),
                int(bg[2] + (accent[2] - bg[2]) * r * 0.3),
            ))

        cx, cy = w // 2, h // 2
        for off in range(3):
            rad = 120 - off * 30
            draw.ellipse([cx-rad, cy-rad, cx+rad, cy+rad], outline=(*accent, 100), width=2)

        # Corner accents
        for corner in [(20, 20), (w-80, 20), (20, h-80), (w-80, h-80)]:
            draw.line([corner, (corner[0]+60, corner[1])], fill=accent, width=2)
            draw.line([corner, (corner[0], corner[1]+60)], fill=accent, width=2)

        try:
            fl = ImageFont.truetype("arial.ttf", 28)
            fs = ImageFont.truetype("arial.ttf", 16)
            ft = ImageFont.truetype("arial.ttf", 12)
        except (OSError, IOError):
            fl = ImageFont.load_default()
            fs = fl
            ft = fl

        draw.text((cx, cy-60), "PetVision AI", fill=accent, font=fl, anchor="mm")
        draw.text((cx, cy), f"Demo Image #{index+1}", fill=(200, 200, 200), font=fs, anchor="mm")
        short = prompt[:80] + "..." if len(prompt) > 80 else prompt
        draw.text((cx, cy+40), short, fill=(120, 120, 140), font=ft, anchor="mm")
        draw.text((cx, h-30), "AI-Generated Demo — Not a Real Photograph",
                   fill=(100, 100, 120), font=ft, anchor="mm")
        return img


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

class ImageEngine:
    """
    Main orchestrator for image generation.

    Fallback chain:  Local (diffusers) → API (HuggingFace) → Demo (placeholder)

    The `generate()` method is the single entry point used by app.py.
    Engine selection is driven by the EXECUTION_MODE env variable.
    """

    def __init__(self, hf_token: Optional[str] = None):
        self.mode = os.getenv("EXECUTION_MODE", "auto").lower()
        local_model = os.getenv("LOCAL_MODEL_ID", DEFAULT_LOCAL_MODEL)
        self.api_model = os.getenv("API_MODEL_ID", DEFAULT_API_MODEL)

        # Collect all available tokens
        tokens = []
        if hf_token:
            tokens.append(hf_token)
        for key in ["HF_TOKEN", "HF_TOKEN_BACKUP"] + [f"HF_TOKEN_{i}" for i in range(3, 10)]:
            val = os.getenv(key)
            if val and val.strip() and val != "your_token_here" and val not in tokens:
                tokens.append(val)

        # Initialize engines
        self.local_engine = LocalDiffusersEngine(
            model_id=local_model,
            hf_token=tokens[0] if tokens else None,
        )
        self.api_engine = APIEngine(tokens, self.api_model)
        self.demo_engine = DemoEngine()

        # Ensure output directory exists
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        logger.info(f"ImageEngine initialized | mode={self.mode} | local_model={local_model}")

    @property
    def is_available(self):
        """Backward-compatible property for app.py health check."""
        return self.local_engine.is_available or bool(self.api_engine.clients)

    @property
    def model(self):
        """Backward-compatible property."""
        if self.mode == "local":
            return self.local_engine.model_id
        return self.api_model

    def _get_engine_chain(self) -> list:
        """
        Returns an ordered list of (engine, source_name) tuples to try.
        This prevents infinite recursion by using a simple ordered list.
        """
        chain = []
        if self.mode == "local":
            chain.append((self.local_engine, "local"))
            chain.append((self.api_engine, "api"))
        elif self.mode == "api":
            chain.append((self.api_engine, "api"))
        elif self.mode == "demo":
            pass  # Only demo
        else:  # "auto"
            chain.append((self.local_engine, "local"))
            chain.append((self.api_engine, "api"))
        # Demo is always the final fallback
        chain.append((self.demo_engine, "demo"))
        return chain

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_images: int = 3,
        width: int = 512,
        height: int = 512,
        progress_callback: Optional[callable] = None,
    ) -> GenerationBatch:
        """
        Generate images using the best available engine.

        Iterates through the engine chain (local → api → demo) and returns
        results from the first engine that succeeds.
        """
        num_images = max(1, min(5, num_images))
        batch_start = time.time()
        chain = self._get_engine_chain()

        if progress_callback:
            progress_callback(5, 100, "Orchestrating generation batch...")

        for engine, source in chain:
            # Skip engines that are obviously unavailable
            if source == "local" and not self._can_try_local():
                logger.info("Skipping local engine (diffusers/torch not installed).")
                continue
            if source == "api" and not self.api_engine.clients:
                logger.info("Skipping API engine (no tokens available).")
                continue

            try:
                logger.info(f"Attempting generation via '{source}' engine...")
                images = engine.generate(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_images=num_images,
                    width=width,
                    height=height,
                    progress_callback=progress_callback,
                )

                # Save generated images with ethics watermark
                results = []
                for i, img in enumerate(images):
                    img = self._apply_ethics_watermark(img)
                    filename = f"gen_{source}_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
                    filepath = OUTPUT_DIR / filename
                    img.save(str(filepath))

                    results.append(GenerationResult(
                        filepath=str(filepath),
                        filename=filename,
                        prompt_used=prompt,
                        generation_time_ms=0,
                        is_demo=(source == "demo"),
                        source=source,
                    ))

                total_time = (time.time() - batch_start) * 1000
                if results:
                    per_img = total_time / len(results)
                    for r in results:
                        r.generation_time_ms = round(per_img, 1)

                return GenerationBatch(
                    results=results,
                    total_time_ms=round(total_time, 1),
                    model_used=getattr(engine, "model_id", "demo-placeholder"),
                    source=source,
                    is_demo=(source == "demo"),
                )

            except Exception as e:
                logger.warning(f"'{source}' engine failed: {e}")
                continue  # Try the next engine in the chain

        # Should never reach here because demo never fails, but just in case
        return GenerationBatch(
            results=[],
            total_time_ms=round((time.time() - batch_start) * 1000, 1),
            model_used="none",
            source="error",
            is_demo=True,
            error="All engines failed.",
        )

    def _can_try_local(self) -> bool:
        """Check if local diffusers dependencies are available without loading them."""
        try:
            import torch  # noqa: F401
            import diffusers  # noqa: F401
            return True
        except ImportError:
            return False

    def _apply_ethics_watermark(self, img: Image.Image) -> Image.Image:
        """
        Burn an ethics disclaimer watermark into the bottom of every image.

        This satisfies the academic requirement:
            "Avoid misleading or harmful representations"
        by ensuring every output is clearly labeled as AI-generated.
        """
        w, h = img.size
        bar_h = max(28, h // 18)  # Scale bar height with image size

        # Create RGBA overlay for semi-transparent bar
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        d.rectangle([0, h - bar_h, w, h], fill=(0, 0, 0, 160))

        # Composite the bar onto the image
        img_rgba = img.convert("RGBA")
        composited = Image.alpha_composite(img_rgba, overlay)
        img = composited.convert("RGB")

        # Draw the text on the bar
        draw = ImageDraw.Draw(img)
        text = "AI-GENERATED ILLUSTRATION \u2022 EDUCATIONAL USE ONLY \u2022 NOT CLINICAL ADVICE"
        try:
            font_size = max(10, w // 50)
            font = ImageFont.truetype("arial.ttf", font_size)
        except (OSError, IOError):
            font = ImageFont.load_default()

        draw.text(
            (w // 2, h - bar_h // 2),
            text,
            fill=(255, 255, 255),
            font=font,
            anchor="mm",
        )
        return img

    def image_to_base64(self, filepath: str) -> str:
        """Convert an image file to a base64-encoded string."""
        with open(filepath, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
