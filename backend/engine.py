"""
PetVision AI — Engine Layer (v7.0 - Long Prompt Support via Compel)
Generates veterinary health visualization images via Stable Diffusion.

Key improvements over v6:
  - Long prompt support: Uses Compel to chunk-encode prompts beyond the
    77-token CLIP limit, so the full natural language prompt (composition,
    subject, pose, condition, visibility, environment, style) is encoded
    and influences the generated image.
  - Portrait aspect ratio: 512×768 for full-body animal shots
  - DPM++ 2M Karras scheduler for sharpest results
  - Higher guidance: 9.0 for stronger prompt adherence
  - Watermark bar scales properly on larger images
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("PetVision.Engine")


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    filepath: str
    filename: str
    prompt_used: str
    generation_time_ms: float
    is_demo: bool = False
    source: str = "unknown"


@dataclass
class GenerationBatch:
    results: List[GenerationResult] = field(default_factory=list)
    total_time_ms: float = 0.0
    model_used: str = ""
    source: str = ""
    is_demo: bool = False
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_LOCAL_MODEL  = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_API_MODEL    = "stabilityai/stable-diffusion-xl-base-1.0"
FALLBACK_API_MODEL   = "black-forest-labs/FLUX.1-schnell"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

# ── Quality settings ────────────────────────────────────────────────────────
LOCAL_STEPS      = 40      # DPM++ Karras converges by step 35; 40 is safe
LOCAL_GUIDANCE   = 9.0     # Higher = more prompt-adherent (9.0 for medical conditions)
LOCAL_WIDTH      = 512     # SD 1.5 native width
LOCAL_HEIGHT     = 768     # Portrait ratio for full-body animal shots
API_WIDTH        = 768     # Higher res for API (more VRAM available)
API_HEIGHT       = 1024    # Portrait ratio for API engines too


# ---------------------------------------------------------------------------
# Local Diffusers Engine — with Compel long-prompt encoding
# ---------------------------------------------------------------------------

class LocalDiffusersEngine:
    """
    Full Stable Diffusion pipeline via `diffusers`.
    Uses DPM++ 2M Karras scheduler for sharpest results.
    Uses Compel for long-prompt encoding (>77 token support).
    """

    def __init__(self, model_id: str = DEFAULT_LOCAL_MODEL, hf_token: Optional[str] = None):
        self.model_id  = model_id
        self.hf_token  = hf_token
        self.pipe      = None
        self.compel    = None
        self.device    = "cpu"
        self.is_available = False
        self._loading  = False

    def initialize(self):
        if self.pipe is not None or self._loading:
            return
        self._loading = True
        try:
            import torch
            from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
            from diffusers import DPMSolverMultistepScheduler

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            logger.info(f"Loading {self.model_id} on {self.device} ...")

            is_xl = "xl" in self.model_id.lower()
            kwargs = {"torch_dtype": dtype}
            if self.hf_token:
                kwargs["token"] = self.hf_token

            if is_xl:
                self.pipe = StableDiffusionXLPipeline.from_pretrained(self.model_id, **kwargs)
            else:
                self.pipe = StableDiffusionPipeline.from_pretrained(self.model_id, **kwargs)

            # ── Swap to DPM++ 2M Karras for sharper output ──────────────────
            try:
                self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    self.pipe.scheduler.config,
                    algorithm_type="dpmsolver++",
                    use_karras_sigmas=True,
                )
                logger.info("Using DPM++ 2M Karras scheduler.")
            except Exception as e:
                logger.warning(f"Could not set DPM++ scheduler: {e}")

            self.pipe.to(self.device)

            try:
                self.pipe.enable_attention_slicing("max" if self.device == "cpu" else 1)
            except Exception:
                pass

            if self.device == "cuda":
                try:
                    self.pipe.enable_xformers_memory_efficient_attention()
                    logger.info("xFormers memory-efficient attention enabled.")
                except Exception:
                    pass

            # ── Initialize Compel for long-prompt encoding ──────────────────
            # This allows prompts >77 tokens to be fully encoded instead of
            # being silently truncated by CLIP's tokenizer.
            if not is_xl:
                try:
                    from compel import Compel
                    self.compel = Compel(
                        tokenizer=self.pipe.tokenizer,
                        text_encoder=self.pipe.text_encoder,
                        truncate_long_prompts=False,
                    )
                    logger.info("Compel long-prompt encoder initialized.")
                except ImportError:
                    logger.warning(
                        "Compel not installed — prompts will be truncated at 77 tokens. "
                        "Install with: pip install compel"
                    )
                    self.compel = None
            else:
                # SDXL has dual encoders; Compel setup differs — skip for now
                self.compel = None

            self.is_available = True
            logger.info(f"Pipeline ready on {self.device}.")
        except Exception as e:
            logger.error(f"Local pipeline init failed: {e}")
            self.is_available = False
        finally:
            self._loading = False

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_images: int = 1,
        width: int = LOCAL_WIDTH,
        height: int = LOCAL_HEIGHT,
        num_inference_steps: int = LOCAL_STEPS,
        guidance_scale: float = LOCAL_GUIDANCE,
        progress_callback: Optional[callable] = None,
    ) -> List[Image.Image]:

        if not self.pipe:
            if progress_callback:
                progress_callback(2, 100, "Downloading Stable Diffusion weights (~4GB)…")
            self.initialize()

        if not self.is_available or not self.pipe:
            raise RuntimeError("Local diffusers pipeline is not available.")

        images = []
        for i in range(num_images):
            prefix = f"[{i+1}/{num_images}] "

            def _cb(step, timestep, latents):
                if progress_callback:
                    pct = int((step / num_inference_steps) * 90) + 5
                    progress_callback(pct, 100, f"{prefix}Step {step}/{num_inference_steps}")

            # ── Build pipeline kwargs ───────────────────────────────────
            gen_kwargs = dict(
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                callback=_cb,
                callback_steps=1,
            )

            if self.compel is not None:
                # Use Compel to encode full-length prompt embeddings
                # This bypasses the 77-token CLIP truncation
                logger.info(
                    f"Encoding prompt via Compel "
                    f"(~{len(prompt.split())} words, "
                    f"~{int(len(prompt.split()) * 1.33)} est. tokens)"
                )
                prompt_embeds = self.compel(prompt)
                gen_kwargs["prompt_embeds"] = prompt_embeds

                # Encode negative prompt embeddings too, padded to match
                if negative_prompt:
                    neg_embeds = self.compel(negative_prompt)
                    # Pad to match lengths (Compel may produce different chunk counts)
                    prompt_embeds, neg_embeds = self.compel.pad_tokens_tensor_to_same_length(
                        prompt_embeds, neg_embeds
                    )
                    gen_kwargs["prompt_embeds"] = prompt_embeds
                    gen_kwargs["negative_prompt_embeds"] = neg_embeds
            else:
                # Fallback: pass raw strings (will be truncated at 77 tokens)
                gen_kwargs["prompt"] = prompt
                if negative_prompt:
                    gen_kwargs["negative_prompt"] = negative_prompt

            result = self.pipe(**gen_kwargs)
            images.append(result.images[0])

        return images


# ---------------------------------------------------------------------------
# API Engine
# ---------------------------------------------------------------------------

class APIEngine:
    """HuggingFace Inference API with multi-token rotation."""

    def __init__(self, tokens: List[str], model_id: str = DEFAULT_API_MODEL):
        self.tokens   = [t for t in tokens if t and t.strip() and t != "your_token_here"]
        self.model_id = model_id
        self.clients  = []
        self._idx     = 0
        self._init_clients()

    def _init_clients(self):
        if not self.tokens:
            return
        try:
            from huggingface_hub import InferenceClient
            for tok in self.tokens:
                self.clients.append(InferenceClient(token=tok))
            logger.info(f"API engine: {len(self.clients)} token(s).")
        except ImportError:
            logger.warning("huggingface_hub not installed — API engine disabled.")

    def _rotate(self):
        if len(self.clients) > 1:
            self._idx = (self._idx + 1) % len(self.clients)
            return True
        return False

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_images: int = 1,
        width: int = API_WIDTH,
        height: int = API_HEIGHT,
        guidance_scale: float = LOCAL_GUIDANCE,
        progress_callback: Optional[callable] = None,
        **kwargs,
    ) -> List[Image.Image]:

        if not self.clients:
            raise RuntimeError("No API tokens available.")

        if progress_callback:
            progress_callback(10, 100, "Sending request to HuggingFace API…")

        is_flux = "flux" in self.model_id.lower()
        if is_flux:
            # FLUX uses 1024×1024 square
            width, height = 1024, 1024
        elif "xl" in self.model_id.lower():
            # SDXL supports higher res portrait for full-body shots
            width, height = 768, 1024

        images = []
        for i in range(num_images):
            generated = False
            last_error = None
            for _ in range(len(self.clients)):
                client = self.clients[self._idx]
                try:
                    params = {
                        "prompt":        prompt,
                        "model":         self.model_id,
                        "width":         width,
                        "height":        height,
                    }
                    # Flux doesn't support negative_prompt or guidance_scale
                    if not is_flux:
                        if negative_prompt:
                            params["negative_prompt"] = negative_prompt
                        params["guidance_scale"] = guidance_scale

                    if progress_callback:
                        progress_callback(30 + i * 40, 100, f"Generating image {i+1}/{num_images}…")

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


# ---------------------------------------------------------------------------
# Demo Engine
# ---------------------------------------------------------------------------

class DemoEngine:
    """Generates styled placeholder images when no model is available."""

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_images: int = 1,
        width: int = 512,
        height: int = 512,
        progress_callback: Optional[callable] = None,
        **kwargs,
    ) -> List[Image.Image]:
        if progress_callback:
            progress_callback(20, 100, "Generating demo placeholder…")
        return [self._create(prompt, i, width, height) for i in range(num_images)]

    def _create(self, prompt: str, index: int, w: int, h: int) -> Image.Image:
        palettes = [
            [(10, 14, 39),  (0, 212, 255)],
            [(15, 10, 35),  (15, 240, 179)],
            [(20, 10, 30),  (180, 100, 255)],
            [(10, 20, 15),  (0, 255, 150)],
            [(25, 10, 10),  (255, 120, 80)],
        ]
        bg, accent = palettes[index % len(palettes)]
        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)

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

        for corner in [(20, 20), (w-80, 20), (20, h-80), (w-80, h-80)]:
            draw.line([corner, (corner[0]+60, corner[1])], fill=accent, width=2)
            draw.line([corner, (corner[0], corner[1]+60)], fill=accent, width=2)

        try:
            fl = ImageFont.truetype("arial.ttf", 28)
            fs = ImageFont.truetype("arial.ttf", 16)
            ft = ImageFont.truetype("arial.ttf", 12)
        except (OSError, IOError):
            fl = fs = ft = ImageFont.load_default()

        draw.text((cx, cy-60), "PetVision AI",           fill=accent,         font=fl, anchor="mm")
        draw.text((cx, cy),    f"Demo Image #{index+1}", fill=(200, 200, 200), font=fs, anchor="mm")
        short = prompt[:90] + "…" if len(prompt) > 90 else prompt
        draw.text((cx, cy+40), short, fill=(120, 120, 140), font=ft, anchor="mm")
        draw.text((cx, h-30), "AI-Generated Demo — Not a Real Photograph",
                  fill=(100, 100, 120), font=ft, anchor="mm")
        return img


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

class ImageEngine:
    """
    Orchestrates generation via: Local (diffusers) → API (HuggingFace) → Demo.
    Driven by EXECUTION_MODE env variable.
    """

    def __init__(self, hf_token: Optional[str] = None):
        self.mode       = os.getenv("EXECUTION_MODE", "auto").lower()
        local_model     = os.getenv("LOCAL_MODEL_ID", DEFAULT_LOCAL_MODEL)
        self.api_model  = os.getenv("API_MODEL_ID", DEFAULT_API_MODEL)

        tokens = []
        if hf_token:
            tokens.append(hf_token)
        for key in ["HF_TOKEN", "HF_TOKEN_BACKUP"] + [f"HF_TOKEN_{i}" for i in range(3, 10)]:
            val = os.getenv(key)
            if val and val.strip() and val != "your_token_here" and val not in tokens:
                tokens.append(val)

        self.local_engine = LocalDiffusersEngine(
            model_id=local_model,
            hf_token=tokens[0] if tokens else None,
        )
        self.api_engine  = APIEngine(tokens, self.api_model)
        self.demo_engine = DemoEngine()

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"ImageEngine | mode={self.mode} | tokens={len(tokens)}")

    @property
    def is_available(self):
        return self.local_engine.is_available or bool(self.api_engine.clients)

    @property
    def model(self):
        return self.local_engine.model_id if self.mode == "local" else self.api_model

    def _can_try_local(self) -> bool:
        try:
            import torch      # noqa
            import diffusers  # noqa
            return True
        except ImportError:
            return False

    def _chain(self):
        chain = []
        if self.mode == "local":
            chain += [(self.local_engine, "local"), (self.api_engine, "api")]
        elif self.mode == "api":
            chain += [(self.api_engine, "api")]
        elif self.mode == "demo":
            pass
        else:  # auto
            chain += [(self.local_engine, "local"), (self.api_engine, "api")]
        chain.append((self.demo_engine, "demo"))
        return chain

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_images: int = 1,
        width: int = LOCAL_WIDTH,
        height: int = LOCAL_HEIGHT,
        progress_callback: Optional[callable] = None,
    ) -> GenerationBatch:

        num_images  = max(1, min(5, num_images))
        batch_start = time.time()

        if progress_callback:
            progress_callback(3, 100, "Initialising engine…")

        for engine, source in self._chain():
            if source == "local" and not self._can_try_local():
                continue
            if source == "api" and not self.api_engine.clients:
                continue

            try:
                logger.info(f"Trying '{source}' engine…")

                # Use quality-optimised settings per engine type
                gen_kwargs: dict = dict(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_images=num_images,
                    progress_callback=progress_callback,
                )
                if source == "local":
                    gen_kwargs.update(
                        width=LOCAL_WIDTH,
                        height=LOCAL_HEIGHT,
                        num_inference_steps=LOCAL_STEPS,
                        guidance_scale=LOCAL_GUIDANCE,
                    )
                elif source == "api":
                    gen_kwargs.update(
                        width=API_WIDTH,
                        height=API_HEIGHT,
                        guidance_scale=LOCAL_GUIDANCE,
                    )
                else:
                    gen_kwargs.update(width=512, height=512)

                images = engine.generate(**gen_kwargs)

                results = []
                for img in images:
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

                total_ms = (time.time() - batch_start) * 1000
                per_img  = total_ms / max(len(results), 1)
                for r in results:
                    r.generation_time_ms = round(per_img, 1)

                return GenerationBatch(
                    results=results,
                    total_time_ms=round(total_ms, 1),
                    model_used=getattr(engine, "model_id", "demo-placeholder"),
                    source=source,
                    is_demo=(source == "demo"),
                )

            except Exception as e:
                logger.warning(f"'{source}' failed: {e}")
                continue

        return GenerationBatch(
            results=[],
            total_time_ms=round((time.time() - batch_start) * 1000, 1),
            model_used="none",
            source="error",
            is_demo=True,
            error="All engines failed.",
        )

    def _apply_ethics_watermark(self, img: Image.Image) -> Image.Image:
        """Burn ethics disclaimer watermark into every output."""
        w, h   = img.size
        bar_h  = max(32, h // 16)

        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        d.rectangle([0, h - bar_h, w, h], fill=(0, 0, 0, 180))

        img_rgba   = img.convert("RGBA")
        composited = Image.alpha_composite(img_rgba, overlay)
        img        = composited.convert("RGB")

        draw = ImageDraw.Draw(img)
        text = "AI-GENERATED ILLUSTRATION \u2022 EDUCATIONAL USE ONLY \u2022 NOT CLINICAL ADVICE"
        try:
            font_size = max(11, w // 45)
            font = ImageFont.truetype("arial.ttf", font_size)
        except (OSError, IOError):
            font = ImageFont.load_default()

        draw.text((w // 2, h - bar_h // 2), text, fill=(255, 255, 255), font=font, anchor="mm")
        return img

    def image_to_base64(self, filepath: str) -> str:
        with open(filepath, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
