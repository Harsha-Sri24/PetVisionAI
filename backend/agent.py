"""
PetVision AI — Agent Layer (v8.0 - Natural Language Prompt Architecture)
Generates structured natural language prompts for veterinary clinical photography.

All weighted syntax (e.g., "(full body:1.5)") and comma-separated keyword stacking
have been removed. Prompts are clean, ordered paragraphs following a strict 7-part
sentence structure:

  1. Composition & camera framing  (highest priority)
  2. Subject definition             (single animal, species, breed)
  3. Pose & orientation             (affected area facing camera)
  4. Medical condition               (concise, anatomically accurate)
  5. Visibility enforcement          (condition is the visual focus)
  6. Environment                     (clean clinical setting)
  7. Style                           (realistic photography, lighting, focus)

No cropped, zoomed-in, or partial-body compositions are ever allowed.
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class PromptBundle:
    structured_prompt: str
    negative_prompt: str
    naive_prompt: str
    input_summary: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Negative Prompt — Natural language anti-crop and quality guards
# ---------------------------------------------------------------------------
BASE_NEGATIVE = (
    "cartoon, anime, painting, text, watermark, signature, "
    "deformed, extra limbs, extra legs, extra paws, fused limbs, "
    "floating parts, bad anatomy, mutation, disfigured, "
    "multiple animals, two dogs, two cats, "
    "close-up, portrait, headshot, cropped, out of frame, cut off at waist, "
    "table blocking view, occluded body, obstructed legs, "
    "human hands, human face, person"
)

# ---------------------------------------------------------------------------
# Condition Definitions — Pure natural language, no weights or tags
# Each entry includes:
#   pose:       how the animal should be positioned so the condition is visible
#   desc:       severity-keyed clinical descriptions in plain sentences
#   focus:      what visibility statement to reinforce
#   neg:        condition-specific negative terms
# ---------------------------------------------------------------------------
CONDITIONS: Dict[str, Dict] = {
    "healthy": {
        "pose": "standing upright in a relaxed, alert posture with all four legs planted firmly on the ground",
        "desc": {
            "mild": "The animal appears healthy with a clean, glossy coat, bright eyes, and strong limbs showing no signs of injury or illness.",
            "moderate": "The animal appears healthy with a clean, glossy coat, bright eyes, and strong limbs showing no signs of injury or illness.",
            "severe": "The animal appears healthy with a clean, glossy coat, bright eyes, and strong limbs showing no signs of injury or illness.",
        },
        "focus": "The overall healthy condition of the animal is clearly visible across its entire body.",
        "neg": "limping, wound, injury, redness, sick, bandage",
    },
    "injured_leg": {
        "pose": "sitting patiently with the injured front paw lifted slightly off the ground and angled toward the camera",
        "desc": {
            "mild": "The animal has a mildly bruised and slightly swollen front paw, with subtle discoloration visible around the affected area.",
            "moderate": "The animal has an obviously swollen and injured front paw, with noticeable inflammation and bruising extending up the lower leg.",
            "severe": "The animal has a severely swollen and deeply bruised front leg, with significant inflammation from the paw up through the limb.",
        },
        "focus": "The injured paw and leg are the primary visual focus of the image, clearly visible and identifiable within the full-body composition.",
        "neg": "standing on four legs, walking normally, symmetrical legs, healthy legs",
    },
    "bandaged_limb": {
        "pose": "sitting calmly with the bandaged front leg extended slightly forward and angled toward the camera",
        "desc": {
            "mild": "The animal has a small white medical bandage wrap neatly applied around its front paw.",
            "moderate": "The animal has a thick white medical bandage wrap covering its front leg from paw to mid-limb.",
            "severe": "The animal has a full-length plaster cast encasing its entire front leg from paw to shoulder.",
        },
        "focus": "The bandaged limb is the primary visual focus, clearly visible and identifiable within the full-body composition.",
        "neg": "four bare healthy legs, no bandage, clean unwrapped legs",
    },
    "swollen_joint": {
        "pose": "standing still with the affected leg positioned closest to the camera, weight shifted slightly off the swollen joint",
        "desc": {
            "mild": "The animal has a slightly puffy and mildly inflamed knee joint on one leg, with subtle swelling visible compared to the other limbs.",
            "moderate": "The animal has a noticeably swollen and reddened knee joint, with visible inflammation and heat around the affected area.",
            "severe": "The animal has a grotesquely swollen and severely inflamed knee joint that bulges outward significantly, with intense redness.",
        },
        "focus": "The swollen joint is the primary visual focus, clearly visible and identifiable within the full-body composition.",
        "neg": "smooth straight legs, normal joints, slim legs",
    },
    "open_wound": {
        "pose": "lying down on its side with the wounded shoulder area facing upward toward the camera",
        "desc": {
            "mild": "The animal has a small superficial scratch on its shoulder, with minor redness and slight disruption to the fur.",
            "moderate": "The animal has a deep cut on its shoulder exposing raw pink tissue, with blood visible around the wound edges.",
            "severe": "The animal has a large gaping laceration on its shoulder with exposed flesh, active bleeding, and significant tissue damage.",
        },
        "focus": "The open wound is the primary visual focus, clearly visible and identifiable within the full-body composition.",
        "neg": "perfect coat, smooth skin, unbroken skin, clean fur",
    },
    "skin_rash": {
        "pose": "standing with its belly and underside angled toward the camera, legs spread slightly to expose the affected skin",
        "desc": {
            "mild": "The animal has a light pink spotty irritation on its belly, with a few scattered raised bumps visible on the skin.",
            "moderate": "The animal has an inflamed red rash spreading across its belly, with raised bumps and irritated patches clearly visible.",
            "severe": "The animal has a large raw and weeping rash covering most of its belly, with severely inflamed, bleeding skin and extensive hair loss in the area.",
        },
        "focus": "The skin rash is the primary visual focus, clearly visible and identifiable within the full-body composition.",
        "neg": "clean skin, healthy smooth belly, perfect coat",
    },
    "hair_loss": {
        "pose": "standing in a three-quarter profile with the areas of hair loss facing the camera",
        "desc": {
            "mild": "The animal has a few small patches of thinning fur, with slightly reduced coat density in localized areas.",
            "moderate": "The animal has multiple noticeable bald spots exposing bare pink skin beneath, scattered across the torso and flanks.",
            "severe": "The animal has extensive alopecia with large areas of completely bare skin exposed across most of its body, with only sparse patches of remaining fur.",
        },
        "focus": "The areas of hair loss are the primary visual focus, clearly visible and identifiable within the full-body composition.",
        "neg": "thick healthy full fluffy coat, dense fur",
    },
    "conjunctivitis": {
        "pose": "sitting facing the camera with its head level and slightly tilted so the affected eye is prominently visible",
        "desc": {
            "mild": "The animal has a pinkish, slightly watery eye with minor irritation and subtle redness around the eyelid.",
            "moderate": "The animal has a red, weeping eye with visible yellow-green discharge and moderate swelling of the surrounding tissue.",
            "severe": "The animal has a heavily crusted, infected eye that is nearly sealed shut with thick discharge and severe swelling.",
        },
        "focus": "The affected eye is the primary visual focus, clearly visible and identifiable within the full-body composition.",
        "neg": "clear bright eyes, wide open healthy eyes, clean face",
    },
    "ear_infection": {
        "pose": "sitting with its head tilted to expose the affected ear canal directly toward the camera",
        "desc": {
            "mild": "The animal has a pinkish inner ear with slight irritation and minimal wax buildup visible inside the ear canal.",
            "moderate": "The animal has a red and inflamed ear canal with visible dark wax discharge and noticeable swelling of the inner ear tissue.",
            "severe": "The animal has a severely infected ear with thick dark discharge, bleeding, and intense redness throughout the ear canal.",
        },
        "focus": "The infected ear is the primary visual focus, clearly visible and identifiable within the full-body composition.",
        "neg": "clean pale ears, symmetrical head, healthy pale inner ear",
    },
    "obesity": {
        "pose": "standing in a side profile with its full body length visible, emphasizing the body contour and abdomen",
        "desc": {
            "mild": "The animal has a noticeably rounded body with reduced waist definition and a slightly thickened neck.",
            "moderate": "The animal is visibly obese with a large hanging belly, thick neck, and no discernible waistline when viewed from the side.",
            "severe": "The animal is morbidly obese with a massive pendulous belly nearly touching the ground, an extremely thick neck, and heavily padded limbs.",
        },
        "focus": "The animal's obese body condition is the primary visual focus, clearly assessable within the full-body side-profile composition.",
        "neg": "thin, lean, fit, ribs showing, slim, athletic",
    },
    "underweight": {
        "pose": "standing in a three-quarter profile with its ribcage and hip bones angled toward the camera",
        "desc": {
            "mild": "The animal has a thin, narrow body with slightly visible rib outlines and a tucked abdomen.",
            "moderate": "The animal is underweight with clearly protruding ribs, prominent hip bones, and a severely tucked abdomen.",
            "severe": "The animal is emaciated with a skeletal appearance, every rib and vertebra sharply visible, sunken flanks, and hollow musculature.",
        },
        "focus": "The animal's underweight body condition is the primary visual focus, clearly assessable within the full-body composition.",
        "neg": "fat, obese, chunky, thick coat, round, well-fed",
    },
    "post_surgery": {
        "pose": "lying on its side with the surgical site facing upward toward the camera",
        "desc": {
            "mild": "The animal has a small shaved patch on its abdomen with a neat row of a few surgical stitches and minimal redness.",
            "moderate": "The animal has a rectangular shaved area on its abdomen with a long line of dark surgical sutures and moderate redness along the incision.",
            "severe": "The animal has a large shaved area on its abdomen with an extensive row of surgical staples, significant bruising, and swelling around the incision site.",
        },
        "focus": "The surgical site is the primary visual focus, clearly visible and identifiable within the full-body composition.",
        "neg": "unbroken fur, unshaved, flawless skin, perfect coat",
    },
    "hot_spot": {
        "pose": "sitting with its back and the affected area angled toward the camera",
        "desc": {
            "mild": "The animal has a small, moist, reddened circular sore on its back with slightly matted fur around the edges.",
            "moderate": "The animal has a raw, weeping hot spot sore on its back with oozing moisture, matted surrounding fur, and visible hair loss around the lesion.",
            "severe": "The animal has a large, severely inflamed ulcerated hot spot on its back with extensive tissue damage, heavy oozing, and complete hair loss in the surrounding area.",
        },
        "focus": "The hot spot lesion is the primary visual focus, clearly visible and identifiable within the full-body composition.",
        "neg": "perfect clean coat, healthy dry fur, smooth back",
    },
}

# ---------------------------------------------------------------------------
# Breed appearance references (used to ground the subject description)
# ---------------------------------------------------------------------------
BREED_HINTS: Dict[str, str] = {
    "golden retriever": "with a golden-furred coat",
    "labrador retriever": "with a sleek yellow coat",
    "german shepherd": "with a tan and black saddle-marked coat",
    "french bulldog": "with bat-like ears and a short smooth coat",
    "pug": "with a wrinkled face and fawn-colored coat",
    "beagle": "with a tricolor hound coat",
    "rottweiler": "with a muscular build and black-and-tan markings",
    "siberian husky": "with striking blue eyes and a thick double coat",
    "boxer": "with a muscular build and brindle coat pattern",
    "dachshund": "with a long, low-slung body",
    "doberman pinscher": "with a sleek black-and-rust coat and pointed ears",
    "border collie": "with a black-and-white herding coat",
    "cocker spaniel": "with long, silky flowing ears and coat",
    "chihuahua": "with a tiny, compact body",
    "shih tzu": "with a long, silky coat",
}

# ---------------------------------------------------------------------------
# Environment descriptions in natural language
# ---------------------------------------------------------------------------
ENVIRONMENTS: Dict[str, str] = {
    "veterinary clinic": "a clean, well-lit veterinary examination room with white walls and a smooth clinical floor",
    "home": "a clean, well-lit living room with a smooth wood floor and soft natural light from a window",
    "outdoor": "a clean outdoor park setting with short green grass and bright sunshine",
    "shelter": "a clean animal shelter environment with simple concrete flooring and overhead lighting",
}


class PetPromptAgent:
    def _normalize_condition(self, condition: str) -> str:
        c = condition.lower().strip()
        if "healthy" in c: return "healthy"
        if "injured" in c: return "injured_leg"
        if "bandage" in c: return "bandaged_limb"
        if "swollen" in c: return "swollen_joint"
        if "wound" in c: return "open_wound"
        if "rash" in c: return "skin_rash"
        if "loss" in c or "alopecia" in c: return "hair_loss"
        if "conjunct" in c or "eye" in c: return "conjunctivitis"
        if "ear" in c: return "ear_infection"
        if "obes" in c: return "obesity"
        if "underweight" in c: return "underweight"
        if "surgery" in c: return "post_surgery"
        if "hot" in c or "spot" in c: return "hot_spot"
        return "healthy"

    def _normalize_severity(self, severity) -> str:
        s = str(severity).lower().strip()
        if s in ("1", "2", "mild", "very_mild", "very mild"): return "mild"
        if s in ("4", "5", "severe", "notable"): return "severe"
        return "moderate"

    def _count_tokens_approx(self, text: str) -> int:
        """Approximate CLIP token count. CLIP tokenizes ~0.75 words per token on average."""
        words = [w for w in text.split() if w]
        return int(len(words) * 1.33)  # CLIP averages ~1.33 tokens per word

    def build_prompts(
        self, animal: str, breed: str, condition: str, environment: str, severity: str = "moderate"
    ) -> PromptBundle:
        breed_clean = breed.strip() if breed.strip() else "mixed breed"
        cond_key = self._normalize_condition(condition)
        sev_key = self._normalize_severity(severity)
        env_key = environment.lower().strip()

        cdata = CONDITIONS.get(cond_key, CONDITIONS["healthy"])
        is_healthy = (cond_key == "healthy")

        breed_hint = BREED_HINTS.get(breed_clean.lower(), "")
        env_desc = ENVIRONMENTS.get(env_key, ENVIRONMENTS["veterinary clinic"])

        # ── Sentence 1: Composition & Camera Framing ────────────────────
        composition = (
            "A medium-wide veterinary clinical photograph taken from eye level, "
            "showing the entire animal fully in frame from head to paws with no cropping."
        )

        # ── Sentence 2: Subject Definition ──────────────────────────────
        if breed_hint:
            subject = f"A single {breed_clean} {breed_hint} is the only animal in the scene."
        else:
            subject = f"A single {breed_clean} dog is the only animal in the scene."

        # ── Sentence 3: Pose & Orientation ──────────────────────────────
        pose = f"The animal is {cdata['pose']}."

        # ── Sentence 4: Medical Condition ───────────────────────────────
        condition_desc = cdata["desc"].get(sev_key, cdata["desc"]["moderate"])

        # ── Sentence 5: Visibility Enforcement ──────────────────────────
        visibility = cdata["focus"]

        # ── Sentence 6: Environment ─────────────────────────────────────
        environment_desc = f"The setting is {env_desc}, with minimal visual distractions."

        # ── Sentence 7: Style ───────────────────────────────────────────
        style = (
            "The image is rendered in the style of realistic veterinary clinical photography "
            "with natural lighting, high detail, and sharp focus throughout."
        )

        # ── Assemble the structured prompt as a clean paragraph ─────────
        structured_prompt = " ".join([
            composition,
            subject,
            pose,
            condition_desc,
            visibility,
            environment_desc,
            style,
        ])

        # ── Negative prompt (unchanged, still comma-separated for SD) ──
        negative_prompt = BASE_NEGATIVE + ", " + cdata.get("neg", "")

        # ── Naive prompt for comparison ─────────────────────────────────
        if is_healthy:
            naive = f"A healthy {breed_clean} dog."
        else:
            naive = f"A {breed_clean} dog with {condition}."

        return PromptBundle(
            structured_prompt=structured_prompt,
            negative_prompt=negative_prompt,
            naive_prompt=naive,
            input_summary={
                "animal": animal,
                "breed": breed_clean,
                "condition": condition,
                "environment": environment,
                "severity": sev_key,
                "approx_tokens": self._count_tokens_approx(structured_prompt),
            }
        )

    def preview_prompt(self, animal: str, breed: str, condition: str, environment: str, severity: str = "moderate") -> dict:
        b = self.build_prompts(animal, breed, condition, environment, severity)
        return {
            "structured_prompt": b.structured_prompt,
            "negative_prompt": b.negative_prompt,
            "naive_prompt": b.naive_prompt,
            "input_summary": b.input_summary,
            "prompt_word_count": len(b.structured_prompt.split()),
            "naive_word_count": len(b.naive_prompt.split()),
            "approx_clip_tokens": b.input_summary.get("approx_tokens", 0),
        }
