"""
PetVision AI — Agent Layer (v4.0 - Local Optimized)
Compressed tags to respect SD 1.5 77-token limits.
"""

from dataclasses import dataclass, field

@dataclass
class PromptBundle:
    structured_prompt: str
    negative_prompt: str
    naive_prompt: str
    input_summary: dict = field(default_factory=dict)

ENVIRONMENTS = {
    "veterinary clinic": "vet clinic room, clean floor",
    "home": "living room floor",
    "outdoor": "park grass",
    "shelter": "animal shelter floor",
}

CAMERA_STYLE = "photo, 8k resolution, highly detailed, veterinary photography, anatomically accurate"

# Strict block list for SD1.5 mutant legs and scene occlusion
BASE_NEGATIVE = "multiple dogs, mutations, text, deformed, extra limbs, extra legs, strange anatomy, cartoon, blurry, low quality, table blocking view, occluded body"

CONDITIONS_DOG = {
    "healthy": {
        "tags": "standing, normal stance, healthy coat",
        "sev": {"mild": "", "moderate": "", "severe": ""},
        "neg": "injured, wound, sick, limp, red skin, sad"
    },
    "injured_leg": {
        "tags": "sitting patiently, holding one front paw up in the air, obvious limp pain",
        "sev": {"mild": "mildly", "moderate": "obviously", "severe": "severely"},
        "neg": "standing on four legs, walking, healthy dog"
    },
    "bandaged_limb": {
        "tags": "sitting, thick white medical bandage cast on one front leg",
        "sev": {"mild": "small bandage", "moderate": "thick wrapped bandage", "severe": "huge full-leg plaster cast"},
        "neg": "four bare legs, healthy dog"
    },
    "swollen_joint": {
        "tags": "standing, inflamed fat swollen knee joint, red puffy leg",
        "sev": {"mild": "slightly", "moderate": "very", "severe": "extremely giant"},
        "neg": "smooth legs, normal joints, healthy dog"
    },
    "open_wound": {
        "tags": "red bleeding laceration, raw cut open wound on shoulder",
        "sev": {"mild": "small scratch", "moderate": "deep cut", "severe": "huge severe gash"},
        "neg": "smooth skin, uninjured, healthy coat"
    },
    "skin_rash": {
        "tags": "red patchy irritated skin, itchy bumpy rash on belly",
        "sev": {"mild": "pinkish", "moderate": "angry red", "severe": "severe bloody red"},
        "neg": "clean skin, healthy coat"
    },
    "hair_loss": {
        "tags": "patchy missing fur, bald spots, exposed bare pink skin",
        "sev": {"mild": "thin fur", "moderate": "bald spot", "severe": "completely hairless sections"},
        "neg": "thick fluffy coat, normal fur"
    },
    "conjunctivitis": {
        "tags": "red swollen eye, gooey yellow tears, squinting shut",
        "sev": {"mild": "pinkish", "moderate": "red weeping", "severe": "crusty infected"},
        "neg": "clear eyes, open eyes, healthy dog"
    },
    "ear_infection": {
        "tags": "head tilted, bright red inflamed inner ear, dark wax",
        "sev": {"mild": "pink", "moderate": "red", "severe": "swollen bleeding"},
        "neg": "clean pale ears, alert ears, symmetrical"
    },
    "obesity": {
        "tags": "very fat overweight distended belly, thick neck",
        "sev": {"mild": "chunky", "moderate": "obese", "severe": "massively giant obese fat"},
        "neg": "skinny, lean, ribs, fit"
    },
    "underweight": {
        "tags": "malnourished skinny, pronounced hips, visible ribs skeleton",
        "sev": {"mild": "thin", "moderate": "very skinny", "severe": "emaciated starving severely thin"},
        "neg": "fat, thick, obese, chunky, healthy weight"
    },
    "post_surgery": {
        "tags": "shaved rectangular skin patch, black surgical stitches, incision line",
        "sev": {"mild": "few stitches", "moderate": "long stitch line", "severe": "huge jagged stitches"},
        "neg": "unbroken fur, flawless skin, uninjured"
    },
    "hot_spot": {
        "tags": "wet weeping circular sore on back, matted bleeding fur",
        "sev": {"mild": "small pink", "moderate": "raw red", "severe": "giant severe bloody"},
        "neg": "perfect coat, clean fur, healthy dog"
    }
}

class PetPromptAgent:
    def build_prompts(
        self, animal: str, breed: str, condition: str, environment: str, severity: str = "moderate"
    ) -> PromptBundle:
        pet = "dog"
        breed_clean = breed.strip() if breed.strip() else "Mixed breed"
        cond_key = condition.lower().strip().replace(" ", "-").replace(" ", "_").replace("(", "").replace(")", "")
        # Hot spot (inflamed skin) -> hot_spot_inflamed_skin
        # Let's map dynamically since user keys changed slightly
        if "injured" in cond_key: cond_key = "injured_leg"
        elif "bandage" in cond_key: cond_key = "bandaged_limb"
        elif "swollen" in cond_key: cond_key = "swollen_joint"
        elif "wound" in cond_key: cond_key = "open_wound"
        elif "rash" in cond_key: cond_key = "skin_rash"
        elif "loss" in cond_key or "alopecia" in cond_key: cond_key = "hair_loss"
        elif "conjunct" in cond_key or "eye" in cond_key: cond_key = "conjunctivitis"
        elif "ear" in cond_key: cond_key = "ear_infection"
        elif "obes" in cond_key: cond_key = "obesity"
        elif "underweight" in cond_key: cond_key = "underweight"
        elif "surgery" in cond_key: cond_key = "post_surgery"
        elif "hot" in cond_key: cond_key = "hot_spot"
        elif "healthy" in cond_key: cond_key = "healthy"

        env_key = environment.lower().strip()
        sev_key = str(severity).lower().strip() if severity else "moderate"
        
        if sev_key in ["1", "2"]: sev_key = "mild"
        elif sev_key in ["4", "5"]: sev_key = "severe"
        elif sev_key == "3": sev_key = "moderate"
        
        is_healthy = (cond_key == "healthy")

        subj = f"one single {breed_clean} {pet}, full body"
        env = ENVIRONMENTS.get(env_key, ENVIRONMENTS["veterinary clinic"])
        
        cdata = CONDITIONS_DOG.get(cond_key, CONDITIONS_DOG["injured_leg"])
        tags = cdata["tags"]
        sev = cdata["sev"].get(sev_key, "") if not is_healthy else ""
        
        sty = CAMERA_STYLE
        
        components = [subj, sev, tags, env, sty]
        structured_prompt = ", ".join(c for c in components if c).replace(" ,", ",")
        
        neg_parts = [BASE_NEGATIVE]
        if cdata.get("neg"):
            neg_parts.append(cdata["neg"])
        negative_prompt = ", ".join(neg_parts)
        
        naive = f"A {breed_clean} {pet} with {condition}" if not is_healthy else f"A healthy {breed_clean} {pet}"

        return PromptBundle(
            structured_prompt=structured_prompt,
            negative_prompt=negative_prompt,
            naive_prompt=naive,
            input_summary={"animal": animal, "breed": breed_clean, "condition": condition, "environment": environment, "severity": sev_key}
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
        }
