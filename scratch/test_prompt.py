"""Quick test of the new natural language prompt architecture."""
import sys
sys.path.insert(0, ".")
from backend.agent import PetPromptAgent

a = PetPromptAgent()

# Test 1: Severe injured leg
print("=" * 70)
print("TEST 1: Severe Injured Leg — Golden Retriever")
print("=" * 70)
p = a.preview_prompt("dog", "Golden Retriever", "injured_leg", "veterinary clinic", "severe")
print(p["structured_prompt"])
print()
print(f"Words: {p['prompt_word_count']}  |  Approx CLIP tokens: {p['approx_clip_tokens']}")
print(f"Severity: {p['input_summary']['severity']}")
print()

# Test 2: Mild conjunctivitis
print("=" * 70)
print("TEST 2: Mild Conjunctivitis — Pug")
print("=" * 70)
p2 = a.preview_prompt("dog", "Pug", "conjunctivitis", "home", "mild")
print(p2["structured_prompt"])
print()
print(f"Words: {p2['prompt_word_count']}  |  Approx CLIP tokens: {p2['approx_clip_tokens']}")
print(f"Severity: {p2['input_summary']['severity']}")
print()

# Test 3: Healthy baseline
print("=" * 70)
print("TEST 3: Healthy — Mixed Breed (outdoor)")
print("=" * 70)
p3 = a.preview_prompt("dog", "", "healthy", "outdoor", "moderate")
print(p3["structured_prompt"])
print()
print(f"Words: {p3['prompt_word_count']}  |  Approx CLIP tokens: {p3['approx_clip_tokens']}")
print()

# Test 4: Negative prompt sample
print("=" * 70)
print("NEGATIVE PROMPT (injured_leg)")
print("=" * 70)
print(p["negative_prompt"])
