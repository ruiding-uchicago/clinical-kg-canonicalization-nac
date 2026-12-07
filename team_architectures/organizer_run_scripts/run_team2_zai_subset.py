"""Wrapper for team2's kg_extraction_v5_1: route OpenAI client to Z.AI Coding endpoint.

Env vars:
  ZAI_KEY  Z.AI Coding API key (passed via Authorization Bearer)

CLI args are forwarded to v5_1.main() — typically:
  --output ./team2_v51_kg --res-ids RES02xx RES02yy ...

Multiple instances can run in parallel writing to the same output dir;
v5_1 has resume support (skips files that already exist).
"""

import os
import sys
from pathlib import Path

ZAI_KEY = os.environ.get("ZAI_KEY")
if not ZAI_KEY:
    sys.exit("ZAI_KEY env var required")

TEAM2_ROOT = Path("/home/ruiding/Hackathon2026/participant_submissions/team2_extracted/LLM_team2/Clinical_KG_OS_LLM")
sys.path.insert(0, str(TEAM2_ROOT / "src"))

# Monkey-patch openai.OpenAI BEFORE v5 imports it
import openai
_orig_OpenAI = openai.OpenAI


def _patched_OpenAI(*args, **kwargs):
    kwargs["base_url"] = "https://api.z.ai/api/coding/paas/v4"
    kwargs["api_key"] = ZAI_KEY
    return _orig_OpenAI(*args, **kwargs)


openai.OpenAI = _patched_OpenAI

# Now import the team's modules
from Clinical_KG_OS_LLM import kg_extraction_v5 as _v5
from Clinical_KG_OS_LLM import kg_extraction_v5_1 as _v51

# Override model: Z.AI Coding uses bare "glm-4.7-flash", not "z-ai/..."
_v5.OPENROUTER_MODEL = "glm-4.7-flash"
_v51.OPENROUTER_MODEL = "glm-4.7-flash"

# v5_1.main reads api_keys.json from cwd; ensure it exists with any non-empty key
api_keys_path = Path("api_keys.json")
if not api_keys_path.exists():
    api_keys_path.write_text('{"openrouter": "placeholder-not-actually-used"}\n')

# Forward to v5_1.main
_v51.main()
