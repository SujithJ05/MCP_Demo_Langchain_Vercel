import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# Isolate tests from a developer's real .env and services.
for var in ("GROQ_API_KEY", "DD_API_KEY", "DD_APP_KEY", "DD_SITE", "AGENT_API_KEY", "LOGS_API_KEY",
            "PUBLIC_BASE_URL",
            "VERCEL_ENV", "VERCEL_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
    os.environ.pop(var, None)

# app.py calls load_dotenv() at import; keep a developer's real .env out of the tests.
import dotenv  # noqa: E402

dotenv.load_dotenv = lambda *a, **k: False
