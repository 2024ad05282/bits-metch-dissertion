"""Secret handling. The Prior Labs token lives only in the git-ignored ``.env`` file.

Nothing in this module returns, prints or logs a secret value: callers only learn whether a
value is present.
"""

from __future__ import annotations

import os
from pathlib import Path


def env_status(root: Path, token_env: str) -> dict[str, bool]:
    """Report whether ``.env`` exists and whether ``token_env`` is set (in .env or the OS)."""
    from dotenv import dotenv_values

    path = root / ".env"
    in_file = False
    if path.exists():
        values = dotenv_values(path)
        in_file = bool((values.get(token_env) or "").strip())
    in_os = bool(os.environ.get(token_env, "").strip())
    return {"env_file": path.exists(), "token_set": in_file or in_os}
