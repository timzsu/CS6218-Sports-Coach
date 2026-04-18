"""
Central path configuration for the tennis-coach project.

Every module that needs a filesystem path imports from here
instead of computing its own Path(__file__).parents[N] chains.
"""
from pathlib import Path

# paths.py lives at codebase/src/tennis_coach/paths.py
# parents: [0]=tennis_coach/ [1]=src/ [2]=codebase/
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT: Path = REPO_ROOT.parent  # development/

# External resources (outside repo)
DATA_CSV: Path = WORKSPACE_ROOT / "data" / "tennisabstract-v2-combined.csv"
SCRIPTS_DIR: Path = WORKSPACE_ROOT / "scripts"
PAT_EXE: Path = WORKSPACE_ROOT / "tools" / "PAT351" / "PAT3.Console.exe"

# In-repo assets
ASSETS_DIR: Path = REPO_ROOT / "assets"
TEMPLATE_PCSP: Path = ASSETS_DIR / "templates" / "template_merged.pcsp"
GRADIENT_KNOBS_JSON: Path = ASSETS_DIR / "data" / "gradient_knobs.json"

# Configuration
LLM_CONFIG_YAML: Path = REPO_ROOT / ".llm_config.yaml"

# Traces (written at runtime, gitignored)
TRACES_DIR: Path = REPO_ROOT / "traces"
