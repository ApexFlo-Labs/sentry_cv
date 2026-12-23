"""Build steps 1-2 only (her code + every patch, no C build, no image) into a folder, for patch tests.
Uses build.sh itself up to "== 3." with the clean-checkout, GPU_DEBS and allow-list checks left out."""
import os
import subprocess
from pathlib import Path

CI = Path(__file__).resolve().parents[2]
HOS_MODELS = os.environ.get("HOS_MODELS", str(Path.home() / "Documents/v9-hos-2026-12-22/models"))


def build(work: Path) -> Path:
    script = []
    for line in (CI / "build.sh").read_text().splitlines():
        if line.startswith('echo "== 3.'):
            break
        if "status --porcelain" in line or "GPU_DEBS not set" in line or "check_env_allowlist" in line:
            continue
        script.append(line.replace('cd "$(dirname "$0")"', f'cd "{CI}"'))
    (work / "steps12.sh").write_text("\n".join(script) + "\n")
    env = dict(os.environ, WORK_DIR=str(work / "w"), HOS_MODELS=HOS_MODELS)
    run = subprocess.run(["bash", str(work / "steps12.sh")], env=env, capture_output=True, text=True)
    (work / "steps12.log").write_text(run.stdout + run.stderr)
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    return work / "w/context/dls/home/chandana_optimization"
