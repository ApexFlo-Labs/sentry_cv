import sys
from pathlib import Path

# contract_image on sys.path so `import face_gate` and `import enrollment` work from any cwd.
_CI = str(Path(__file__).resolve().parents[2])
if _CI not in sys.path:
    sys.path.insert(0, _CI)
