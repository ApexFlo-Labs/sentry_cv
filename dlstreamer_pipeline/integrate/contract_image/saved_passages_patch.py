"""Build the warehouse camera engine from the same assembled V9 source as the standard engine."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys


def apply(root):
    root = Path(root)
    files = {
        "integrate9.py": "integrate9_passages.py",
        "event_worker_shm.py": "passage_worker.py",
        "v8code/pipeline/v8_events.py": "v8code/pipeline/passage_events.py",
    }
    with TemporaryDirectory() as temp:
        stage = Path(temp)
        for path in files:
            (stage / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / path, stage / path)
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i",
             str(Path(__file__).with_name("saved_passages.patch").resolve())],
            cwd=stage, check=True,
        )
        for source, target in files.items():
            code = (stage / source).read_text()
            if source == "integrate9.py":
                # Covers both the initial process and cameras added or restarted later.
                code = code.replace("event_worker_shm", "passage_worker")
            elif source == "event_worker_shm.py":
                code = code.replace("from pipeline.v8_events import", "from pipeline.passage_events import")
                code = code.replace("from pipeline import v8_events as", "from pipeline import passage_events as")
            (root / target).write_text(code)


if __name__ == "__main__":
    apply(sys.argv[1])
