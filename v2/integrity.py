"""File identities and atomic records shared by the two command entry points."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V1 = ROOT / "demos/g1_heuristic_walk"
SELECTED = V1 / "artifacts/selected.json"
LOCK = HERE / "evaluator.lock.json"
PROTOCOL = HERE / "protocol.json"


def digest(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    return digest(path.read_bytes())


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            + "\n").encode()


def read(path):
    return json.loads(path.read_text())


def atomic(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as temp:
        try:
            temp.write(encoded(value))
            temp.flush()
            os.fsync(temp.fileno())
            os.replace(temp.name, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def verify(expected_lock, root=ROOT):
    lock_path = root / "v2/evaluator.lock.json"
    if file_hash(lock_path) != expected_lock:
        raise ValueError("evaluator lock digest mismatch")
    lock = read(lock_path)
    for name, expected in lock["files"].items():
        if file_hash(root / name) != expected:
            raise ValueError(f"frozen file changed: {name}")
    return lock
