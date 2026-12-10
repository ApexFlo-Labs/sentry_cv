"""Store for the contract tests: face_enrollment packages without presence association.

sentry_cv's Store.accept requires embedding presence_id and matching source_frame_id.
A face_enrollment package has neither, so it is validated here by schema and
evidence/embedding linkage; every other package goes through Store.accept unchanged.
"""
import hashlib
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "Documents/sentry_cv/scripts/isolated_validation"))
from v8_capture_agent import Store  # noqa: E402


class EnrollmentStore(Store):
    def accept(self, manifest, parts, *, received_mono=None):
        observation = manifest.get("observation", {})
        if observation.get("event_type") != "face_enrollment":
            return super().accept(manifest, parts, received_mono=received_mono)
        self.validator.validate(manifest)
        self.observation_validator.validate(observation)
        for item in manifest["evidence"]:
            self.evidence_validator.validate(item["metadata"])
        for item in manifest["embeddings"]:
            self.embedding_validator.validate(item)
        names = [item["part_name"] for item in manifest["evidence"]]
        if len(names) != len(set(names)) or set(parts) != set(names):
            raise ValueError("multipart evidence parts do not match manifest")
        if manifest["deployment_id"] != observation["deployment_id"]:
            raise ValueError("deployment_id association mismatch")
        evidence_ids = [item["metadata"]["evidence_id"] for item in manifest["evidence"]]
        self._check_ids(observation["evidence_ids"], evidence_ids, "evidence")
        self._check_ids(observation["embedding_ids"],
                        [item["embedding_id"] for item in manifest["embeddings"]], "embedding")
        if observation["enrollment"]["crop_count"] != len(evidence_ids):
            raise ValueError("crop_count does not match evidence")
        ordered = []
        for item in manifest["evidence"]:
            metadata, body = item["metadata"], parts[item["part_name"]]
            if metadata["observation_id"] != observation["observation_id"]:
                raise ValueError("evidence parent mismatch")
            if metadata["size_bytes"] != len(body):
                raise ValueError("evidence size mismatch")
            if metadata["sha256"] != "sha256:" + hashlib.sha256(body).hexdigest():
                raise ValueError("evidence digest mismatch")
            ordered.append((item["part_name"], body))
        for item in manifest["embeddings"]:
            if abs(math.hypot(*item["vector"]) - 1) > .01:
                raise ValueError("embedding must be finite and L2 normalized")
            if item["observation_id"] != observation["observation_id"]:
                raise ValueError("embedding parent mismatch")
            if item["evidence_id"] not in evidence_ids:
                raise ValueError("embedding evidence mismatch")
            if "presence_id" in item or item["enrollment_session_id"] != observation["enrollment"]["session_id"]:
                raise ValueError("face_enrollment embeddings carry the session id and no presence_id")
        digest = self.digest(manifest, ordered)
        package_id = manifest["package_id"]
        with self.lock:
            previous = self.packages.get(package_id)
            if previous is not None:
                if previous[0] != digest:
                    return 409, {"error": {"code": "package_id_conflict", "message": "conflict", "retryable": False}}
                return 200, {"status": "duplicate", "package_id": package_id,
                             "deployment_id": manifest["deployment_id"], "sequences": previous[1]}
            objects = ([("observation", observation["observation_id"])]
                       + [("evidence", i) for i in evidence_ids]
                       + [("embedding", e["embedding_id"]) for e in manifest["embeddings"]])
            sequences = [{"sequence": self.next_sequence + n, "object_type": k, "object_id": i}
                         for n, (k, i) in enumerate(objects)]
            self.next_sequence += len(sequences)
            self.packages[package_id] = (digest, sequences)
        return 201, {"status": "durable", "package_id": package_id,
                     "deployment_id": manifest["deployment_id"], "sequences": sequences}
