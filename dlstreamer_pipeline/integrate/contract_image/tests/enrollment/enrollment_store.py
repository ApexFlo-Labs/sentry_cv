"""Store for the contract tests: face_enrollment packages without presence association.

sentry_cv's Store.accept requires embedding presence_id and matching source_frame_id.
A face_enrollment package has neither, so it is validated here by schema and
evidence/embedding linkage; every other package goes through Store.accept unchanged.
"""
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path.home() / "Documents/sentry_cv/scripts/isolated_validation"))
from v8_capture_agent import Store  # noqa: E402


SLOT_CAPACITY = {"front": 3, "left_30": 1, "right_30": 1, "left_60": 1, "right_60": 1, "up": 1, "down": 1}
FACE_PROFILE = "adaface-ir101-int8-v1"


class EnrollmentStore(Store):
    def accept(self, manifest, parts, *, received_mono=None):
        observation = manifest.get("observation", {})
        v9 = manifest.get("protocol_version") == "9.0"
        if v9:
            # jsonschema's number type also accepts the non-finite Python floats.
            json.dumps(manifest, allow_nan=False)
            for item in manifest.get("embeddings", []):
                if item.get("profile_id") == FACE_PROFILE:
                    if not 0.999 <= math.hypot(*item["vector"]) <= 1.001:
                        raise ValueError("V9 face embedding must be unit length within 0.001")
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
        embedding_ids = [item["embedding_id"] for item in manifest["embeddings"]]
        for field, supplied in (("evidence_ids", evidence_ids), ("embedding_ids", embedding_ids)):
            promised = observation[field]
            if v9:
                promised = [value.lower() for value in promised]
                supplied = [value.lower() for value in supplied]
            self._check_ids(promised, supplied, field)
        if observation["enrollment"]["crop_count"] != len(evidence_ids):
            raise ValueError("crop_count does not match evidence")
        ordered = []
        for item in manifest["evidence"]:
            metadata, body = item["metadata"], parts[item["part_name"]]
            parent, child = observation["observation_id"], metadata["observation_id"]
            if v9:
                parent, child = parent.lower(), child.lower()
            if child != parent:
                raise ValueError("evidence parent mismatch")
            if metadata["size_bytes"] != len(body):
                raise ValueError("evidence size mismatch")
            if metadata["sha256"] != "sha256:" + hashlib.sha256(body).hexdigest():
                raise ValueError("evidence digest mismatch")
            ordered.append((item["part_name"], body))
        if v9:
            self._validate_v9_enrollment(observation, manifest["evidence"], manifest["embeddings"])
        else:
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


    def _validate_v9_enrollment(self, observation, evidence, embeddings):
        enrollment = observation["enrollment"]
        media = [entry["metadata"] for entry in evidence]
        counts = Counter(item["slot"] for item in media)
        if (set(counts) != set(enrollment["slots"]) or any(
            count > SLOT_CAPACITY[slot] for slot, count in counts.items()
        )):
            raise ValueError("filled slots must match crops and respect slot capacities")
        for field in ("candidate_id", "source_frame_id", "sha256"):
            if len({item[field].lower() for item in media}) != len(media):
                raise ValueError(f"duplicate crop {field}")
        start, end, observed = (datetime.fromisoformat(observation[field])
                                for field in ("started_at", "ended_at", "observed_at"))
        if not start <= end <= observed:
            raise ValueError("invalid enrollment observation time range")
        if any(not start <= datetime.fromisoformat(item["captured_at"]) <= end for item in media):
            raise ValueError("crop captured outside enrollment interval")
        evidence_by_id = {item["evidence_id"].lower(): item for item in media}
        self._check_ids(list(evidence_by_id), [item["evidence_id"].lower() for item in embeddings],
                        "one embedding per crop")
        for item in embeddings:
            crop = evidence_by_id[item["evidence_id"].lower()]
            if (item["observation_id"].lower() != observation["observation_id"].lower()
                    or item["enrollment_session_id"].lower() != enrollment["session_id"].lower()
                    or item["source_frame_id"].lower() != crop["source_frame_id"].lower()
                    or datetime.fromisoformat(item["captured_at"]) != datetime.fromisoformat(crop["captured_at"])):
                raise ValueError("embedding must match its crop, frame, capture time and enrollment session")
