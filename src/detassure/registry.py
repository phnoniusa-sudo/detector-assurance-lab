"""Tiny model registry with a known-good pointer and rollback records."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Registry:
    artifacts: dict[str, dict] = field(default_factory=dict)
    known_good: str | None = None
    history: list[dict] = field(default_factory=list)

    def register(self, artifact_id: str, **info) -> None:
        if artifact_id in self.artifacts:
            raise ValueError(f"artifact {artifact_id} already registered")
        self.artifacts[artifact_id] = info

    def promote(self, artifact_id: str, gate_result: dict) -> dict:
        if artifact_id not in self.artifacts:
            raise KeyError(artifact_id)
        if gate_result.get("decision") == "PROMOTE" and artifact_id == self.known_good:
            record = {"event": "reproduced_known_good", "artifact": artifact_id,
                      "note": "retrain on the same snapshot reproduced the serving model"}
        elif gate_result.get("decision") != "PROMOTE":
            record = {"event": "promotion_blocked", "artifact": artifact_id,
                      "failed_checks": gate_result.get("failed_checks", []),
                      "serving": self.known_good}
        else:
            record = {"event": "promoted", "artifact": artifact_id, "previous": self.known_good}
            self.known_good = artifact_id
        self.history.append(record)
        return record

    def rollback_record(self, bad_artifact: str, reason: str) -> dict:
        record = {"event": "rollback", "bad_artifact": bad_artifact,
                  "restore": self.known_good, "reason": reason}
        self.history.append(record)
        return record
