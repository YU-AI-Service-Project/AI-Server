"""Model registry: models/<version>/ folders, a CURRENT pointer file and an append-only history."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import urllib.request


class Registry:
    def __init__(self, root):
        self.root = Path(root)
        self.models = self.root / "models"
        self.models.mkdir(parents=True, exist_ok=True)

    def current(self):
        f = self.root / "CURRENT"
        return f.read_text(encoding="utf-8").strip() if f.exists() else None

    def current_dir(self):
        v = self.current()
        return self.models / v if v else None

    def history(self):
        f = self.root / "history.jsonl"
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []

    def _log(self, **event):
        event["at"] = datetime.now(timezone.utc).isoformat()
        with (self.root / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def add(self, source_dir, version):
        target = self.models / version
        if target.exists():
            raise FileExistsError(version)
        shutil.copytree(source_dir, target)
        return target

    def set_current(self, version, reason):
        if not (self.models / version / "model_card.json").exists():
            raise FileNotFoundError(version)
        previous = self.current()
        tmp = self.root / "CURRENT.tmp"
        tmp.write_text(version, encoding="utf-8")
        os.replace(tmp, self.root / "CURRENT")          # atomic on Windows and Linux
        self._log(action="promote", version=version, previous=previous, reason=reason)
        return previous

    def rollback(self, reason="manual rollback"):
        current = self.current()
        earlier = [h["version"] for h in self.history() if h["action"] == "promote" and h["version"] != current]
        if not earlier:
            raise RuntimeError("NO_PREVIOUS_MODEL")
        target = earlier[-1]
        tmp = self.root / "CURRENT.tmp"
        tmp.write_text(target, encoding="utf-8")
        os.replace(tmp, self.root / "CURRENT")
        self._log(action="rollback", version=target, previous=current, reason=reason)
        return target


def reload_ai_server(admin_url, token, expected_version, timeout=10):
    """Ask the running AI server to load CURRENT, then confirm it serves the expected version."""
    if not admin_url:
        return {"reloaded": False, "reason": "WATTUP_AI_ADMIN_URL not set; restart the AI service to load CURRENT"}
    req = urllib.request.Request(admin_url, method="POST", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    return {"reloaded": body.get("modelVersion") == expected_version, "server": body}
