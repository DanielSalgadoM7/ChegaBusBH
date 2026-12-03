# registro de modelos versionados: artefato + metadados, alias production/previous e rollback
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime

import joblib


class ModelRegistry:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    @property
    def _alias_path(self):
        return os.path.join(self.root, "aliases.json")

    def aliases(self) -> dict:
        if os.path.exists(self._alias_path):
            with open(self._alias_path) as f:
                return json.load(f)
        return {}

    def _write_aliases(self, a: dict):
        tmp = self._alias_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(a, f)
        os.replace(tmp, self._alias_path)

    def versions(self) -> list[str]:
        return sorted(d for d in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, d)))

    def register(self, bundle, metrics: dict, dataset: dict) -> str:
        version = "v" + datetime.now().strftime("%Y%m%d%H%M%S") + f"-{len(self.versions()) + 1:03d}"
        path = os.path.join(self.root, version)
        os.makedirs(path)
        joblib.dump(bundle, os.path.join(path, "model.joblib"))
        meta = {"version": version, "created_at": datetime.now().isoformat(timespec="seconds"),
                "git_sha": os.getenv("GIT_SHA", "unknown"), "dataset": dataset, "metrics": metrics}
        with open(os.path.join(path, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)
        self._mlflow_log(version, meta)
        return version

    @staticmethod
    def _mlflow_log(version: str, meta: dict):
        uri = os.getenv("MLFLOW_TRACKING_URI")
        if not uri:
            return
        try:
            import mlflow
            mlflow.set_tracking_uri(uri)
            with mlflow.start_run(run_name=version):
                mlflow.log_params({"git_sha": meta["git_sha"], "dataset_hash": meta["dataset"].get("hash", ""),
                                   "dataset_cutoff": meta["dataset"].get("cutoff", "")})
                eta = (meta.get("metrics") or {}).get("eta", {}).get("model", {})
                mlflow.log_metrics({k: v for k, v in eta.items() if isinstance(v, (int, float))})
        except Exception:
            pass

    def promote(self, version: str):
        a = self.aliases()
        if a.get("production") and a["production"] != version:
            a["previous"] = a["production"]
        a["production"] = version
        self._write_aliases(a)

    def rollback(self) -> str:
        a = self.aliases()
        if not a.get("previous"):
            raise RuntimeError("sem versão anterior para rollback")
        a["production"], a["previous"] = a["previous"], a["production"]
        self._write_aliases(a)
        return a["production"]

    def load(self, alias_or_version: str = "production"):
        a = self.aliases()
        version = a.get(alias_or_version, alias_or_version)
        if not version:
            raise FileNotFoundError("alias sem versão")
        return joblib.load(os.path.join(self.root, version, "model.joblib")), version

    def metadata(self, version: str) -> dict:
        with open(os.path.join(self.root, version, "metadata.json")) as f:
            return json.load(f)

    def delete_version(self, version: str):
        shutil.rmtree(os.path.join(self.root, version), ignore_errors=True)


if __name__ == "__main__":
    import sys
    from ..config import get_settings
    reg = ModelRegistry(get_settings().registry_dir)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "rollback":
        print("production ->", reg.rollback())
    elif cmd == "promote":
        reg.promote(sys.argv[2])
        print(reg.aliases())
    else:
        print(reg.aliases(), reg.versions())
