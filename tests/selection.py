"""Small, synthetic owner, generation and provider tests. No network or real credentials."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

HOST = Path(__file__).resolve().parents[1] / "host"
sys.path.insert(0, str(HOST))
import unified_production as prod
from provider_health import completed_at, recent_success
from stage_release import cohort_stage_intake


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True))
    return prod.bind(path)


def freeze(base, name, obj, runtime=False):
    digest = sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
    folder = "runtime_release_" + digest[:20] if runtime else digest
    return save(base / folder / name, obj)


class Host(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name).resolve()
        self.pool = root / "pool"
        self.stage = self.pool / "repairs" / "unified"
        self.roles = {}
        for key, role in prod.ROLES.items():
            spec = {"role": role, "files": {"core.py": {"sha256": "a"*64, "executable": False}}}
            ref = freeze(root/"releases", "RELEASE_MANIFEST.json", spec, True)
            self.roles[key] = {"runtime": ref, "component_sha256": ref["sha256"], "role": role}
        domains = {"prelude": "P", "dynamics": "D", "kinematics/strong": "K", "kinematics/weak": "K"}
        pointers = {name: sha256(b"{}").hexdigest() for name in (
            "CATALOG.json", "LIBRARY_STAGE.json", "task-experiences/method-index/current.json")}
        self.library = freeze(root/"oakink_library_releases", "LIBRARY_RELEASE.json", {
            "format": "oakink-library-generation-v1",
            "libraries": {name: {"stage": prod.ROLES[stage], "pointers": pointers}
                          for name, stage in domains.items()}})
        self.generation = Path(self.library["path"]).parent
        for domain in domains:
            for name in pointers:
                save(self.generation/domain/name, {})
        components = {k: {"runtime": v["runtime"], "role": v["role"], "sha256": v["component_sha256"]}
                      for k, v in self.roles.items()}
        master = save(root/"master.json", {"components": components, "library_generation": self.library})
        self.launchers = {name: save(self.stage/name, {"name": name}) for name in (
            "prelude", "prelude_owner", "prelude_audit", "cohort_follow", "downstream",
            "downstream_launch", "kinematic_worker", "kinematic_transport", "native_owner")}
        self.pair = {"format": "dex-fresh-stage-pair-v1", "library_generation": self.library,
                     "prelude": self.roles["P"]["runtime"], "kinematic": self.roles["K"]["runtime"],
                     "native": self.roles["D"]["runtime"], "dynamics_library": str(self.generation/"dynamics"),
                     "kinematic_worker": self.launchers["kinematic_worker"]}
        self.release = {"format": "dex-unified-production-v1", "stages": self.roles, "runtime": master,
                        "library_generation": self.library, "launchers": self.launchers}
        self.publish()

    def publish(self):
        self.release["stage_pair"] = save(self.stage/"pair", self.pair)
        ref = save(self.stage/"release", self.release)
        save(self.pool/prod.POINTER, {"format": "dex-unified-production-pointer-v1", "release": ref})

    def test_continuation_tracks_selection(self):
        for version in ("b", "c"):
            previous = self.roles["D"]["runtime"]
            prior = save(self.stage/"prior", self.release)
            files = {"core.py": {"sha256": version*64, "executable": False}}
            new = freeze(self.pool.parent/"releases", "RELEASE_MANIFEST.json",
                         {"role": prod.ROLES["D"], "files": files}, True)
            record = prod.continuation_record(self.pool, prior, new)
            self.assertFalse(prod.receipt_reader_update(self.pool, previous, new))
            with self.assertRaises(ValueError):
                prod.continuation_record(self.pool, prior, previous)
            with self.assertRaises(ValueError):
                prod.continuation_record(self.pool, prior, self.roles["K"]["runtime"])
            self.roles["D"].update(runtime=new, component_sha256=new["sha256"])
            self.pair["native"] = new
            master = prod.read(self.release["runtime"]["path"])
            master["components"]["D"].update(runtime=new, sha256=new["sha256"])
            self.release["runtime"] = save(self.pool.parent/("master-"+version), master)
            self.publish()
            self.assertFalse(prod.receipt_reader_update(self.pool, previous, new))
            self.release["continuations"] = {"D": {previous["sha256"]: record}}
            self.publish()
            self.assertTrue(prod.receipt_reader_update(self.pool, previous, new))
            self.assertFalse(prod.receipt_reader_update(self.pool, new, new))
            self.assertFalse(prod.receipt_reader_update(self.pool, self.roles["P"]["runtime"], new))
            self.assertFalse(prod.receipt_reader_update(self.pool, previous, self.roles["K"]["runtime"]))
            for key, value in (("source", new), ("target", previous), ("role", prod.ROLES["K"]),
                               ("changes_sha256", "1"*64)):
                original = record[key]
                record[key] = value
                self.publish()
                self.assertFalse(prod.receipt_reader_update(self.pool, previous, new))
                record[key] = original
            self.publish()

    def test_portable_components(self):
        record = prod.read(HOST/"components.json")
        self.assertEqual(set(record), {p.name for p in HOST.glob("*.py")})
        for name, info in record.items():
            self.assertEqual(prod.digest(HOST/name), info["source"])
            compile((HOST/name).read_bytes(), name, "exec")

    def test_current_roles(self):
        prod.active(self.pool, verify_library=True)
        for key, spec in self.roles.items():
            self.assertEqual(prod.target(self.pool, key), spec["runtime"])
        with self.assertRaises(ValueError):
            prod.require(self.pool, "dynamics", self.roles["K"]["runtime"])
        cohort = self.pool/"repairs"/"input"
        manifest = {"cohort": save(cohort/"COHORT.json", {"sources":{"a":{"source":"original"}}}),
                    "cases": [{"source":"a","original_source":"original"}]}
        pair = cohort_stage_intake(self.pool, cohort, manifest, "a")
        self.assertEqual(pair["runtime"], self.pair["native"])
        manifest["cases"][0]["original_source"] = "unrelated"
        with self.assertRaises(ValueError):
            cohort_stage_intake(self.pool, cohort, manifest, "a")

    def test_reject_wrong_pair_even_if_resealed(self):
        self.pair["kinematic"] = self.pair["native"]
        self.publish()
        with self.assertRaises(ValueError):
            prod.active(self.pool)

    def test_reject_wrong_component(self):
        self.roles["K"]["component_sha256"] = "0"*64
        self.publish()
        with self.assertRaises(ValueError):
            prod.active(self.pool)

    def test_reject_mutated_generation(self):
        save(self.generation / "dynamics" / "CATALOG.json", {"other": True})
        with self.assertRaises(ValueError):
            prod.active(self.pool, verify_library=True)

    def test_no_fallback(self):
        Path(self.launchers["prelude"]["path"]).unlink()
        with self.assertRaises(FileNotFoundError):
            prod.target(self.pool, "P")

    def test_recent_response_without_queue_round_count(self):
        now = time.time()
        row = dict(session=str(self.stage), live=True, stage="dynamics", uid="a")
        call = dict(status="complete", provider="service", model="active-model",
                    request_target=dict(account_id="active_profile"), substantive_answer_received=True,
                    provider_invocation_committed=True, usage={"input_tokens": 123},
                    request_started_at_unix_s=now-18, request_wall_s=13)
        save(self.stage/"round_1025"/"model"/"call.json", call)
        save(self.stage/"round_1026"/"model"/"call.json", {"status":"inflight"})
        (self.stage/"SESSION.json").write_text("must not be decoded")
        self.assertEqual(recent_success([row], now-120, now)["round"], 1025)
        for change in (dict(status="inflight"), dict(usage=None), dict(request_target={}),
                       dict(model="other"), dict(provider_invocation_committed=False),
                       dict(substantive_answer_received=False), dict(request_wall_s=float('nan')),
                       dict(request_started_at_unix_s=now-5000), dict(request_wall_s=500)):
            self.assertFalse(completed_at({**call, **change}, now-120, now))


if __name__ == "__main__":
    unittest.main()
