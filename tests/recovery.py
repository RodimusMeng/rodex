"""Standalone tests of role imports, method access and subsequent process recovery."""
import copy
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __name__ != "__main__" or len(sys.argv) != 3:
    raise SystemExit("Usage: python -IB tests/recovery.py <worker-directory> <stage>")

stage = sys.argv.pop()
root = Path(sys.argv.pop()).resolve(strict=True)
sys.path.insert(0, str(root / "src"))
from agent_retarget.rua import production_epoch as epoch, library_policy

components = {
    "prelude": ("prelude_scene_owner", "prelude_delivery", "prelude_semantics"),
    "kinematics": ("kinematic_retarget", "kinematic_return_owner", "kinematic_contact_evidence"),
    "dynamics": ("native_operation_cycle", "native_dynamics", "native_publication"),
}
identity = sha256(b"example application source").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True))
    return sha256(path.read_bytes()).hexdigest()


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.session = Path(tmp.name).resolve() / "session"
        self.folder = self.session / "round_000"
        self.call = dict(request_uid="local-unit-test", status="complete")
        reply = dict(program="return {'test': True}", explanation="test")
        self.row = dict(**reply, execution={"ok": True})
        self.packet = {
            "model/call.json": self.call,
            "program/RESULT.json": self.row["execution"],
            "model/decision.json": reply,
        }
        self.witness = dict(
            folder=str(self.folder),
            request_uid=self.call["request_uid"],
            decision=reply,
            row_sha256=epoch.canonical_sha(self.row),
            decision_sha256=epoch.canonical_sha(reply),
            files={k: write_json(self.folder / k, v) for k, v in self.packet.items()},
            verified_reader_sha256=sha256(b"example offline reader").hexdigest(),
        )
        self.history = dict(
            schema=epoch.HISTORY_SCHEMA, session=str(self.session), source_uid="source-a",
            rounds=1, records={"0": self.witness},
        )
        self.proof = self.session.parent / "committed.json"
        self.marker = self.session / "RUNTIME_EPOCH.json"
        self.record = dict(status="applied", first_round=1, stage=stage,
                           package_source_sha256=identity)
        self.install()

    def install(self):
        proof = dict(path=str(self.proof), sha256=write_json(self.proof, self.history))
        write_json(self.marker, dict(**self.record, committed_history=proof))

    def resume(self, number=2):
        records = epoch.resume_proofs(self.session, stage, identity, number)
        # Simulate a current reader that cannot parse the previous transport.
        # Never execute a decision, import an old worker or launch a request.
        with patch.object(epoch.decision_call, "audit_provenance", side_effect=ValueError("packet")):
            return epoch.audit_committed_row(self.session, 0, self.folder, self.row, records)

    def test_twice(self):
        for number in (1, 2, 50):
            self.assertEqual(self.resume(number), self.witness["decision"])

    def test_unbound_packet(self):
        self.marker.unlink()
        self.assertEqual(epoch.resume_proofs(self.session, stage, identity, 2), {})
        with self.assertRaises(ValueError):
            self.resume()

    def test_tamper_after_seal(self):
        for name, value in self.packet.items():
            with self.subTest(path=name):
                write_json(self.folder / name, dict(value, changed=True))
                with self.assertRaises(ValueError):
                    self.resume()
                write_json(self.folder / name, value)
        self.proof.write_bytes(self.proof.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            self.resume()

    def test_boundary(self):
        for name, wrong in (("status", "preparing"), ("first_round", 0),
                            ("first_round", 3), ("first_round", True),
                            ("stage", "other"), ("package_source_sha256", "wrong")):
            with self.subTest(name=name, value=wrong):
                old = self.record[name]
                self.record[name] = wrong
                self.install()
                with self.assertRaises(ValueError):
                    self.resume()
                self.record[name] = old
        self.history["session"] = str(self.session.parent / "other")
        self.install()
        with self.assertRaises(ValueError):
            self.resume()

    def test_wrong_evidence(self):
        saved = copy.deepcopy(self.witness)
        for name, wrong in (("folder", str(self.session)), ("request_uid", "unrelated"),
                            ("decision_sha256", "wrong"), ("row_sha256", "wrong"),
                            ("files", {}), ("verified_reader_sha256", "")):
            with self.subTest(field=name):
                self.history["records"]["0"] = dict(saved, **{name: wrong})
                self.install()
                with self.assertRaises(ValueError):
                    self.resume()

    def test_guidance_is_scoped_to_the_applied_epoch(self):
        from agent_retarget.rua.session import retained_workbench_guidance, WORKBENCH_GUIDANCE
        prefix = "Instructions\n" + WORKBENCH_GUIDANCE
        policy = dict(package_source_sha256=identity,
                      developer_prefix_sha256=sha256(prefix.encode()).hexdigest())
        write_json(self.session / "SESSION_POLICY.json", policy)
        (self.folder / "model/prompt.txt").write_text("prior role\nCURRENT ROUND INPUT:\n0")
        record = dict(status="applied", first_round=7, **policy)
        write_json(self.marker, record)
        model = self.session / "round_007/model"
        current = (prefix + "\nCURRENT ROUND INPUT:\n7").encode()
        write_json(model / "call.json", dict(prompt_sha256=sha256(current).hexdigest()))
        (model / "prompt.txt").write_bytes(current)
        self.assertEqual(retained_workbench_guidance(self.session), WORKBENCH_GUIDANCE)
        for key, val in (("status", "pending"), ("first_round", -1),
                         ("first_round", False), ("package_source_sha256", "changed"),
                         ("developer_prefix_sha256", "wrong")):
            with self.subTest(field=key, value=val):
                write_json(self.marker, dict(record, **{key: val}))
                with self.assertRaises(ValueError):
                    retained_workbench_guidance(self.session)
        write_json(self.marker, record)
        (model / "prompt.txt").write_bytes(current + b"changed")
        with self.assertRaises(ValueError):
            retained_workbench_guidance(self.session)
        (model / "prompt.txt").write_bytes(b"other" + current)
        write_json(model / "call.json", dict(prompt_sha256=sha256(b"other" + current).hexdigest()))
        with self.assertRaises(ValueError):
            retained_workbench_guidance(self.session)

    @unittest.skipUnless(stage == "dynamics", "Uses the native operation transport")
    def test_empty_terminal_receipts_do_not_swallow_outputs(self):
        from agent_retarget.rua.native_runtime_epoch import empty_tls_receipt

        rd = self.session / "round_001"
        model = rd / "model"
        uid = "ad" * 16
        target = dict(provider="gateway", model="model-current", account_id="gateway_profile")
        call = dict(
            round=1, stage="reference.native_operation", provider=target["provider"],
            model=target["model"], request_target=target, request_uid=uid,
            provider_invocation_started=True, provider_invocation_committed=True,
            http_request_started=True, network_dispatch="response_received",
            status="invalid_response", transport_error="Responses stream reported response.failed",
        )
        call["request_target_sha256"] = write_json(model / "dispatch_target.json", target)
        write_json(model / "dispatch_targets" / (uid + ".json"), target)
        write_json(model / "ATTACHED_IMAGES.json", [])
        for filename in ("schema.json", "api_schema.json", "input.json", "prompt.txt"):
            call[Path(filename).stem + "_sha256"] = write_json(model / filename, {})

        def persist(events):
            call["transport"] = dict(
                mode="responses_stream_requested", events=len(events),
                wire_bytes=len(json.dumps(events).encode()), terminal_completed=False,
            )
            call["stream_events_sha256"] = write_json(model / "stream_events.json", events)
            write_json(model / "error.json", dict(
                error=call["transport_error"], raw_response={"incomplete_stream_events": events},
            ))
            write_json(model / "call.json", call)
            write_json(model / "requests" / (uid + ".json"), call)

        for code, message in (
            ("route_rate_limit_exceeded", "Rate limit exceeded"),
            ("upstream_timeout", "upstream did not respond within 120s"),
        ):
            with self.subTest(code=code):
                end = dict(id="", object="response", status="failed",
                           error=dict(code=code, message=message))
                event = {"type": "response.failed", "response": end}
                persist([event])
                receipt = empty_tls_receipt(rd, 1)
                self.assertEqual(receipt["request_uid"], uid)
                self.assertEqual(receipt["terminal_provider_failure"]["code"], code)
                self.assertIsNone(empty_tls_receipt(rd, 2))
                for patch_data in (
                    {"status": "completed"}, {"usage": {}}, {"id": "response"},
                    {"error": {"code": "invalid_prompt", "message": "Request blocked."}},
                    {"output": [{"type": "message"}]},
                ):
                    persist([dict(event, response={**end, **patch_data})])
                    self.assertIsNone(empty_tls_receipt(rd, 1))
                persist([{"type": "response.output_text.delta", "delta": "partial"}, event])
                self.assertIsNone(empty_tls_receipt(rd, 1))
                persist([event])
                with (model / "requests" / (uid + ".json")).open("a") as ledger:
                    ledger.write(" ")
                self.assertIsNone(empty_tls_receipt(rd, 1))
                persist([event])
                (rd / "program").mkdir()
                self.assertIsNone(empty_tls_receipt(rd, 1))
                (rd / "program").rmdir()

    def test_role(self):
        self.assertEqual(library_policy.spec()["max_tags"], 24)
        for component in components[stage] + ("case_workbench", "session", "library_index", "library_jobs"):
            module = import_module("agent_retarget.rua." + component)
            self.assertTrue(Path(module.__file__).resolve().is_relative_to(root / "src"))
        self.assertTrue((root / "library" / "AGENT.md").read_text().strip())


unittest.main(verbosity=2)
