"""Exercise owner boundaries and measurement identity on every assembled worker."""
from pathlib import Path
import sys
import tempfile
import hashlib
import inspect
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(sys.argv.pop()).resolve() / "src"))
from agent_retarget.rua import measurement_scope as scope
from agent_retarget.rua import session
from agent_retarget.rua.compiled_owner_session import owner_ready
from agent_retarget.rua.reference_estimate import corrected_poses, ToolFeedbackError


class BoundaryTests(unittest.TestCase):
    def test_closed_evidence_has_a_reader_but_cannot_spawn_a_second_owner(self):
        from agent_retarget.rua import native_dynamics
        from agent_retarget.rua.native_operation_cycle import NativeOperationCycle
        self.assertNotIn("retained_adoption", inspect.signature(native_dynamics.run).parameters)
        for name in ("run_retained_adoption", "adopt_retained_source_reassessment", "bind_source_reassessment"):
            self.assertFalse(hasattr(NativeOperationCycle, name))
        host = object.__new__(NativeOperationCycle)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "authorization.json"
            target.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "authorization changed"):
                host._verify_retained_adoption(dict(path=str(target), sha256="f" * 64))
            with self.assertRaisesRegex(ValueError, "another stage or source"):
                host._verify_retained_adoption(dict(path=str(target),
                                                   sha256=hashlib.sha256(b"{}").hexdigest()))
            self.assertEqual([target], list(target.parent.iterdir()))
            self.assertEqual(target.read_bytes(), b"{}")

    def test_confirmed_scene_only(self):
        ready = dict(stage="reference.scene_completion", status="stage_complete",
                     value=dict(state="ready"))
        self.assertTrue(owner_ready(ready))
        for status in ("running", "infrastructure_or_transport_error",
                       "owner_confirmation_pending", "budget_exhausted"):
            self.assertFalse(owner_ready(dict(ready, status=status)))
        self.assertFalse(owner_ready(dict(ready, value=None)))
        self.assertFalse(owner_ready(dict(ready, stage="reference.kinematics")))
        self.assertFalse(owner_ready(dict(ready, value=dict(state="working"))))

    def test_visual_residual_does_not_edit_measured_tracks(self):
        before = np.tile(np.eye(4), (3, 1, 1, 1))
        motion = dict(source_time_s=[0., .1, .2], object_ids=["lid"], object_transforms=before)
        authority = dict(origin="attributed_estimate", source_read_only=False)
        record = dict(estimated_only=True, reference_authority=dict(fields=dict(object_reference=authority)))
        delta = dict(object_id="lid", motion_row=1, translation_m=[0., .001, 0.],
                     rotation_vector_rad=[0., 0., .2])
        after = corrected_poses(motion, record, [delta])
        self.assertFalse(np.shares_memory(before, after))
        self.assertEqual(after[1, 0, 1, 3], .001)
        np.testing.assert_array_equal(before, np.tile(np.eye(4), (3, 1, 1, 1)))
        np.testing.assert_array_equal(before[[0, 2]], after[[0, 2]])
        for changed in (dict(record, estimated_only=False),
                        dict(record, given_original_initialization=True)):
            with self.assertRaises(ToolFeedbackError):
                corrected_poses(motion, changed, [delta])
        for edits in ([dict(delta, motion_row=0)], [delta, delta],
                      [dict(delta, motion_row=True)], [dict(delta, object_id="jar")],
                      [dict(delta, rotation_vector_rad=[0., float("nan"), 0.])]):
            with self.assertRaises(ToolFeedbackError):
                corrected_poses(motion, record, edits)
        authority["published_read_only"] = True
        with self.assertRaises(ToolFeedbackError):
            corrected_poses(motion, record, [delta])

    def test_changed_transitive_dependency_never_shares_a_namespace(self):
        files = session.implementation_files()
        original = scope.package_key(files)
        modified = {**files, "indirect/solver.py": "0" * 64}
        self.assertNotEqual(original, scope.package_key(modified))
        current, previous = scope.MEASUREMENT_FILES[0]
        with patch.object(session, "implementation_files", return_value=modified) as scan:
            scope.current_package.cache_clear()
            try:
                for _ in range(2):
                    self.assertNotEqual(scope.measurement_code(current), previous)
                    self.assertNotEqual(scope.measurement_code(current), current)
                self.assertEqual(scan.call_count, 1)
            finally:
                scope.current_package.cache_clear()
        self.assertEqual(scope.current_package(), original)

    def test_direct_inputs_must_match_together(self):
        current, previous = scope.MEASUREMENT_FILES[0]
        with patch.object(scope, "current_package", return_value=scope.SOURCE):
            from agent_retarget.rua import perception
            with patch.object(perception, "digest", return_value=scope.SERIALIZER):
                self.assertEqual(scope.measurement_code(current), previous)
                different = ["0" * 64, *current[1:]]
                self.assertEqual(scope.measurement_code(different), different)
            with patch.object(perception, "digest", return_value="f" * 64):
                self.assertNotEqual(scope.measurement_code(current), previous)


if __name__ == "__main__":
    unittest.main()
