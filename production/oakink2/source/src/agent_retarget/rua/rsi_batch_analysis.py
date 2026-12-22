"""Batch-level views of the existing public RSI evidence snapshot.

This groups observed tool failures, not inferred root causes. Every occurrence
points back to the bounded snapshot reader. No provider, evaluator, filesystem
or task executor is available through this interface.
"""
from copy import deepcopy
import re


def summarize(records, lookup, *, group="last"):
    tasks = {}
    failures = {}
    seen_calls = set()
    for (which, task_index, role), record_index in sorted(lookup.items()):
        if which != group:
            continue
        record = records[record_index]
        feedback = record["feedback"]
        task = tasks.setdefault(task_index, dict(task_index=task_index,
            name=feedback["name"], source_id=feedback["source_id"],
            score=deepcopy(feedback["score"]), status=feedback["status"],
            object_loss=deepcopy(record["object_loss"]), roles={}))
        task["roles"][role] = dict(record_index=record_index, path="/traces")
        for stage_index, stage in enumerate(record["traces"]):
            for round_index, round_ in enumerate(stage.get("rounds", [])):
                execution = round_.get("execution") or {}
                for call_index, call in enumerate(execution.get("tool_calls", [])):
                    result = call.get("feedback") or {}
                    if result.get("ok") is not False:
                        continue
                    identity = (task_index, role, stage_index, round_index, call_index)
                    if identity in seen_calls:
                        continue
                    seen_calls.add(identity)
                    # Error class is deliberately coarse. The agent must read
                    # exact feedback before claiming the same causal mechanism.
                    error = result.get("error")
                    error_type = result.get("error_type")
                    if not isinstance(error_type, str):
                        match = re.match(r"^([A-Za-z_]\w*(?:Error|Exception))(?::|\b)", error or "") if isinstance(error, str) else None
                        error_type = match.group(1) if match else "unclassified_tool_failure"
                    tool = call.get("name", "unknown_tool")
                    key = (role, tool, error_type)
                    item = failures.setdefault(key, dict(role=role, tool=tool,
                        error_type=error_type, occurrences=[], task_indices=set(), source_ids=set()))
                    item["task_indices"].add(task_index)
                    item["source_ids"].add(feedback["source_id"])
                    item["occurrences"].append(dict(task_index=task_index,
                        evidence_ref=dict(record_index=record_index,
                            path=f"/traces/{stage_index}/rounds/{round_index}/execution/tool_calls/{call_index}")))
    groups = []
    for key in sorted(failures):
        item = failures[key]
        groups.append(dict(role=item["role"], tool=item["tool"], error_type=item["error_type"],
            task_indices=sorted(item["task_indices"]), source_count=len(item["source_ids"]),
            occurrence_count=len(item["occurrences"]), occurrences=item["occurrences"]))
    rows = [tasks[i] for i in sorted(tasks)]
    return dict(schema="dex-rsi-public-batch-analysis-v1", group=group, tasks=rows,
        task_denominator=len(rows), source_denominator=len({t["source_id"] for t in rows}),
        observed_tool_failures=groups,
        method="Observed role/tool/error-class groups are investigation leads, not root-cause labels or successful repairs.",
        workflow=["Read positive and negative task traces and current stage APIs",
            "State a mechanism hypothesis and counterexamples across the batch",
            "Adapt a reusable procedure to current observations, frames and geometry",
            "Reobserve event before/during/after and the current Sharpa preview",
            "Compare the complete paired batch using the frozen host metrics"],
        forbidden=["Per-source answer tables", "GT poses or residual vectors in task-stage tools",
            "Evaluator/threshold/physics edits", "Claiming repeated tool success is task success",
            "Calling these development tasks an unseen test"])
