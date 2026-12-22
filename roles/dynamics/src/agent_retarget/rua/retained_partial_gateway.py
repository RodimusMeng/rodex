"""Validation of incomplete or interrupted response streams."""

def _opaque_summary_projection(events):
    """Recognize only the observed fully closed reasoning envelope.

    Reasoning stays in the original wire archive; never pass its contents to
    the public program or continuation. The existing public-text parser still
    checks all remaining lifecycle and item indices.
    """
    kinds = ("response.reasoning_summary_part.added", "response.reasoning_summary_text.delta",
             "response.reasoning_summary_text.done", "response.reasoning_summary_part.done")
    if not any(e.get("type") in kinds for e in events):
        return events
    # The observed gateway emits one or more deltas between the part markers.
    out=[];i=0;projected=False
    while i<len(events):
        e=events[i];item=e.get("item") or {}
        if e.get("type")=="response.output_item.added" and item.get("type")=="reasoning":
            j=i+1
            if j<len(events) and events[j].get("type")==kinds[0]:
                start=events[j];j+=1;chunks=[]
                while j<len(events) and events[j].get("type")==kinds[1]:
                    chunks.append(events[j]);j+=1
                if not chunks or j+2>=len(events) or [x.get("type") for x in events[j:j+3]] != [kinds[2],kinds[3],"response.output_item.done"]:
                    return None
                text_done,part_done,closed=events[j:j+3];end=closed.get("item") or {}
                if (set(item)!={"type","id","summary","content","encrypted_content"} or set(end)!=set(item)
                        or not item.get("id") or end.get("id")!=item["id"] or end.get("type")!="reasoning"
                        or closed.get("output_index")!=e.get("output_index")
                        or item.get("summary")!=[] or item.get("content")!=[] or end.get("content")!=[]
                        or not all(isinstance(x.get("encrypted_content"),str) for x in (item,end))):
                    return None
                summaries=[start,*chunks,text_done,part_done]
                common={"type","sequence_number","item_id","output_index","summary_index"}
                extras={"part"};text_type="summary_text"
                if (any(x.get("item_id")!=item["id"] or x.get("output_index")!=e.get("output_index")
                            or x.get("summary_index")!=0 for x in summaries)
                        or set(start)!=common|extras or set(part_done)!=common|extras
                        or set(text_done)!=common|{"text"}
                        or any(set(x) not in (common|{"delta"},common|{"delta","obfuscation"})
                               or not isinstance(x.get("delta"),str) for x in chunks)
                        or start.get("part")!={"type":text_type,"text":""}):
                    return None
                # Exact summary byte equality is checked, never returned.
                text="".join(x["delta"] for x in chunks)
                expected={"type":text_type,"text":text}
                if text_done.get("text")!=text or part_done.get("part")!=expected or end.get("summary")!=[expected]:
                    return None
                out.extend([e,dict(closed,item=dict(end,summary=[]))])
                i=j+3;projected=True;continue
        if e.get("type") in kinds:
            return None
        out.append(e);i+=1
    if not projected:return None
    return [dict(e,sequence_number=i) for i,e in enumerate(out)]


def verify_native_partial_final(directory):
    """Keep either incomplete native final wire shape as inert, hash-bound evidence."""
    import hashlib
    import json
    from pathlib import Path
    import re
    from agent_retarget.astra_client import APPROVED_ROUTES
    from agent_retarget.common import digest
    from agent_retarget.rua.retained_commentary import _interrupted_message, sealed_commentary_receipt

    directory = Path(directory).resolve()
    try:
        return sealed_commentary_receipt(directory, partial_final=True)
    except ValueError:
        pass
    if (directory.parent / "program").exists() or any((directory / name).exists() for name in
            ("decision.json", "response.json", "raw_response.txt", "response_retention.json",
             "RETAINED_FINAL_SSE_ITEM.json")):
        raise ValueError("A retained decision or executed tool cannot enter text-only continuation")

    def read_artifact(path):
        return json.loads(Path(path).read_bytes())

    call_file, error_file = directory / "call.json", directory / "error.json"
    call, error = read_artifact(call_file), read_artifact(error_file)
    stream = directory / "stream_events.json"
    events = read_artifact(stream)
    if (not isinstance(events, list) or len(events) < 2 or digest(stream) != call.get("stream_events_sha256")
            or error.get("raw_response") != {"incomplete_stream_events": events}
            or call.get("transport", {}).get("events") != len(events)):
        raise ValueError("The failed wire transcript is inconsistent with the committed request")
    from .retained_sse import canonical_response_events
    raw_count = len(events)
    events = canonical_response_events(events)
    done = events[-1]
    if not isinstance(done, dict):
        raise ValueError("Expected an object at the interrupted wire boundary")
    read_error = (error.get("error") == "Responses stream reported error"
                  and done == {"type":"error", "sequence_number":0, "code":"upstream_stream_read_error",
                               "message":"Upstream response stream was interrupted", "param":None})
    http2_error = (error.get("error") == "Responses stream ended without response.completed"
                   and done == {"type":"error", "sequence_number":0, "code":"upstream_http2_stream_error",
                                "message":"Upstream HTTP/2 stream failed", "param":None})
    failure_response = done.get("response") or {}
    failure = failure_response.get("error") or {}
    created_response = events[0].get("response") or {}
    provider_failed_before_answer = (
        error.get("error") == call.get("transport_error") == "Responses stream reported response.failed"
        and call.get("usage") is None and done.get("type") == "response.failed"
        and failure_response.get("status") == "failed" and not failure_response.get("output")
        and created_response.get("id") and failure_response.get("id") == created_response["id"]
        and failure_response.get("model") == created_response.get("model")
        and failure.get("type") == failure.get("code") == "server_error"
        and isinstance(done.get("sequence_number"), int)
        and done["sequence_number"] > len(events) - 2
    )
    read_error = read_error or http2_error or provider_failed_before_answer
    open_delta = (error.get("error") == "Responses stream ended without response.completed"
                  and done.get("type") == "response.output_text.delta")
    open_opaque = (
        error.get("error") == "Responses stream ended without response.completed"
        and [event.get("type") for event in events if event.get("type") != "response.metadata"] ==
            ["response.created", "response.in_progress", "response.output_item.added"]
        and done.get("item", {}).get("type") == "reasoning")
    open_wire = open_delta or open_opaque
    part_done = (error.get("error") == "Responses stream ended without response.completed"
                 and done.get("type") == "response.content_part.done")
    part = done if part_done else None
    if part_done:
        done = events[-2]
    terminal_count = 2 if part_done else 1
    if not (read_error or open_wire) and (not isinstance(done, dict) or done.get("type") != "response.output_text.done"
            or done.get("sequence_number") != len(events) - terminal_count or done.get("content_index") != 0
            or done.get("logprobs") not in (None, [])):
        raise ValueError("Expected interrupted final text with a bound wire boundary")
    # The original 1face parser checks all earlier frame types, sequential event
    # indices, response/item ownership and the absence of tools or closed final
    # decisions. Its result is evidence about the prefix only, not a new ledger.
    if not all(isinstance(event, dict) and event.get("sequence_number") == i
               for i, event in enumerate(events[:-1] if read_error else events)):
        raise ValueError("Retained wire event sequence changed")
    created = events[0].get("response") or {}
    response_id = created.get("id")
    payload = []
    if part is not None:
        content = part.get("part")
        if (not isinstance(content, dict) or content.get("type") != "output_text"
                or content.get("text") != done.get("text") or content.get("annotations") not in (None, [])
                or content.get("logprobs") not in (None, [])
                or any(part.get(key) != done.get(key) for key in ("item_id", "output_index", "content_index"))):
            raise ValueError("The closed content part does not match the ending text item")
    for event in events if open_wire else events[:-terminal_count]:
        if event.get("type") == "response.metadata":
            # A provider envelope does not create a message/item or complete a
            # request. Keep the exact event in the archived wire transcript.
            if (set(event) != {"type", "sequence_number", "response_id", "metadata"}
                    or not response_id or event["response_id"] != response_id
                    or not isinstance(event["metadata"], dict)):
                raise ValueError("Provider metadata is not scoped to the interrupted response")
            continue
        # This SSE gateway can mark an open final-answer item "completed" in
        # its added event. Only normalize that marker for an unfinished stream.
        # The parser still requires one open text item, with no final/tool item sealed.
        item = event.get("item", {})
        if (open_delta and event["type"] == "response.output_item.added"
                and item.get("type") == "message" and item.get("phase") == "final_answer"
                and item.get("status") == "completed"):
            event = dict(event, item=dict(item, status="in_progress"))
        payload.append(dict(event, sequence_number=len(payload)))
    prefix_call = dict(call, transport=dict(call["transport"], events=len(payload)))
    prefix_error = dict(error, error="Responses stream ended without response.completed",
                        raw_response={"incomplete_stream_events": payload})
    partial = _interrupted_message(prefix_call, prefix_error, partial_final=True)
    if partial is None and (http2_error or (read_error and not provider_failed_before_answer)):
        projected = _opaque_summary_projection(payload)
        if projected is not None and projected is not payload:
            partial = _interrupted_message(
                dict(prefix_call,transport=dict(prefix_call["transport"],events=len(projected))),
                dict(prefix_error,raw_response={"incomplete_stream_events":projected}),
                partial_final=True)
    if partial is None and (open_delta or (read_error and not provider_failed_before_answer
                                              and payload[-1].get("type")=="response.output_text.delta")):
        # Some providers emit a fully closed public commentary item before
        # interrupting final text. Validate both segments with the same parser.
        final_start = next((index for index, event in enumerate(payload)
                            if event.get("type") == "response.output_item.added"
                            and event.get("item", {}).get("phase") == "final_answer"), None)
        if final_start is not None:
            before = payload[:final_start]
            final = payload[final_start:]
            final_index = final[0].get("output_index")
            expected_index = sum(event["type"] == "response.output_item.added" for event in before)
            if final_index == expected_index and all(event.get("output_index") == final_index for event in final):
                commentary = _interrupted_message(
                    dict(prefix_call, transport=dict(prefix_call["transport"], events=len(before))),
                    dict(prefix_error, raw_response={"incomplete_stream_events": before}), partial_final=False)
                if commentary and commentary.get("public_commentary_items"):
                    header = [event for event in before if event["type"] in (
                        "response.created", "response.in_progress", "response.queued")]
                    projected = [*header, *(dict(event, output_index=0) for event in final)]
                    projected = [dict(event, sequence_number=index) for index, event in enumerate(projected)]
                    fragment = _interrupted_message(
                        dict(prefix_call, transport=dict(prefix_call["transport"], events=len(projected))),
                        dict(prefix_error, raw_response={"incomplete_stream_events": projected}), partial_final=True)
                    if fragment:
                        partial = dict(fragment, output_index=final_index,
                                       prior_public_commentary_sha256=commentary["public_commentary_sha256"])
    opaque_only = False
    if partial is None and (read_error or open_opaque) and len(payload) == 3:
        start, progress, opened = payload
        item = opened.get("item", {})
        opened_response = start.get("response", {})
        second_response = progress.get("response", {})
        if ([entry.get("type") for entry in payload] ==
                ["response.created","response.in_progress","response.output_item.added"]
                and opened_response.get("id") and opened_response["id"] == second_response.get("id")
                and all(response.get("status") in ("in_progress","queued") and not response.get("error")
                        and not response.get("output") for response in (opened_response,second_response))
                and opened.get("output_index") == 0 and item.get("type") == "reasoning" and item.get("id")
                and not item.get("summary") and not item.get("content")
                and isinstance(item.get("encrypted_content",""),str)):
            opaque_only = True
            partial = dict(fragment_kind="opaque_item_without_public_answer",response_id=opened_response["id"],
                           item_id=item["id"],output_index=0,incomplete_text_bytes=0,
                           partial_final_sha256=hashlib.sha256(b"").hexdigest(),completed_response=False,
                           tool_items_executed=False,original_request_replayed=False)
    if provider_failed_before_answer and not opaque_only:
        raise ValueError("Provider failure recovery requires an opaque prefix without a public decision")
    if (partial is None or (not (read_error or open_opaque) and (done.get("item_id") != partial["item_id"]
            or done.get("output_index") != partial["output_index"]))):
        raise ValueError("Last text event belongs to another response item")
    text = "".join(event["delta"] for event in payload
                   if event["type"] == "response.output_text.delta"
                   and event.get("item_id") == partial["item_id"]
                   and event.get("output_index") == partial["output_index"])
    if (not (read_error or open_wire) and done.get("text") != text
            or hashlib.sha256(text.encode()).hexdigest() != partial["partial_final_sha256"]):
        raise ValueError("The done text differs from the complete ordered delta sequence")

    uid = call.get("request_uid")
    if not isinstance(uid, str) or not re.fullmatch("[0-9a-f]{32,64}", uid):
        raise ValueError("The original request ID is absent")
    request = directory / "requests" / (uid + ".json")
    target = directory / "dispatch_targets" / (uid + ".json")
    current_target = directory / "dispatch_target.json"
    target_value = read_artifact(target)
    route = tuple(call.get(k) for k in ("provider", "base_url", "model"))
    accepted = target_value.get("accepted_response_models", ())
    if (read_artifact(request) != call or route not in APPROVED_ROUTES
            or target_value != call.get("request_target") or read_artifact(current_target) != target_value
            or route != tuple(target_value.get(k) for k in ("provider", "base_url", "model"))
            or target_value.get("response_mode") != "sse"
            or payload[0]["response"].get("model") not in accepted
            or ("model" in done and done["model"] not in accepted)):
        raise ValueError("The wire text does not belong to the committed approved provider and model")
    hashes = {stream: "stream_events_sha256", target: "request_target_sha256",
              directory / "input.json": "input_sha256", directory / "prompt.txt": "prompt_sha256",
              directory / "schema.json": "schema_sha256", directory / "api_schema.json": "api_schema_sha256"}
    if any(digest(path) != call.get(key) for path, key in hashes.items()):
        raise ValueError("The original prompt, target, schema or event bytes differ")
    attached_file = directory / "ATTACHED_IMAGES.json"
    attachment = read_artifact(attached_file)
    images = [dict(handle=row["record"]["image_handle"], sha256=row["record"]["image_sha256"])
              for row in attachment["images"]]
    if (attachment["model_input_sha256"] != call["input_sha256"] or images != call["evidence_images"]
            or call["dispatched_image_sha256"] != [row["sha256"] for row in images]):
        raise ValueError("The retained final-text event differs from the original image attachments")
    paths = [call_file, error_file, request, current_target, attached_file, *hashes]
    kind = ("opaque_item_without_public_answer" if opaque_only else "unsealed_final_upstream_read_error"
            if read_error else "unsealed_final_delta" if open_delta else "unsealed_final_content_done"
            if part_done else "unsealed_final_text_done")
    if http2_error:
        kind = "unsealed_final_http2_stream_error"
    if provider_failed_before_answer:
        kind = "provider_server_error_before_public_answer"
    return dict(partial, fragment_kind=kind,event_count=raw_count,
                request_uid=uid, stream_sha256=digest(stream), source_call_sha256=digest(call_file),
                source_error_sha256=digest(error_file), event_text_matches_all_deltas=True,
                output_item_complete=False, evidence_sha256={str(path): digest(path) for path in paths})
