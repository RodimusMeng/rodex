# RoDex · OakInk2

This release combines the production source for scene preparation, hand kinematics and physical control. It captures the default stage entry points on 22 December 2026. Existing sessions can continue with their own pinned code. The package contains no session history or historical releases.

## Verify the complete package

Use Python 3.12 or 3.13 and Git on Linux or macOS. Run the following from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-smoke.txt
.venv/bin/python verify.py --output build
```

The final command checks every source and binding digest, constructs all three stage environments together, checks the complete file inventories and compiles every Python module. It then imports the stage entry points and runs five offline tests, including a local control correction and 500 MuJoCo integration steps on a synthetic model. No API calls, recordings, credentials or live workers are required.

Omit `--output build` for a temporary verification. Choose a new output directory when keeping the result. With Python and Git alone, `python3 verify.py --source-only` verifies and compiles the complete source package.

## Read the code

| Stage | Source | Handoff |
| --- | --- | --- |
| Prelude | [Scene completion](source/src/agent_retarget/rua/scene_completion.py) · [Scene delivery](source/src/agent_retarget/rua/prelude_delivery.py) | Validated object geometry, functional interfaces and initialization |
| Kinematics | [Hand retargeting](source/src/agent_retarget/rua/kinematic_retarget.py) · [Reference](source/src/agent_retarget/rua/reference.py) | Wrist and finger references aligned with the original object clock |
| Dynamics | [Physical control](source/src/agent_retarget/rua/native_operation_cycle.py) · [Execution and replay](source/src/agent_retarget/retarget/reference_execution.py) | Executed controls, measured contact loads and motion errors |

The [source directory](source) presents each path once, with the implementation of its principal stage visible directly. The [workbench](source/src/agent_retarget/rua/case_workbench.py), [numerical methods](source/library) and [host helpers](host) support the pipeline.

Some modules have different contracts at different stages. In particular, the session, workbench and source verification functions are not interchangeable. The [release manifest](release.json) records the shared files, omissions and exact hashes for the three stage environments. The [bindings](bindings) contain only the changes required to reproduce these environments. A change shared by two stages appears once.

Use the verified output for execution. Each stage receives its own ordinary Python import root under `build/<stage>/src`, where the stage is `prelude`, `kinematics` or `dynamics`. The source directory is a reading and build input. No stage selector, patch process or additional checks run inside the solver.

## External inputs and configuration

- The public export replaces deployment paths, account identities, endpoints and model names with configuration or aliases. Set `RODEX_ROOT` for local resources. The default is `~/.local/share/rodex`.
- Dataset access defaults to local files. A separately provisioned local range service requires `OAKINK2_LOCAL_ONLY=0`, `RODEX_DATA_PORT` and `RODEX_DATA_TOKEN_FILE`.
- The HTTP adapter starts with no authorized endpoints. An operator supplies a private profile through `RODEX_PROFILE_DIR`, an approved HTTPS endpoint such as `RODEX_GATEWAY_URL`, the corresponding key policy and matching model aliases. Store credentials outside the repository.
- Full task execution requires authorized OakInk2 inputs, hand and object assets, model weights, scene and vision providers, and the relevant Flash, DexAgent, USDCraft or GPU integrations. Supply these dependencies separately. The provided requirements cover the offline checks.
- For legacy contact indexing, compile `src/agent_retarget/retarget/contact_json_index.c` as `bin/contact_json_index.so` in the target environment. Compiled objects are excluded.

The build verifies the exported source. It does not issue production signatures or authorize resuming private sessions. The package excludes site-specific dispatch scripts, operational evidence, private data, third-party implementations and unlaunched candidates.
