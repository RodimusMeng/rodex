# RoDex

RoDex retargets observed hand–object interactions to articulated hands in simulation. A single release binds three workers. The scene, motion reference and physical execution remain separately attributable to their original owners.

| Worker | Input | Product |
| --- | --- | --- |
| Prelude | Source observation, object identities, assets, task semantics | Assembled scene, bindings, initial state and mechanism geometry |
| Kinematics | Signed scene and source hand and object tracks | Continuous hand reference in the same coordinates and clock |
| Dynamics | Signed reference, scene, task and source evidence | Explicit commands, measured motion, independent replay and owner assessment |

## Run the offline checks

Use Python 3.13 in an environment outside the checkout. The test suite builds a temporary release, loads each worker in its own interpreter, exercises MuJoCo, checks recovery, and rejects inconsistent releases. It needs no API key, production queue or dataset.

```sh
python3.13 -m venv ../rodex-env
../rodex-env/bin/python -m pip install -r requirements-smoke.txt
../rodex-env/bin/python -IB tools/verify.py
```

To inspect the complete source view of each worker, choose a new destination outside the checkout.

```sh
../rodex-env/bin/python -IB tools/assemble.py ../rodex-workers
```

The output contains `prelude/`, `kinematics/` and `dynamics/`. Open a worker's `src/agent_retarget/rua/` for its complete imports and `library/` for its role instructions and reusable methods.

## Find the implementation

- [Stage entry and execution](common/src/agent_retarget/rua/pipeline.py) connects observed scenes, references and native control.
- [Control windows](common/src/agent_retarget/rua/control_window.py), [humanlike corrections](common/src/agent_retarget/rua/humanlike_control.py) and [probe measurements](common/src/agent_retarget/rua/probe_trace.py) support iterative control against object motion.
- [Release selection](host/unified_production.py) binds the three components, their Library generation and the selected launchers together.
- [Source layout and contracts](docs/runtime.md) describes the role directories, evidence, reuse and continuation.
- [Storage and recovery](docs/storage.md) covers result publication, disk pressure and detached copies of archived history.
- [Release checks](docs/release.md) distinguishes portable tests, private reconstruction and live qualification.

The repository includes the first-party worker sources and portable host components. Dataset records, trained assets, external packages, service profiles, deployment-specific launchers, case histories and the live Library are managed separately. Full production assembly requires the matching site inputs identified by [release.json](release.json).
