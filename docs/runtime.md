# Runtime map

The release has one development tree. A worker receives a complete, isolated import tree for its stage. `common/` owns files with identical bytes across all stages. A folder such as `roles/kinematics+dynamics/` owns one identical file shared by just those stages. Single-role folders own the remaining files. The assembler rejects two owners of the same destination and checks the complete input tree and per-role fingerprints.

## Trace a task

| Boundary | Producer | What the next worker needs |
| --- | --- | --- |
| Source to scene | Prelude | Source identity, calibrated frames, object and mechanism bindings, support geometry, model and initial state |
| Scene to reference | Kinematics | Valid object targets, continuous hand motion, clearances, the selected hand model and clock mapping |
| Reference to control | Dynamics | Original hand reference, object motion, editable commands, contact and load measurements |
| Control to delivery | Original Dynamics role | Measured trajectories, full independent replay and assessment against source intent |

Prelude assembles only the geometry required by the manipulation. Keep a bearing surface, mating face or actuator when it changes the action. A lamp's switch can be material to a task even when light emission is outside the simulation. Use the calibrated source clock when combining video and motion samples. Preserve source omissions explicitly.

Kinematics may adjust the hand and uncertain estimates based on the observed source, subject to reliable object constraints. Each hand implementation is selected through its own binding. A delivery must identify the exact scene it used.

Dynamics works from object motion, actual contact and the original human motion. A short window can isolate the first relevant error. A full draft can resolve coupling across later operations. An unchanged, verified integration prefix can be reused by either. A complete independent replay and the original role's assessment remain separate from exploration.

## Workbench and Library

Start with `src/agent_retarget/rua/` in the assembled role directory.

| File | Use |
| --- | --- |
| `session.py`, `production_epoch.py` | Request construction, committed checkpoints and adoption |
| `task_experience.py`, `library_catalog.py` | Case and method discovery |
| `library_jobs.py`, `library_program.py` | Inspect input binding and reusable code |
| `library_closeout.py` | Follow the original role's publication and storage receipts |
| `native_operation_cycle.py`, `control_window.py` | Follow a control edit into an actual measurement |

Each stage owns a separate Library. The strong and weak kinematic inputs have separate namespaces within that stage. Experience and the corresponding case Guide are separately tagged and paired for retrieval. The third layer contains reusable Skills and Code. A single case can supply several independently searchable methods. Preserve cases with different applicability even when their labels overlap.

Keep operation, object type and object names consistent across storage and search. Also index relevant analysis, measurement, wrist motion, grasp and manipulation primitives. Update a truly equivalent entry in place and keep its history. A different method or applicability warrants a distinct entry. Validate adoption from a fresh runtime using the receiving case's bindings. A result in search, a mounted file, an executed function and an output used in control are four different facts.

## Maintenance

Use [the repository guide](../AGENTS.md) for development instructions. Keep the solver's role instructions next to its code. This split follows the navigation guidance in [OpenAI's Harness engineering](https://openai.com/index/harness-engineering/) and the repository-level conventions in [Codex's contributor instructions](https://github.com/openai/codex/blob/main/AGENTS.md).
