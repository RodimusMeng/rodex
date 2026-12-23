"""Identity of deterministic measurements only.

The release, program, evidence and independent replay always keep their real
identity. Only the reviewed in-place change of array publication can address
the same cached measurements. Unknown builds use their actual digests.
"""
from functools import cache
import hashlib
import json
from pathlib import Path

# Generated from the two complete frozen inventories. The stamp covers all
# Python sources, including this file with just its stamp field zeroed.
STAMP = "560862004d0a6933eb6c15a57da97244a5b80994a51780395340a967cc859f3a"
SOURCE = "cf70ff7178a6e37588122c805554de8dbb203106f267d6bdad44dc74d734dd1c"
SERIALIZER = "dd5cc754f2e46fc7dcb1067644b244d2cbe6a8d4c76eeb344835a16ca5207988"
MEASUREMENT_FILES = [
    [
        [
            "53e41cc32971c62510fa9d7eb8dd4dad53e5469ab716808f885b7c8e37d74703",
            "546eec02721844678b630da13fe258641266bc693a662b9e742c90d85c672af0",
            "eb6d5296550ade51eda46870c7a7ec3d806baadaa84657b5107a0350ace1629b",
            "f5abd7870569fe468251900db4b86e4e28d5afcb44343a3395d8774062e9bf06"
        ],
        [
            "aa77f1041183eec93645bc79afda1fa222a9921a4e1d4e2a38e94215db8c8828",
            "546eec02721844678b630da13fe258641266bc693a662b9e742c90d85c672af0",
            "2afbc9014a6f90e16e762b99acba357759a5118c35ec11052810b30e6ec1b35d",
            "f5abd7870569fe468251900db4b86e4e28d5afcb44343a3395d8774062e9bf06"
        ]
    ],
    [
        [
            "b852b7144de0f069358ada31a2fef4fd28ec72395c26d273dbb954a290c69b2d",
            "49d92d04edc7a02ac6f2f1eb83e3b27f01856a90a235048467511ccce618b7a1",
            "76f17d15cc3c79f1cdebb2a2d0c2e512879cea7b67d7dc687fb40ca112a87ad5",
            "53e41cc32971c62510fa9d7eb8dd4dad53e5469ab716808f885b7c8e37d74703",
            "eb6d5296550ade51eda46870c7a7ec3d806baadaa84657b5107a0350ace1629b",
            "546eec02721844678b630da13fe258641266bc693a662b9e742c90d85c672af0",
            "f5abd7870569fe468251900db4b86e4e28d5afcb44343a3395d8774062e9bf06"
        ],
        [
            "caea02c764063594752940357f2324336f2bb8d7bab2be5171db360f53f8798e",
            "49d92d04edc7a02ac6f2f1eb83e3b27f01856a90a235048467511ccce618b7a1",
            "b21285049eb4e4d43935deb855dd09f88516442301bcbee394f833fa6f3ddf75",
            "aa77f1041183eec93645bc79afda1fa222a9921a4e1d4e2a38e94215db8c8828",
            "2afbc9014a6f90e16e762b99acba357759a5118c35ec11052810b30e6ec1b35d",
            "546eec02721844678b630da13fe258641266bc693a662b9e742c90d85c672af0",
            "f5abd7870569fe468251900db4b86e4e28d5afcb44343a3395d8774062e9bf06"
        ]
    ]
]


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _tree(files):
    return _sha(json.dumps(files, sort_keys=True).encode())


def package_key(files):
    """Use the same file inventory as implementation_identity, without a second scan."""
    path = Path(__file__)
    raw = path.read_bytes()
    name = "rua/" + path.name
    if files.get(name) == _sha(raw):
        normalized = dict(files)
        normalized[name] = _sha(raw.replace(STAMP.encode(), b"0" * 64, 1))
        if _tree(normalized) == STAMP:
            return SOURCE
    return _tree(files)


@cache
def current_package():
    """One measurement namespace per immutable worker. Release verification stays independent."""
    from .session import implementation_files
    return package_key(implementation_files())


def measurement_code(values):
    """Only use reviewed byte-for-byte dependencies as a set, never mix source versions."""
    from agent_retarget import storage_pressure
    from .perception import digest

    if current_package() != SOURCE:
        return [*values, current_package()]
    if digest(storage_pressure.__file__) != SERIALIZER:
        return [*values, digest(storage_pressure.__file__)]
    # An unknown dependency must not partially inherit the approved namespace.
    for installed, previous in MEASUREMENT_FILES:
        if len(installed) == len(values) and list(installed) == values:
            return list(previous)
    return values
