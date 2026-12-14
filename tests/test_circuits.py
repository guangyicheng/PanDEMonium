import json

import pytest

from perturbation_bp.circuits import discover, parse_circuit_name, read_metadata, select, write_manifest

from conftest import surface_circuit

EXAMPLE = ("circuit=bicycle_bivariate_18_4_3_memory_X,distance=3,rounds=3,error_rate=0.008,"
           "noise_model=uniform_circuit,basis=CX,A=x+1+y,B=x+1+xy^2")


def test_parse_example_name():
    m = parse_circuit_name(EXAMPLE)
    assert m == {
        "circuit": "bicycle_bivariate_18_4_3_memory_X", "distance": 3, "rounds": 3,
        "error_rate": 0.008, "noise_model": "uniform_circuit", "basis": "CX",
        "A": "x+1+y", "B": "x+1+xy^2", "code": "bicycle_bivariate_18_4_3", "memory": "X",
    }
    assert isinstance(m["distance"], int) and isinstance(m["error_rate"], float)


def test_parse_edge_cases():
    assert parse_circuit_name("circuit=c_memory_choi_XZ")["memory"] == "choi_XZ"
    assert parse_circuit_name("size=144_12_12,p=1e-05") == {"size": "144_12_12", "p": 1e-05}
    assert parse_circuit_name("bb_n72_d6_p0.001_zmem") is None
    assert parse_circuit_name("a=1,a=2") is None  # duplicate key


def test_sidecar_and_fallback(tmp_path):
    plain = tmp_path / "bb_n72_d6_p0.001_zmem.stim"
    surface_circuit(0.001).to_file(plain)
    with pytest.warns(UserWarning, match="file name only"):
        assert read_metadata(plain) == {"circuit": "bb_n72_d6_p0.001_zmem"}

    plain.with_suffix(".json").write_text(json.dumps({"code": "bb72", "error_rate": 0.001}))
    assert read_metadata(plain) == {"code": "bb72", "error_rate": 0.001}


def _write(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    surface_circuit(0.001).to_file(folder / f"{name}.stim")


def test_discover_select_and_manifest(tmp_path):
    root = tmp_path / "circuits"
    for code in ("rot", "unrot"):
        for p in ("0.001", "0.002"):
            _write(root / code, f"circuit={code}_memory_Z,distance=3,error_rate={p}")

    found = discover([root, root / "rot"])  # overlapping paths are listed once
    assert len(found) == 4

    assert len(select(found, {"code": "rot"})) == 2
    assert len(select(found, {"code": "*rot"})) == 4
    assert len(select(found, {"error_rate": 1e-3})) == 2
    assert len(select(found, {"error_rate": [0.001, 0.002], "code": "unrot"})) == 2
    assert select(found, {"missing_key": 1}) == []

    manifest = write_manifest(root, with_stats=True)
    entries = json.loads(manifest.read_text())
    assert len(entries) == 4 and all(e["num_detectors"] > 0 for e in entries)
    again = discover([manifest])
    assert [c.path.resolve() for c in again] == [c.path.resolve() for c in found]
    assert [c.metadata for c in again] == [c.metadata for c in found]
