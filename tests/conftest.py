from pathlib import Path

import pytest
import stim


def surface_circuit(p: float, distance: int = 3) -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def circuit_filename(p: float, distance: int = 3) -> str:
    return (f"circuit=rotated_surface_code_memory_X,distance={distance},rounds={distance},"
            f"error_rate={p},noise_model=test,basis=CX.stim")


# A minimal working spec per backend: the Rust backends are min-sum only (no
# `method`), and relay splits its budget into pre_iter / set_max_iter.
BACKEND_SPECS = {
    "numpy": {"method": "min_sum", "max_iter": 20},
    "ldpc": {"method": "min_sum", "max_iter": 20},
    "relay": {"method": "min_sum", "max_iter": 20},
    "relay_rust": {"pre_iter": 20, "set_max_iter": 20, "num_sets": 10},
    "minsum_rust": {"max_iter": 20},
}


def spec_for(backend: str) -> dict:
    return {"backend": backend, **BACKEND_SPECS[backend]}


@pytest.fixture
def circuit_dir(tmp_path) -> Path:
    """A folder of two small, correctly named surface-code circuits."""
    folder = tmp_path / "circuits"
    folder.mkdir()
    for p in (0.004, 0.008):
        surface_circuit(p).to_file(folder / circuit_filename(p))
    return folder


def write_config(path: Path, circuit_dir: Path, output_dir: Path, *, max_shots=200,
                 pieces=1, ms_max_iter=30, collection="", extra="") -> Path:
    path.write_text(f"""
[experiment]
name = "t"
output_dir = "{output_dir}"
seed = 5

[circuits]
paths = ["{circuit_dir}"]

[collection]
max_shots = {max_shots}
pieces = {pieces}
{collection}

[decoders.ms]
backend = "numpy"
method = "min_sum"
alpha = 0.9
max_iter = {ms_max_iter}

[decoders.bposd]
backend = "ldpc"
method = "min_sum"
max_iter = 30
osd_order = 0

[[setups]]
name = "ms"
decoder = "ms"

[[setups]]
name = "ms_ens3"
decoder = "ms"
ensemble_size = 3
perturb_size = 1e-2

[[setups]]
name = "bposd"
decoder = "bposd"
{extra}
""")
    return path
