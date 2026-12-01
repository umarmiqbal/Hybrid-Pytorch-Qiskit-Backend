import pytest
import torch

from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, CXGate
from pytorch_backend import PyTorchBackend, PyTorchJob, MPS


def run_counts(circuit, shots=4096):
    backend = PyTorchBackend(num_qubits=max(1, circuit.num_qubits))
    return backend.run(circuit, shots=shots).result().get_counts()


def test_conditional_sampler_zero_probability_state_returns_zero_bits():
    """A deterministic |00> distribution must never produce 1s."""
    job = PyTorchJob.__new__(PyTorchJob)
    job._shots = 128
    probs = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)

    samples = job._conditional_sample_vectorized(probs, 2)

    assert samples.shape == (128, 2)
    assert torch.all(samples == 0)


def test_dense_sampler_deterministic_zero_state():
    qc = QuantumCircuit(2, 2)
    qc.measure([0, 1], [0, 1])

    counts = run_counts(qc)

    assert counts == {"00": 4096}


def test_dense_sampler_deterministic_one_state():
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.measure(0, 0)

    counts = run_counts(qc)

    assert counts == {"1": 4096}


def test_dense_hadamard_is_approximately_uniform():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)

    counts = run_counts(qc)
    p_one = counts.get("1", 0) / 4096

    assert 0.46 < p_one < 0.54


def test_dense_bell_state_has_correlated_measurements():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    counts = run_counts(qc)

    assert set(counts).issubset({"00", "11"})
    assert counts.get("00", 0) > 0
    assert counts.get("11", 0) > 0


def test_mps_sampler_product_zero_state():
    mps = MPS(3, "cpu")
    samples = mps.sample(256)

    assert samples.shape == (256, 3)
    assert torch.all(samples == 0)


def test_mps_sampler_bell_state_is_correlated():
    mps = MPS(2, "cpu")
    h = torch.tensor(HGate().to_matrix(), dtype=torch.complex64)
    cx = torch.tensor(CXGate().to_matrix(), dtype=torch.complex64)

    mps.apply_1q(h, 0)
    mps.apply_2q(cx, 0, 1)
    samples = mps.sample(2048)

    # This catches both the sampler's bit-polarity error and basic MPS
    # two-qubit application/sampling problems.
    assert torch.all(samples[:, 0] == samples[:, 1])
    p_one = samples[:, 0].float().mean().item()
    assert 0.43 < p_one < 0.57


def test_mps_nonadjacent_logical_qubits_remain_correlated():
    """Exercise the MPS swap-routing path with a nonadjacent pair."""
    mps = MPS(3, "cpu")
    h = torch.tensor(HGate().to_matrix(), dtype=torch.complex64)
    cx = torch.tensor(CXGate().to_matrix(), dtype=torch.complex64)

    mps.apply_1q(h, 0)
    mps.apply_2q(cx, 0, 2)
    samples = mps.sample(1024)

    assert torch.all(samples[:, 0] == samples[:, 2])
    assert torch.all(samples[:, 1] == 0)


def test_mps_backend_path_activates_above_30_qubits():
    """A shallow 31-qubit GHZ circuit exercises the backend's MPS dispatch."""
    n = 31
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    qc.measure(range(n), range(n))

    counts = run_counts(qc, shots=128)

    assert set(counts).issubset({"0" * n, "1" * n})
    assert sum(counts.values()) == 128



def test_dense_validation_against_qiskit_control_zero_target_one():
    """
    Validate dense simulation against Qiskit using an asymmetric CX input.

    q0 = 0 (control)
    q1 = 1 (target)

    The CX must leave the state unchanged.
    """
    qc = QuantumCircuit(2, 2)
    qc.x(1)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    backend = PyTorchBackend(
        num_qubits=2,
        validate=True,
        validation_max_qubits=2,
    )

    result = backend.run(qc, shots=1024).result()

    assert result.get_counts() == {"10": 1024}


def test_dense_validation_against_qiskit_control_one_target_zero():
    """
    Validate the opposite asymmetric CX input.

    q0 = 1 (control)
    q1 = 0 (target)

    The CX must flip q1.
    """
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    backend = PyTorchBackend(
        num_qubits=2,
        validate=True,
        validation_max_qubits=2,
    )

    result = backend.run(qc, shots=1024).result()

    assert result.get_counts() == {"11": 1024}


def test_mps_validation_against_qiskit_control_zero_target_one():
    """
    Force the MPS path on a small circuit and validate against Qiskit.
    """
    qc = QuantumCircuit(2, 2)
    qc.x(1)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    backend = PyTorchBackend(
        num_qubits=2,
        dense_threshold=0,
        max_bond=64,
        validate=True,
        validation_max_qubits=2,
    )

    result = backend.run(qc, shots=1024).result()

    assert result.get_counts() == {"10": 1024}


def test_mps_validation_against_qiskit_control_one_target_zero():
    """
    Force MPS simulation with the opposite asymmetric CX input.
    """
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    backend = PyTorchBackend(
        num_qubits=2,
        dense_threshold=0,
        max_bond=64,
        validate=True,
        validation_max_qubits=2,
    )

    result = backend.run(qc, shots=1024).result()

    assert result.get_counts() == {"11": 1024}


def test_mps_validation_nonadjacent_qubits_against_qiskit():
    """
    Validate MPS swap routing against Qiskit's reference probabilities.
    """
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 2)
    qc.rz(0.37, 2)
    qc.cx(2, 0)
    qc.measure(range(3), range(3))

    backend = PyTorchBackend(
        num_qubits=3,
        dense_threshold=0,
        max_bond=64,
        validate=True,
        validation_max_qubits=3,
    )

    result = backend.run(qc, shots=2048).result()

    assert sum(result.get_counts().values()) == 2048