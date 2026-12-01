
import csv
from pathlib import Path

from qiskit import QuantumCircuit

from pytorch_backend import PyTorchBackend


def make_validation_circuits():
    circuits = {}

    # Test 1: Control = 0, target = 1.
    qc = QuantumCircuit(2, 2)
    qc.x(1)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    circuits["cx_control_zero"] = qc

    # Test 2: Control = 1, target = 0.
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    circuits["cx_control_one"] = qc

    # Test 3: Bell state.
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    circuits["bell_state"] = qc

    # Test 4: Nonadjacent logical qubits.
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 2)
    qc.rz(0.37, 2)
    qc.cx(2, 0)
    qc.measure(range(3), range(3))
    circuits["nonadjacent_cx"] = qc

    # Test 5: SWAP followed by CX.
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 2)
    qc.swap(2, 1)
    qc.cx(1, 0)
    qc.measure(range(3), range(3))
    circuits["swap_and_cx"] = qc

    # Test 6: A less trivial circuit with several gate types.
    qc = QuantumCircuit(4, 4)
    qc.h(0)
    qc.ry(0.73, 1)
    qc.cx(0, 3)
    qc.cz(1, 2)
    qc.rz(0.41, 3)
    qc.cx(3, 1)
    qc.swap(0, 2)
    qc.measure(range(4), range(4))
    circuits["mixed_gates"] = qc

    return circuits


def validate_one(name, circuit, path):
    n = circuit.num_qubits

    if path == "dense":
        threshold = 30
    elif path == "MPS":
        threshold = 0
    else:
        raise ValueError(f"Unknown simulation path: {path}")

    backend = PyTorchBackend(
        num_qubits=n,
        dense_threshold=threshold,
        max_bond=64,
        validate=True,
        validation_max_qubits=n,
    )

    try:
        result = backend.run(
            circuit,
            shots=1024,
        ).result()

        counts = result.get_counts()

        assert sum(counts.values()) == 1024

        return {
            "circuit": name,
            "path": path,
            "qubits": n,
            "status": "PASS",
            "error": "",
        }

    except Exception as exc:
        return {
            "circuit": name,
            "path": path,
            "qubits": n,
            "status": "FAIL",
            "error": str(exc),
        }


def main():
    circuits = make_validation_circuits()

    rows = []

    for name, circuit in circuits.items():
        for path in ["dense", "MPS"]:
            print(
                f"Validating {name}: "
                f"{circuit.num_qubits} qubits, {path}..."
            )

            row = validate_one(name, circuit, path)
            rows.append(row)

            if row["status"] == "PASS":
                print("  PASS")
            else:
                print(f"  FAIL: {row['error']}")

    output = Path("qiskit_validation_results.csv")

    with output.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "circuit",
                "path",
                "qubits",
                "status",
                "error",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    passed = sum(row["status"] == "PASS" for row in rows)
    failed = len(rows) - passed

    print("\nValidation summary")
    print("------------------")
    print(f"Total:  {len(rows)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"\nResults saved to: {output.resolve()}")


if __name__ == "__main__":
    main()
