"""
Reproducible timing harness for the custom PyTorch Qiskit backend.

Run from this directory:
    python benchmarks/benchmark_pytorch_backend.py --dense 8 12 16 20 24 --mps 31 32 40

The script reports wall-clock execution time, shots/second, and the ideal
statevector amplitude storage estimate (8 * 2**n bytes for complex64).
It deliberately does not claim that this estimate is total process memory.
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
from qiskit import QuantumCircuit

from pytorch_backend import PyTorchBackend


def make_ghz_circuit(n):
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    qc.measure(range(n), range(n))
    return qc


def benchmark_one(n, shots, repeats, device_label):
    qc = make_ghz_circuit(n)
    backend = PyTorchBackend(num_qubits=n)

    # One warm-up run; excluded from reported timing.
    backend.run(qc, shots=shots).result()

    timings = []
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = backend.run(qc, shots=shots).result()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        timings.append(elapsed)

        counts = result.get_counts()
        assert sum(counts.values()) == shots
        assert set(counts).issubset({"0" * n, "1" * n})

    median_s = statistics.median(timings)
    row = {
        "qubits": n,
        "path": "MPS" if n > 30 else "dense",
        "shots": shots,
        "repeats": repeats,
        "median_seconds": median_s,
        "mean_seconds": statistics.mean(timings),
        "shots_per_second": shots / median_s,
        "statevector_amplitude_GiB": (8 * (2 ** n)) / (1024 ** 3),
        "device": device_label,
    }
    if torch.cuda.is_available():
        row["cuda_peak_allocated_MiB"] = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
        )
    else:
        row["cuda_peak_allocated_MiB"] = ""
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", nargs="*", type=int, default=[8, 12, 16, 20])
    parser.add_argument("--mps", nargs="*", type=int, default=[31, 32, 40])
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="benchmark_results.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for n in args.dense + args.mps:
        if n <= 0:
            raise ValueError("Qubit counts must be positive.")
        if n <= 30 and n in args.mps:
            print(f"Note: {n} uses dense path because the dispatch threshold is >30.")
        if n > 30 and n in args.dense:
            print(f"Note: {n} uses MPS path because the dispatch threshold is >30.")
        print(f"Benchmarking n={n}, shots={args.shots}, device={device} ...")
        row = benchmark_one(n, args.shots, args.repeats, device)
        rows.append(row)
        print(row)

    output = Path(args.output)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved results to: {output.resolve()}")


if __name__ == "__main__":
    main()
