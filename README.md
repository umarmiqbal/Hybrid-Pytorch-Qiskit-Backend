# Quantum simulator tests and benchmarks

## 1. Install dependencies

Use the Python environment in which your Qiskit backend is installed:

```bash
pip install torch qiskit pytest
```

## 2. Run correctness tests

From this folder:

```bash
pytest -q
```

The tests cover deterministic states, a one-qubit superposition, Bell-state
correlations, conditional sampling, MPS sampling, nonadjacent MPS gate routing,
and the backend's >30-qubit MPS dispatch.

## 3. Run benchmarks

```bash
python benchmarks/benchmark_pytorch_backend.py \
  --dense 8 12 16 20 24 \
  --mps 31 32 40 \
  --shots 2048 \
  --repeats 3
```

Results are written to `benchmark_results.csv`.

Start with the defaults. Do not immediately add 25–30-qubit dense cases:
complex64 statevector amplitudes alone require approximately 8 * 2**n bytes
(so 30 qubits require 8 GiB before temporary tensors and other overhead).

## 4. What changed in this initial patch

Both calls that sampled a bit from a probability of zero were inverted:
`torch.bernoulli(p0)` returns one with probability `p0`. They now use
`torch.bernoulli(1 - p0)`.

This is a minimal patch, not a claim that the entire backend is correct.
In particular, the tests should be run before using benchmark measurements
in a paper. The gate-ordering tests are intended to expose convention errors.
