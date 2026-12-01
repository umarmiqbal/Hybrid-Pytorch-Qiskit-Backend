import torch
import numpy as np
import uuid

from qiskit.result import Result
from qiskit.providers import JobV1, JobStatus, BackendV2, Options
from qiskit.transpiler import Target, InstructionProperties
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import (
    IGate, XGate, YGate, ZGate, HGate, SGate, TGate,
    CXGate, CZGate, SwapGate, RZGate, RXGate, RYGate, Measure,
)


class PyTorchJob(JobV1):
    def __init__(self, backend, circuits, shots):
        super().__init__(backend, str(uuid.uuid4()))
        self._circuits = circuits if isinstance(circuits, list) else [circuits]
        self._shots = shots

    def submit(self):
        pass

    def status(self):
        return JobStatus.DONE

    def result(self):
        results = []
        device = "cuda" if torch.cuda.is_available() else "cpu"

        for circ in self._circuits:
            self._validate_circuit(circ)

            active_qubits, measure_map = self._analyze_circuit(circ)
            num_active = len(active_qubits)
            qubit_map = {orig: i for i, orig in enumerate(active_qubits)}

            if num_active > self._backend.dense_threshold:
                counts = self._run_mps(
                    circ, device, active_qubits, qubit_map, measure_map
                )
            else:
                counts = self._run_dense(
                    circ, device, active_qubits, qubit_map,
                    measure_map, num_active
                )

            results.append({
                "success": True,
                "shots": self._shots,
                "data": {"counts": counts},
                "header": {"name": circ.name},
            })

        return Result.from_dict({
            "results": results,
            "backend_name": self._backend.name,
            "backend_version": self._backend.backend_version,
            "job_id": self._job_id,
            "success": True,
        })

    def _validate_circuit(self, circ):
        """
        Reject instructions that this simulator cannot correctly execute.

        Measurements must be terminal because this implementation samples
        from the final state and does not implement mid-circuit measurement.
        """
        measurement_seen = False

        for instruction in circ.data:
            gate = instruction.operation

            if gate.name == "barrier":
                continue

            if gate.name == "measure":
                measurement_seen = True
                continue

            if measurement_seen:
                raise NotImplementedError(
                    "Mid-circuit measurements are not supported. "
                    "Measurements must occur after all quantum gates."
                )

            if getattr(gate, "condition", None) is not None:
                raise NotImplementedError(
                    f"Classically conditioned instruction '{gate.name}' "
                    "is not supported."
                )

            if not hasattr(gate, "to_matrix"):
                raise NotImplementedError(
                    f"Unsupported instruction '{gate.name}': "
                    "the instruction does not provide a unitary matrix."
                )

            try:
                matrix = gate.to_matrix()
            except Exception as exc:
                raise NotImplementedError(
                    f"Could not obtain a unitary matrix for '{gate.name}'."
                ) from exc

            expected_dim = 2 ** len(instruction.qubits)

            if matrix.shape != (expected_dim, expected_dim):
                raise ValueError(
                    f"Invalid matrix dimensions for '{gate.name}': "
                    f"expected {(expected_dim, expected_dim)}, "
                    f"received {matrix.shape}."
                )

            if len(instruction.qubits) == 0:
                raise NotImplementedError(
                    f"Zero-qubit instruction '{gate.name}' is not supported."
                )

            if (
                len(instruction.qubits) > 2
                and len(instruction.qubits) > self._backend.dense_threshold
            ):
                raise NotImplementedError(
                    f"Instruction '{gate.name}' has too many qubits."
                )

    def _analyze_circuit(self, circ):
        used = set()
        measure_map = {}

        for instruction in circ.data:
            gate = instruction.operation

            if gate.name == "barrier":
                continue

            q_idxs = [
                circ.find_bit(q).index
                for q in instruction.qubits
            ]

            if gate.name == "measure":
                c_idxs = [
                    circ.find_bit(c).index
                    for c in instruction.clbits
                ]

                for q_idx, c_idx in zip(q_idxs, c_idxs):
                    measure_map[q_idx] = c_idx
                    used.add(q_idx)

                continue

            used.update(q_idxs)

        active_qubits = sorted(used)
        return active_qubits, measure_map

    def _reference_probabilities(self, circ, active_qubits):
        """
        Obtain the reference probability distribution from Qiskit.

        This is exponential in the number of active qubits, so callers
        must enforce a reasonable size limit.
        """
        reference_circuit = circ.remove_final_measurements(inplace=False)
        reference = Statevector.from_instruction(reference_circuit)

        return reference.probabilities(qargs=active_qubits)

    def _compare_probabilities(self, actual, expected, description):
        expected_tensor = torch.as_tensor(
            np.asarray(expected),
            dtype=actual.dtype,
            device=actual.device,
        )

        if not torch.allclose(
            actual,
            expected_tensor,
            atol=1e-5,
            rtol=1e-5,
        ):
            max_error = torch.max(
                torch.abs(actual - expected_tensor)
            ).item()

            raise AssertionError(
                f"{description} disagrees with Qiskit Statevector. "
                f"Maximum absolute probability error: {max_error:.3e}"
            )

    def _run_dense(
        self, circ, device, active_qubits, qubit_map,
        measure_map, num_active
    ):
        if num_active == 0:
            return self._empty_counts(circ.num_clbits)

        state = torch.zeros(
            2 ** num_active,
            dtype=torch.complex64,
            device=device,
        )
        state[0] = 1.0

        # No requires_grad_(True): this backend does not currently
        # implement differentiable parameterized gates.
        for instruction in circ.data:
            gate = instruction.operation

            if gate.name in ("barrier", "measure"):
                continue

            orig_qubits = [
                circ.find_bit(q).index
                for q in instruction.qubits
            ]
            qubits = [qubit_map[q] for q in orig_qubits]

            matrix = torch.tensor(
                gate.to_matrix(),
                dtype=torch.complex64,
                device=device,
            )

            state = self._apply_gate(
                state, matrix, qubits, num_active
            )

        probs = torch.abs(state) ** 2

        if self._backend.validate and num_active <= self._backend.validation_max_qubits:
            reference_probs = self._reference_probabilities(
                circ, active_qubits
            )
            self._compare_probabilities(
                probs,
                reference_probs,
                "Dense simulation",
            )

        samples = self._sample_bits(probs, num_active)

        return self._samples_to_counts(
            samples, active_qubits, measure_map, circ.num_clbits
        )

    def _apply_gate(self, state, matrix, qubits, total_qubits):
        n = total_qubits
        k = len(qubits)

        state = state.view([2] * n)

        # Qiskit qubit 0 is the least significant bit.
        # Tensor axis 0 is the most significant bit.
        # Reverse the listed qubits to match Qiskit's matrix convention.
        gate_axes = [n - 1 - q for q in reversed(qubits)]

        perm = gate_axes + [
            i for i in range(n) if i not in gate_axes
        ]
        inv_perm = [perm.index(i) for i in range(n)]

        state = state.permute(perm).contiguous()
        state = state.reshape(2 ** k, -1)

        state = torch.matmul(matrix, state)

        state = state.reshape([2] * n)
        state = state.permute(inv_perm).contiguous()

        return state.reshape(-1)

    def _sample_bits(self, probs, num_qubits):
        device = probs.device

        if num_qubits <= 24:
            flat_samples = torch.multinomial(
                probs, self._shots, replacement=True
            )

            bits = torch.zeros(
                (self._shots, num_qubits),
                dtype=torch.int8,
                device=device,
            )

            for i in range(num_qubits):
                bits[:, i] = (
                    (flat_samples >> i) & 1
                ).to(torch.int8)

            return bits

        return self._conditional_sample_vectorized(
            probs, num_qubits
        )

    def _conditional_sample_vectorized(self, probs, num_qubits):
        device = probs.device
        n = num_qubits

        probs_nd = probs.view([2] * n)

        marginals = [probs_nd]
        cur = probs_nd

        for _ in range(n - 1):
            cur = cur.sum(dim=-1)
            marginals.append(cur)

        marginals = marginals[::-1]

        bits = torch.zeros(
            (self._shots, n),
            dtype=torch.int8,
            device=device,
        )

        for q in range(n):
            marg = marginals[q]

            if q == 0:
                joint = marg.unsqueeze(0).expand(
                    self._shots, 2
                )
            else:
                idx = [
                    bits[:, i].long()
                    for i in range(q)
                ]
                joint = marg[tuple(idx)]

            p0 = joint[:, 0]
            p1 = joint[:, 1]

            prob0 = p0 / (p0 + p1 + 1e-12)
            bit = torch.bernoulli(1.0 - prob0)

            bits[:, q] = bit.to(torch.int8)

        return bits.flip(1)

    def _samples_to_counts(
        self, bits, active_qubits, measure_map, num_clbits
    ):
        shots = bits.shape[0]
        counts = {}

        active_pos = {
            q: i for i, q in enumerate(active_qubits)
        }

        for s in range(shots):
            clbit_vals = ["0"] * num_clbits

            for orig_q, clbit in measure_map.items():
                if orig_q in active_pos:
                    bit_val = int(
                        bits[s, active_pos[orig_q]].item()
                    )
                else:
                    bit_val = 0

                clbit_vals[clbit] = str(bit_val)

            bitstr = "".join(reversed(clbit_vals))
            counts[bitstr] = counts.get(bitstr, 0) + 1

        return counts

    def _empty_counts(self, num_clbits):
        bitstr = "0" * num_clbits
        return {bitstr: self._shots}

    def _run_mps(
        self, circ, device, active_qubits, qubit_map, measure_map
    ):
        num_active = len(active_qubits)

        mps = MPS(
            num_active,
            device,
            max_bond=self._backend.max_bond,
        )

        for instruction in circ.data:
            gate = instruction.operation

            if gate.name in ("barrier", "measure"):
                continue

            orig_qubits = [
                circ.find_bit(q).index
                for q in instruction.qubits
            ]
            qubits = [qubit_map[q] for q in orig_qubits]

            matrix = torch.tensor(
                gate.to_matrix(),
                dtype=torch.complex64,
                device=device,
            )

            if len(qubits) == 1:
                mps.apply_1q(matrix, qubits[0])
            elif len(qubits) == 2:
                mps.apply_2q(
                    matrix, qubits[0], qubits[1]
                )
            else:
                raise NotImplementedError(
                    "MPS simulation only supports one- and "
                    "two-qubit gates."
                )

        if (
            self._backend.validate
            and num_active <= self._backend.validation_max_qubits
        ):
            mps_state = mps.to_statevector()
            mps_probs = torch.abs(mps_state) ** 2
            mps_probs = mps_probs / (
                torch.sum(mps_probs) + 1e-12
            )

            reference_probs = self._reference_probabilities(
                circ, active_qubits
            )

            self._compare_probabilities(
                mps_probs,
                reference_probs,
                "MPS simulation",
            )

        bits = mps.sample(self._shots)

        return self._samples_to_counts(
            bits, active_qubits, measure_map, circ.num_clbits
        )


class MPS:
    def __init__(self, num_qubits, device, max_bond=64):
        self.n = num_qubits
        self.device = device
        self.max_bond = max_bond

        self.tensors = []

        for _ in range(num_qubits):
            t = torch.zeros(
                1, 2, 1,
                dtype=torch.complex64,
                device=device,
            )
            t[0, 0, 0] = 1.0
            self.tensors.append(t)

        self.perm = list(range(num_qubits))
        self.discarded_weight = 0.0

    _SWAP = None

    @classmethod
    def _swap_matrix(cls, device):
        if cls._SWAP is None or cls._SWAP.device != device:
            cls._SWAP = torch.tensor(
                [
                    [1, 0, 0, 0],
                    [0, 0, 1, 0],
                    [0, 1, 0, 0],
                    [0, 0, 0, 1],
                ],
                dtype=torch.complex64,
                device=device,
            )

        return cls._SWAP

    def _swap_adjacent_sites(self, p):
        swap_gate = self._swap_matrix(self.device)

        self._apply_2q_adjacent(
            swap_gate, p, p + 1
        )

        for q in range(self.n):
            if self.perm[q] == p:
                self.perm[q] = p + 1
            elif self.perm[q] == p + 1:
                self.perm[q] = p

    def apply_1q(self, gate, logical_q):
        p = self.perm[logical_q]
        A = self.tensors[p]

        self.tensors[p] = torch.einsum(
            "ab,lbr->lar", gate, A
        )

    def apply_2q(self, gate, logical_q1, logical_q2):
        p1 = self.perm[logical_q1]
        p2 = self.perm[logical_q2]

        # Move the second logical qubit next to the first.
        while abs(p2 - p1) > 1:
            if p2 > p1:
                self._swap_adjacent_sites(p2 - 1)
            else:
                self._swap_adjacent_sites(p2)

            p1 = self.perm[logical_q1]
            p2 = self.perm[logical_q2]

        # Qiskit's first listed qubit is the least significant
        # gate-matrix index. Reverse local ordering when needed.
        if p1 < p2:
            gate = self._reverse_gate_qubits(gate)
        else:
            p1, p2 = p2, p1

        self._apply_2q_adjacent(gate, p1, p2)

    @staticmethod
    def _reverse_gate_qubits(gate):
        return (
            gate.reshape(2, 2, 2, 2)
            .permute(1, 0, 3, 2)
            .contiguous()
            .reshape(4, 4)
        )

    def _apply_2q_adjacent(self, gate, p1, p2):
        assert p2 == p1 + 1

        A = self.tensors[p1]
        B = self.tensors[p2]

        theta = torch.einsum(
            "lbr,rcs->lbcs", A, B
        )

        # (left bond, right bond, first physical, second physical)
        theta = theta.permute(0, 3, 1, 2).contiguous()

        theta = theta.reshape(
            A.shape[0] * B.shape[2], 4
        )

        theta = torch.matmul(theta, gate.T)

        theta = theta.reshape(
            A.shape[0], B.shape[2], 2, 2
        )

        theta = theta.permute(
            0, 2, 3, 1
        ).contiguous()

        theta = theta.reshape(
            A.shape[0] * 2,
            2 * B.shape[2],
        )

        U, S, Vh = torch.linalg.svd(
            theta,
            full_matrices=False,
        )

        bond_dim = min(len(S), self.max_bond)

        if bond_dim < len(S):
            total_weight = torch.sum(S ** 2)
            discarded = torch.sum(S[bond_dim:] ** 2)

            relative_discarded = (
                discarded / (total_weight + 1e-12)
            )

            self.discarded_weight += (
                relative_discarded.item()
            )

        U = U[:, :bond_dim]
        S = S[:bond_dim].to(U.dtype)
        Vh = Vh[:bond_dim, :]

        self.tensors[p1] = U.reshape(
            A.shape[0], 2, bond_dim
        )

        self.tensors[p2] = (
            torch.diag(S) @ Vh
        ).reshape(
            bond_dim, 2, B.shape[2]
        )

    def to_statevector(self):
        """
        Contract the MPS into a dense statevector.

        Intended only for small-circuit validation. This requires
        exponential memory and should not be used for large systems.
        """
        if self.n == 0:
            return torch.ones(
                1,
                dtype=torch.complex64,
                device=self.device,
            )

        state = self.tensors[0].squeeze(0)

        for tensor in self.tensors[1:]:
            state = torch.tensordot(
                state,
                tensor,
                dims=([-1], [0]),
            )

        state = state.squeeze(-1)

        # Convert physical-site order into logical Qiskit qubit order.
        axes = [
            self.perm[q]
            for q in reversed(range(self.n))
        ]

        state = state.permute(axes).contiguous()

        return state.reshape(-1)

    def sample(self, shots):
        n = self.n
        phys_tensors = self.tensors

        R = [None] * (n + 1)

        R[n] = torch.ones(
            1, 1,
            dtype=torch.complex64,
            device=self.device,
        )

        for i in range(n - 1, -1, -1):
            A = phys_tensors[i]

            acc = torch.zeros(
                A.shape[0], A.shape[0],
                dtype=torch.complex64,
                device=self.device,
            )

            for s in range(2):
                M = A[:, s, :]
                acc = acc + M @ R[i + 1] @ M.conj().T

            R[i] = acc

        bits_phys = torch.zeros(
            (shots, n),
            dtype=torch.int8,
            device=self.device,
        )

        for shot in range(shots):
            L = torch.ones(
                1, 1,
                dtype=torch.complex64,
                device=self.device,
            )

            for i in range(n):
                A = phys_tensors[i]
                weights = []
                mats = []

                for s in range(2):
                    M = A[:, s, :]

                    w = torch.trace(
                        L @ M @ R[i + 1] @ M.conj().T
                    ).real

                    weights.append(torch.clamp(w, min=0.0))
                    mats.append(M)

                w0, w1 = weights
                p0 = w0 / (w0 + w1 + 1e-12)

                bit = int(
                    torch.bernoulli(1.0 - p0).item()
                )

                bits_phys[shot, i] = bit

                M = mats[bit]
                L = M.conj().T @ L @ M

                norm = torch.trace(L).real

                if norm > 1e-12:
                    L = L / norm

        bits_logical = torch.zeros_like(bits_phys)

        for logical_q in range(n):
            phys_pos = self.perm[logical_q]
            bits_logical[:, logical_q] = bits_phys[:, phys_pos]

        return bits_logical


class PyTorchBackend(BackendV2):
    def __init__(
        self,
        num_qubits: int = 5,
        dense_threshold: int = 30,
        max_bond: int = 64,
        validate: bool = False,
        validation_max_qubits: int = 20,
    ):
        super().__init__(name="pytorch_backend")

        if dense_threshold < 0:
            raise ValueError("dense_threshold must be nonnegative.")

        if max_bond < 1:
            raise ValueError("max_bond must be at least 1.")

        self.dense_threshold = dense_threshold
        self.max_bond = max_bond
        self.validate = validate
        self.validation_max_qubits = validation_max_qubits

        self._target = Target(num_qubits=num_qubits)
        self._initialize_target(num_qubits)

    def _initialize_target(self, num_qubits):
        prop = InstructionProperties(
            duration=0,
            error=0,
        )

        for gate in [
            IGate(), XGate(), YGate(), ZGate(),
            HGate(), SGate(), TGate(),
        ]:
            self._target.add_instruction(
                gate,
                {(q,): prop for q in range(num_qubits)},
            )

        for gate in [
            RXGate(0), RYGate(0), RZGate(0)
        ]:
            self._target.add_instruction(
                gate,
                {(q,): prop for q in range(num_qubits)},
            )

        for gate in [
            CXGate(), CZGate(), SwapGate()
        ]:
            self._target.add_instruction(
                gate,
                {
                    (q0, q1): prop
                    for q0 in range(num_qubits)
                    for q1 in range(num_qubits)
                    if q0 != q1
                },
            )

        self._target.add_instruction(
            Measure(),
            {(q,): prop for q in range(num_qubits)},
        )

    @property
    def target(self):
        return self._target

    @property
    def max_circuits(self):
        return None

    @classmethod
    def _default_options(cls):
        return Options(shots=1024)

    def run(self, circuits, **kwargs):
        shots = kwargs.get(
            "shots",
            self.options.shots,
        )

        return PyTorchJob(
            self,
            circuits,
            shots,
        )