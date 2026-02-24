from qiskit.quantum_info import Statevector, SparsePauliOp, Operator
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as Sampler

from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing import Optional, Union
import qc_utils


@dataclass(frozen=True)
class AnsatzState:
    """
    One ansatz state |psi_j>.
    Provide either:
      - statevector (exact classical), OR
      - prep_unitary (unitary that prepares |psi_j> from |0...0>)
    """

    num_qubits: int
    statevector: Optional[Statevector] = None
    prep_unitary: Optional[Union[QuantumCircuit, Operator, SparsePauliOp]] = None

    def __post_init__(self):
        if (self.statevector is None) == (self.prep_unitary is None):
            raise ValueError("Provide exactly one of {statevector, prep_unitary}.")

        if self.statevector is not None:
            if self.statevector.num_qubits != self.num_qubits:
                raise ValueError("Statevector qubit count mismatch.")

        if self.prep_unitary is not None:
            if isinstance(
                self.prep_unitary,
                (QuantumCircuit, Operator, SparsePauliOp),
            ):
                n = self.prep_unitary.num_qubits
            else:
                raise TypeError(
                    "prep_unitary must be either of type [QuantumCircuit, Operator, SparsePauliOp]."
                )

            if n != self.num_qubits:
                raise ValueError("Prep unitary qubit count mismatch.")


class BaseOverlapEstimator(ABC):
    def overlap(
        self,
        psi_a: AnsatzState,
        psi_b: AnsatzState,
        op: Union[Operator, QuantumCircuit, SparsePauliOp],
    ) -> complex:
        """Return <psi_b| U |psi_a>."""
        ...


class StatevectorOverlapEstimator(BaseOverlapEstimator):
    def overlap(
        self,
        psi_a: AnsatzState,
        psi_b: AnsatzState,
        op: Union[Operator, QuantumCircuit, SparsePauliOp],
    ) -> complex:
        if psi_a.statevector is None or psi_b.statevector is None:
            raise ValueError(
                "StatevectorOverlapEstimator requires statevector ansatz states."
            )

        # Apply U to |psi_a>
        if isinstance(op, SparsePauliOp):
            evolved = psi_a.statevector.evolve(op)
        elif isinstance(op, QuantumCircuit):
            evolved = psi_a.statevector.evolve(Operator(op))
        elif isinstance(op, Operator):
            evolved = psi_a.statevector.evolve(op)
        else:
            raise TypeError(f"Unsupported U type: {type(op)}")

        return psi_b.statevector.inner(evolved)


class HadamardTestStatevectorOverlapEstimator(BaseOverlapEstimator):
    """
    Hadamard test on ancilla + system, but simulated with Statevector (no shots).
    Requirements:
      - psi_a, psi_b must be provided as prep_unitary (unitaries from |0>).
      - U must be unitary (Operator/QuantumCircuit/SparsePauliOp representing unitary).
    """

    def overlap(
        self,
        psi_a: AnsatzState,
        psi_b: AnsatzState,
        op: Union[Operator, QuantumCircuit, SparsePauliOp],
    ) -> complex:
        if psi_a.prep_unitary is None or psi_b.prep_unitary is None:
            raise ValueError(
                "HadamardTestStatevectorEstimator requires prep_unitary ansatz states."
            )

        n = psi_a.num_qubits
        if psi_b.num_qubits != n:
            raise ValueError("psi_a and psi_b must have same num_qubits.")

        Ua = Operator(psi_a.prep_unitary)
        Ub = Operator(psi_b.prep_unitary)
        Uop = self._as_operator(op)

        # Target overlap: <psi_b|U|psi_a> = <0| Ub_dg U Ua |0>
        V = Ub.adjoint() @ Uop @ Ua

        # Hadamard test gives:
        #   Re(<0|V|0>) = P(0) - P(1) with H—cV—H on ancilla
        #   Im(<0|V|0>) = P(0) - P(1) with H—S_dg—cV—H on ancilla
        re = self._hadamard_expectation(V, n, imag=False)
        im = self._hadamard_expectation(V, n, imag=True)
        return re + 1j * im

    def _as_operator(
        self, op: Union[Operator, QuantumCircuit, SparsePauliOp]
    ) -> Operator:
        if isinstance(op, Operator):
            return op
        if isinstance(op, QuantumCircuit):
            return Operator(op)
        if isinstance(op, SparsePauliOp):
            return Operator(op)
        raise TypeError(f"Unsupported U type: {type(op)}")

    @staticmethod
    def _hadamard_expectation(V: Operator, n_sys: int, imag: bool) -> float:
        qc = QuantumCircuit(1 + n_sys)
        # ancilla=0, system=1..n_sys

        qc.h(0)
        if imag:
            qc.sdg(0)

        cV = qc_utils.make_control_gate(V)
        qc.append(cV, [0] + list(range(1, 1 + n_sys)))

        qc.h(0)

        sv = Statevector.from_instruction(qc)
        pd = sv.probabilities_dict()
        p0 = sum(
            v for bit, v in pd.items() if bit[-1] == "0"
        )  # last char is qubit-0 (little endian)
        p1 = sum(v for bit, v in pd.items() if bit[-1] == "1")
        return float(p0 - p1)


class HadamardTestSamplerOverlapEstimator(BaseOverlapEstimator):
    """
    Shot-based Hadamard test using qiskit.primitives.Sampler.

    Computes <psi_b| U |psi_a> where psi_a, psi_b are given by prep circuits:
      |psi_a> = Ua |0>, |psi_b> = Ub |0>
    Target:
      <psi_b|U|psi_a> = <0| Ub_dg U Ua |0> = <0| V |0>

    Real part from: H - cV - H, measure ancilla Z
    Imag part from: H - S_dg - cV - H, measure ancilla Z
    """

    def __init__(
        self,
        num_shots: int = 1000,
        sampler: Optional[Sampler] = None,
        backend=AerSimulator(),
        transpile_kwargs: Optional[dict] = None,
    ):
        self.num_shots = int(num_shots)
        self.sampler = sampler or Sampler()
        self.backend = backend
        self.transpile_kwargs = transpile_kwargs or {}

    def overlap(
        self,
        psi_a: AnsatzState,
        psi_b: AnsatzState,
        op: Union[Operator, QuantumCircuit, SparsePauliOp],
    ) -> complex:
        if psi_a.prep_unitary is None or psi_b.prep_unitary is None:
            raise ValueError(
                "HadamardTestSamplerEstimator requires prep_unitary ansatz states."
            )

        n = psi_a.num_qubits
        if psi_b.num_qubits != n:
            raise ValueError("psi_a and psi_b must have same num_qubits.")

        Ua = psi_a.prep_unitary
        Ub = psi_b.prep_unitary
        Uop = Operator(op)
        # V = Ub_dg U Ua so that <psi_b|U|psi_a> = <0|V|0>
        V = Ub.adjoint() @ Uop @ Ua

        re = self._estimate_hadamard_expectation(V, n_sys=n, imag=False)
        im = self._estimate_hadamard_expectation(V, n_sys=n, imag=True)
        return re + 1j * im

    def _transpile(self, qc):
        pm = generate_preset_pass_manager(backend=self.backend, **self.transpile_kwargs)
        return pm.run(qc)

    def _run_circuit(self, qc_transpiled):
        sampler = Sampler()
        result = sampler.run([qc_transpiled], shots=self.num_shots).result()
        return result

    def _estimate_hadamard_expectation(
        self, V: Operator, n_sys: int, imag: bool
    ) -> float:
        """
        Returns estimate of Re(<0|V|0>) if imag=False, else Im(<0|V|0>)
        by estimating <Z_ancilla>.
        """
        qc = QuantumCircuit(
            1 + n_sys, 1
        )  # ancilla + system, 1 classical bit for ancilla

        qc.h(0)
        if imag:
            qc.sdg(0)

        cV = qc_utils.make_control_gate(V)
        qc.append(cV, list(range(n_sys + 1)))

        qc.h(0)
        qc.measure(0, 0)

        qc_transpiled = self._transpile(qc)
        result = self._run_circuit(qc_transpiled)
        counts = result[0].data.c.get_counts()
        value = (counts.get("0", 0) - counts.get("1", 0)) / self.num_shots

        return value
