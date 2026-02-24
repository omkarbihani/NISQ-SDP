from abc import ABC, abstractmethod
from typing import List, Sequence, Optional
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import EstimatorV2


class ExpValProvider(ABC):
    """Abstract base class for expectation value calculation methods."""

    @abstractmethod
    def calculate(
        self,
        circuits: List[QuantumCircuit],
        observables: List[SparsePauliOp],
        parameter_values: List[Sequence[float]],
        **run_options
    ) -> List[float]:
        pass


class EstimatorProvider(ExpValProvider):
    """Expectation value using EstimatorV2 from qiskit_aer primitive ."""

    def __init__(self):
        self.estimator = EstimatorV2()

    def calculate(
        self, circuits, observables, parameter_values, **run_options
    ) -> List[float]:
        pubs = []
        for qc, op, params in zip(circuits, observables, parameter_values):
            pubs.append((qc, op, params))

        result = self.estimator.run(pubs=pubs, **run_options).result()

        return [r.data.evs for r in result]
