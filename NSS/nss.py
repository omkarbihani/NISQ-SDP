import numpy as np
from typing import Sequence, List, Tuple
from qiskit.quantum_info import SparsePauliOp

from overlaps import AnsatzState, BaseOverlapEstimator


import cvxpy as cvx


class NSS:
    def __init__(
        self,
        C: SparsePauliOp,
        As: Sequence[SparsePauliOp],
        b: Sequence[float],
        ansatz: Sequence[AnsatzState],
        overlap_estimator: BaseOverlapEstimator,
    ):
        if len(As) != len(b):
            raise ValueError("As and b must have same length.")
        if len(ansatz) == 0:
            raise ValueError("Empty ansatz set.")
        self.C = C
        self.As = list(As)
        self.b = np.asarray(b, dtype=float)
        self.ansatz = list(ansatz)
        self.est = overlap_estimator
        self.M = len(ansatz)

        n0 = ansatz[0].num_qubits
        if any(st.num_qubits != n0 for st in ansatz):
            raise ValueError("All ansatz states must have same num_qubits.")
        if C.num_qubits != n0 or any(A.num_qubits != n0 for A in As):
            raise ValueError("Operator qubit count mismatch.")

    @staticmethod
    def _lcu_terms(op: SparsePauliOp) -> List[Tuple[complex, SparsePauliOp]]:
        """
        Expand SparsePauliOp into (coeff, single-PauliOp) terms.
        Each term is itself a SparsePauliOp with one Pauli string.
        """
        terms: List[Tuple[complex, SparsePauliOp]] = []
        for pauli, coeff in zip(op.paulis, op.coeffs):
            terms.append((complex(coeff), SparsePauliOp(pauli, coeffs=[1.0])))
        return terms

    def build_overlap_matrix(self, op: SparsePauliOp) -> np.ndarray:
        """
        Generic LCU accumulation:
          D_ab = sum_k s_k <psi_b|U_k|psi_a>
        """
        M = self.M
        out = np.zeros((M, M), dtype=np.complex128)
        terms = self._lcu_terms(op)

        for a, psi_a in enumerate(self.ansatz):
            for b, psi_b in enumerate(self.ansatz):
                val = 0.0 + 0.0j
                for coeff, Uk in terms:
                    val += coeff * self.est.overlap(psi_a=psi_a, psi_b=psi_b, op=Uk)
                out[a, b] = val
        return out

    def build_D_and_Es(self) -> Tuple[np.ndarray, List[np.ndarray]]:
        D = self.build_overlap_matrix(self.C)
        Es = [self.build_overlap_matrix(Ai) for Ai in self.As]
        return D, Es

    def solve_reduced_sdp(
        self, D: np.ndarray, Es: Sequence[np.ndarray]
    ) -> Tuple[np.ndarray, float]:
        """
        Solve:
            min   Tr(D beta)
            s.t.  Tr(E_i beta) = b_i,  beta >= 0 (Hermitian PSD)
        """
        M = self.M
        beta = cvx.Variable((M, M), complex=True, hermitian=True)

        constraints = [beta >> 0]
        for i, Ei in enumerate(Es):
            constraints.append(cvx.trace(Ei @ beta) == self.b[i])

        obj = cvx.Minimize(cvx.real(cvx.trace(D @ beta)))

        prob = cvx.Problem(obj, constraints)
        prob.solve(solver=cvx.SCS, verbose=True)

        if beta.value is None:
            raise RuntimeError(
                "SDP did not solve (beta is None). Try another solver or check feasibility."
            )

        return beta.value, float(prob.value)

    def run(self) -> Tuple[np.ndarray, float, np.ndarray, List[np.ndarray]]:
        D, Es = self.build_D_and_Es()
        beta_opt, obj_val = self.solve_reduced_sdp(D, Es)
        return beta_opt, obj_val, D, Es
