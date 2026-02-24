import numpy as np
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional, Sequence, Iterable, Any
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import Parameter
from estimators import ExpValProvider, EstimatorProvider


class BaseiVQAGF(ABC):
    """ """

    def __init__(
        self,
        C_op: SparsePauliOp,
        B_op: Optional[SparsePauliOp],
        Choi_op: SparsePauliOp,
        circ_obj: QuantumCircuit,
        circ_cons: QuantumCircuit,
        expval_provider: ExpValProvider = EstimatorProvider(),
    ):
        self.C_op = C_op
        self.B_op = B_op
        self.Choi_op = Choi_op

        self.circ_obj = circ_obj
        self.circ_cons = circ_cons
        self.circ_joint = self._joint_circuit(circ_obj, circ_cons)

        self.params_obj = list(circ_obj.parameters)
        self.params_cons = list(circ_cons.parameters)
        self.params_joint = list(self.circ_joint.parameters)

        self.np1 = len(self.params_obj)
        self.np2 = len(self.params_cons)
        self.npj = len(self.params_joint)

        self.expval_provider = expval_provider

    def _joint_circuit(
        self, circ_obj: QuantumCircuit, circ_cons: QuantumCircuit
    ) -> QuantumCircuit:
        q1 = circ_obj.num_qubits
        q2 = circ_cons.num_qubits
        qc = QuantumCircuit(q1 + q2)
        qc.compose(circ_obj, qubits=list(range(q1)), inplace=True)
        qc.compose(circ_cons, qubits=list(range(q1, q1 + q2)), inplace=True)
        return qc

    def expval(self, *args, **kwargs):
        return self.expval_provider.calculate(*args, **kwargs)

    def param_shift_grad(
        self,
        circ: QuantumCircuit,
        op: SparsePauliOp,
        theta_full: Sequence[float],
        active_idx: Optional[Iterable[int]] = None,
        **run_options,
    ) -> np.ndarray:

        if active_idx is None:
            active_idx = range(len(theta_full))

        active_idx_list = list(active_idx)
        grad = np.zeros(len(active_idx_list))
        shift = np.pi / 2

        theta_full = np.asarray(theta_full, dtype=float)

        shifted_params = []
        for idx in active_idx_list:
            tp = theta_full.copy()
            tm = theta_full.copy()
            tp[idx] += shift
            tm[idx] -= shift
            shifted_params.extend([tp, tm])

        evs = self.expval(
            circuits=[circ] * len(shifted_params),
            observables=[op] * len(shifted_params),
            parameter_values=shifted_params,
            **run_options,
        )

        for i in range(len(active_idx_list)):
            grad[i] = 0.5 * (evs[2 * i] - evs[2 * i + 1])
        return grad

    @abstractmethod
    def compute_inner_gradients_vals(
        self,
        theta1: np.ndarray,
        lam: float,
        theta2: np.ndarray,
        mu: float,
        **run_options,
    ) -> Tuple[Dict, Dict]:
        """
        Calculate gradients w.r.t theta1 and lam.
        cache expec_C and dC_dtheta1.

        """
        pass

    @abstractmethod
    def compute_outer_gradients_vals(
        self,
        theta1: np.ndarray,
        lam: float,
        theta2: np.ndarray,
        mu: float,
        **run_options,
    ) -> Dict:
        """Calculate gradients w.r.t theta2 and mu."""
        pass

    def run(
        self,
        eta_mu: float = 0.05,
        eta_theta2: float = 0.05,
        epsilon: float = 0.01,
        outer_steps: int = 50,
        inner_max_steps: int = 20,
        eta_theta1: float = 0.05,
        eta_lam: float = 0.05,
        init_theta1: Optional[np.ndarray] = None,
        init_lam: float = 1.0,
        init_theta2: Optional[np.ndarray] = None,
        init_mu: float = 0.0,
        **run_options,
    ) -> Dict:
        theta1 = init_theta1 if init_theta1 is not None else np.random.randn(self.np1)
        theta2 = init_theta2 if init_theta2 is not None else np.random.randn(self.np2)
        lam = max(init_lam, 1e-12)
        mu = max(init_mu, 1e-12)

        history = []
        for k in range(outer_steps):
            # Inner maximization (updates theta1 and lam)
            theta1, lam, last_cache = self._inner_max(
                theta1=theta1,
                lam=lam,
                theta2=theta2,
                mu=mu,
                steps=inner_max_steps,
                eta_theta1=eta_theta1,
                eta_lam=eta_lam,
                epsilon=epsilon,
                **run_options,
            )

            # Outer gradients (updates theta2 and mu)
            outer_grads = self.compute_outer_gradients_vals(
                theta1, lam, theta2, mu, **run_options
            )

            # Update mu and theta2 (Descent)
            mu -= eta_mu * outer_grads.get("dG_dmu", 0)
            mu = max(0, mu)
            if self.np2 > 0:
                theta2 -= eta_theta2 * outer_grads.get("dG_dtheta2", 0)

            # Getting full gradient
            joint_params = np.concatenate([theta1, theta2])

            expec_C = last_cache.get("expec_C")
            dC_dtheta1 = last_cache.get("dC_dtheta1")

            exp_B, exp_Choi = self.expval(
                circuits=[self.circ_cons, self.circ_joint],
                observables=[self.B_op, self.Choi_op],
                parameter_values=[theta2, joint_params],
            )

            dChoi_dtheta1 = self.param_shift_grad(
                circ=self.circ_joint,
                op=self.Choi_op,
                theta_full=joint_params,
                active_idx=range(self.np1),
            )

            dG_dtheta_1 = lam * dC_dtheta1 - lam * mu * dChoi_dtheta1
            dG_dlam = expec_C - mu * exp_Choi

            dB_dtheta2 = self.param_shift_grad(
                circ=self.circ_cons, op=self.B_op, theta_full=theta2
            )

            dChoi_dtheta2 = self.param_shift_grad(
                circ=self.circ_joint,
                op=self.Choi_op,
                theta_full=joint_params,
                active_idx=range(self.np2, self.npj),
            )

            dG_dtheta_2 = mu * dB_dtheta2 - lam * mu * dChoi_dtheta2
            dG_dmu = exp_B - lam * exp_Choi

            full_grad = np.concatenate(
                [
                    dG_dtheta_1,
                    dG_dlam,
                    dG_dtheta_2,
                    dG_dmu,
                ]
            )

            grad_norm = np.linalg.norm(full_grad)
            G = lam * expec_C + mu * exp_B - lam * mu * exp_Choi

            print(f"{'-'*10} {k = } {'-'*10}")
            print(f"{lam = } {mu = }")
            print(f"{G = }")
            print(f"{grad_norm = }")

            vals = {
                "k": k,
                "theta1": theta1.copy(),
                "lam": lam,
                "theta2": theta2.copy(),
                "mu": mu,
                "G": G,
                "grad_norm": grad_norm,
            }

            history.append(vals)

            if grad_norm <= epsilon:
                break

        return {"vals": vals, "history": history}

    def _inner_max(
        self,
        theta1: Sequence[float],
        lam: float,
        theta2: Sequence[float],
        mu: float,
        steps: int,
        eta_theta1: float,
        eta_lam: float,
        epsilon: float,
        **run_options,
    ):

        for _ in range(steps):
            last_grad_vals, last_cache = self.compute_inner_gradients_vals(
                theta1, lam, theta2, mu, **run_options
            )
            dG_dtheta1 = last_grad_vals.get("dG_dtheta1")
            dG_dlam = last_grad_vals.get("dG_dlam")

            grad_vec = np.concatenate([dG_dtheta1, dG_dlam])
            if np.linalg.norm(grad_vec) <= epsilon:
                break

            theta1 += eta_theta1 * dG_dtheta1
            lam += eta_lam * dG_dlam
            lam = max(0, lam)
        return theta1, lam, last_cache


# --- Concrete Algorithm Implementations ---


class StandardiVQAGF(BaseiVQAGF):
    """Full implementation of iVQAGF with optimized targeted gradients."""

    def compute_inner_gradients_vals(
        self, theta1, lam, theta2, mu, **run_options
    ) -> Tuple[Dict, Dict]:
        joint_params = np.concatenate([theta1.flatten(), theta2.flatten()])

        # Gradient w.r.t theta1
        dC_dtheta1 = self.param_shift_grad(
            self.circ_obj, self.C_op, theta1, **run_options
        )
        dChoi_dtheta1 = self.param_shift_grad(
            self.circ_joint,
            self.Choi_op,
            joint_params,
            active_idx=range(self.np1),
            **run_options,
        )
        dG_dtheta1 = lam * dC_dtheta1 - lam * mu * dChoi_dtheta1

        # Gradient w.r.t lam
        expec_C, expec_Choi = self.expval(
            circuits=[self.circ_obj, self.circ_joint],
            observables=[self.C_op, self.Choi_op],
            parameter_values=[theta1, joint_params],
            **run_options,
        )
        expec_C = np.array(expec_C)
        expec_Choi = np.array(expec_Choi)

        dG_dlam = expec_C - mu * expec_Choi

        grad_vals = {"dG_dtheta1": dG_dtheta1, "dG_dlam": dG_dlam}
        cache = {"expec_C": expec_C, "dC_dtheta1": dC_dtheta1}

        return grad_vals, cache

    def compute_outer_gradients_vals(
        self, theta1, lam, theta2, mu, **run_options
    ) -> Dict:
        joint_params = np.concatenate([theta1.flatten(), theta2.flatten()])

        # Gradient w.r.t theta2
        dB_dtheta2 = self.param_shift_grad(
            self.circ_cons, self.B_op, theta2, **run_options
        )
        dChoi_dtheta2 = self.param_shift_grad(
            self.circ_joint,
            self.Choi_op,
            joint_params,
            active_idx=range(self.np2, self.npj),
            **run_options,
        )
        dG_dtheta2 = mu * dB_dtheta2 - lam * mu * dChoi_dtheta2

        # Gradient w.r.t mu
        expec_B, expec_Choi = self.expval(
            circuits=[self.circ_cons, self.circ_joint],
            observables=[self.B_op, self.Choi_op],
            parameter_values=[theta2, joint_params],
            **run_options,
        )
        expec_B = np.array(expec_B)
        expec_Choi = np.array(expec_Choi)

        dG_dmu = expec_B - lam * expec_Choi

        grad_vals = {"dG_dtheta2": dG_dtheta2, "dG_dmu": dG_dmu}

        return grad_vals


class MaxCutiVQAGF(StandardiVQAGF):
    """
    lam = C_op.shape[0]
    B_op = Identity. hence expec_B = 1
    """

    def compute_inner_gradients_vals(
        self, theta1, lam, theta2, mu, **run_options
    ) -> Tuple[Dict, Dict]:

        joint_params = np.concatenate([theta1.flatten(), theta2.flatten()])

        # Gradient w.r.t theta1
        dC_dtheta1 = self.param_shift_grad(
            circ=self.circ_obj, op=self.C_op, theta_full=theta1, **run_options
        )

        dChoi_dtheta1 = self.param_shift_grad(
            self.circ_joint,
            self.Choi_op,
            joint_params,
            active_idx=range(self.np1),
            **run_options,
        )

        dG_dtheta1 = lam * dC_dtheta1 - lam * mu * dChoi_dtheta1

        # Gradient w.r.t lam
        expec_C = self.expval(
            circuits=[self.circ_obj],
            observables=[self.C_op],
            parameter_values=[theta1],
            **run_options,
        )
        expec_C = np.array(expec_C)

        dG_dlam = np.array([0])

        grad_vals = {"dG_dtheta1": dG_dtheta1, "dG_dlam": dG_dlam}
        cache = {"expec_C": expec_C, "dC_dtheta1": dC_dtheta1}

        return grad_vals, cache

    def compute_outer_gradients_vals(
        self, theta1, lam, theta2, mu, **run_options
    ) -> Dict:
        joint_params = np.concatenate([theta1.flatten(), theta2.flatten()])

        # Gradient w.r.t theta2
        dB_dtheta2 = np.zeros_like(theta2)  # Because B = Identity matrix, <B> = 1
        dChoi_dtheta2 = self.param_shift_grad(
            self.circ_joint,
            self.Choi_op,
            joint_params,
            active_idx=range(self.np2, self.npj),
            **run_options,
        )
        dG_dtheta2 = mu * dB_dtheta2 - lam * mu * dChoi_dtheta2

        # Gradient w.r.t mu
        expec_B = np.array([1])
        expec_Choi = self.expval(
            circuits=[self.circ_joint],
            observables=[self.Choi_op],
            parameter_values=[joint_params],
            **run_options,
        )
        expec_Choi = np.array(expec_Choi)

        dG_dmu = expec_B - lam * expec_Choi

        grad_vals = {"dG_dtheta2": dG_dtheta2, "dG_dmu": dG_dmu}
        # cache = {"expec_B": expec_B, "dB_dtheta2": dB_dtheta2}

        return grad_vals
