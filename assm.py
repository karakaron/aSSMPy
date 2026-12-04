"""
Copyright (c) 2026, ETH Zurich.
"""


import numpy as np
from scipy.io import loadmat, savemat
import scipy.linalg as linalg
import warnings
from sklearn.linear_model import Ridge, RidgeCV
import time
from critical_manifold import CriticalManifold
from assm_utils import *


# Layout of the .mat files: (attribute, key in the file, kind) for each stored quantity; see assm_utils.load_fields for
# the kinds. The critical manifold has its own file, described in critical_manifold.py.
_ASSM_FIELDS = (
    ("V", "V", "matrix"),
    ("M", "M", "matrix"),
    ("R", "R", "matrix"),
    ("mfd_exps", "mfdExps", "matrix"),
    ("rom_exps", "romExps", "matrix"),
    ("drop", "drop", "int"),
    ("n_delays", "n_delays", "int"),
    ("delay", "delay", "int"),
    ("static_state_scaling", "staticStateScaling", "vector"),
    ("reduced_state_scaling", "reducedStateScaling", "vector"),
    ("anchor_param_scaling", "anchorParamScaling", "vector"),
    ("assm_param", "assmParam", ("steady_state", "static_input")),
    ("dt", "dt", "float"),
)
_CONTROL_CALIBRATION_FIELDS = (
    ("B", "B", "matrix"),
    ("calibration_exps", "calibrationExps", "matrix"),
    ("input_deviation_scaling", "fastInputScaling", "vector"),
)


class aSSM:
    """
    Main aSSM class.

    Handles learning the critical manifold,
    aSSM parametrization, reduced dynamics, and control calibration.
    These can be saved as or loaded from .mat files.

    The aSSM parametrization, the reduced dynamics and the control calibration are stored in this object. The
    critical manifold is a CriticalManifold object of its own (attribute critical_mfd), which the methods
    learn_critical_mfd, steady_state, static_input, save_critical_mfd and load_critical_mfd pass their arguments to.

    Array conventions:
        A batch of trajectories has shape (N, n, T): N trajectories, n coordinates, T time samples.
        A single trajectory has shape (n, T).
        A set of points (steady states or static inputs) has shape (N, n), one row per point;
        when the points belong to a batch of trajectories, row i belongs to trajectory i.
        A single point has shape (n,).
        Sampling times have shape (N, T) for a batch and (T,) for a single trajectory.
    """
    def __init__(self):
        """Initialize an aSSM instance with placeholders.

        Args:
            None

        Returns:
            None
        """
        self.ssm_dim = None
        self.V = None
        self.M = None
        self.R = None
        self.mfd_exps = None
        self.rom_exps = None
        self.delay = None
        self.drop = None
        self.n_delays = None
        self.reduced_state_scaling = None
        self.static_state_scaling = None
        self.anchor_param_scaling = None
        self.dt = None
        self.assm_param = "steady_state"    # "steady_state" or "static_input"

        self.critical_mfd = CriticalManifold()

        self.calibration_exps = None
        self.B = None
        self.input_deviation_scaling = None

        self.verbose = 1

    def _get_anchor_parameters(self, static_inputs=None, steady_states=None):
        if self.assm_param == "static_input":
            if static_inputs is None:
                raise ValueError('Provide static_inputs or set assm_param to "steady_state"')
            return static_inputs
        elif self.assm_param == "steady_state":
            if steady_states is None:
                raise ValueError('Provide steady_states or set assm_param to "static_input"')
            return steady_states
        else:
            raise ValueError('assm_param must be "static_input" or "steady_state"')

    def load_assm(self, fit_file, static_state_scaling=None):
        """Load saved aSSM fit parameters from a .mat file into this model.

        Args:
            fit_file: Path to a .mat file containing aSSM fit.
            static_state_scaling: Optional override for static-state scaling (for backward compatibility).

        Returns:
            None
        """
        fit_data = loadmat(fit_file)
        load_fields(self, fit_data, _ASSM_FIELDS,
                    optional=("staticStateScaling", "reducedStateScaling", "anchorParamScaling", "assmParam"))
        self.ssm_dim = self.V.shape[1]

        if static_state_scaling is not None:
            self.static_state_scaling = static_state_scaling
        elif "staticStateScaling" not in fit_data:
            self.static_state_scaling = 0.1
            warnings.warn("No static state scaling specified. Defaulting to 0.1.")

    def load_critical_mfd(self, critical_mfd_file):
        """Load a saved critical manifold from a .mat file into this model.

        Args:
            critical_mfd_file: Path to a .mat file containing a critical manifold fit.

        Returns:
            None
        """
        self.critical_mfd.load(critical_mfd_file)

    def load_control_calibration(self, control_calibration_file):
        """Load a saved control calibration from a .mat file into this model.

        Args:
            control_calibration_file: Path to a .mat file containing a control calibration fit.

        Returns:
            None
        """
        load_fields(self, loadmat(control_calibration_file), _CONTROL_CALIBRATION_FIELDS)

    def save_assm(self, filename):
        """Save the current aSSM fit parameters to a .mat file.

        Args:
            filename: Path where the aSSM fit should be saved.

        Returns:
            None
        """
        savemat(filename, collect_fields(self, _ASSM_FIELDS))

    def save_critical_mfd(self, filename):
        """Save the current critical manifold fit to a .mat file.

        Args:
            filename: Path where the critical manifold fit should be saved.

        Returns:
            None
        """
        self.critical_mfd.save(filename)

    def save_control_calibration(self, filename):
        """Save the current control calibration to a .mat file.

        Args:
            filename: Path where the control calibration should be saved.

        Returns:
            None
        """
        savemat(filename, collect_fields(self, _CONTROL_CALIBRATION_FIELDS))

    def delay_embed(self, trajectory, n_delays=None, delay=None, drop=None):
        """Stack a trajectory with delayed copies of itself.

        Args:
            trajectory: Trajectory, shape (n, T).
            n_delays: Number of delayed copies. Defaults to the value stored in the model.
            delay: Length of the delay (in time steps). Defaults to the value stored in the model.
            drop: Number of initial time steps to drop; at least n_delays * delay, so that every delayed sample
                exists. Defaults to the value stored in the model.

        Returns:
            Delay-embedded trajectory, shape (n * (n_delays + 1), T - drop).
        """
        if n_delays is None:
            n_delays = self.n_delays
        if delay is None:
            delay = self.delay
        if drop is None:
            drop = self.drop
        if n_delays is None or delay is None or drop is None:
            raise ValueError("n_delays, delay and drop must be provided, either for the object or in the function call")
        if drop < n_delays * delay:
            raise ValueError("drop must be at least n_delays * delay, so that every delayed sample exists "
                             "(got drop={0}, n_delays={1}, delay={2})".format(drop, n_delays, delay))
        return np.concatenate(
            [trajectory[:, drop:]] + [trajectory[:, drop - i * delay: -i * delay] for i in range(1, n_delays + 1)],
            axis=0)

    def encode(self, trajectory, embed=False, n_delays=None, delay=None, drop=None):
        if embed:
            trajectory = self.delay_embed(trajectory, n_delays=n_delays, delay=delay, drop=drop)
        return linalg.pinv(self.V) @ trajectory

    def decode(self, trajectory, anchor_param):
        if anchor_param is None:
            warnings.warn("Warning: no anchor parameter has been provided. Defaulting to zero.")
            anchor_param = np.zeros_like(self.anchor_param_scaling)

        return self.M @ monomial_eval(np.concatenate([trajectory,
                                                           np.repeat(anchor_param[:, None],
                                                               trajectory.shape[1], axis=1)], axis=0), self.mfd_exps)

    def preprocess_trajectories(self, trajectories, n_delays, delay, drop, shift=None):
        """Center, delay-embed and flatten a batch of trajectories.

        Args:
            trajectories: Observed trajectories, shape (N, n, T).
            n_delays: Number of delay embeddings to use.
            delay: Length of the delay (in time steps).
            drop: Number of initial time steps to drop.
            shift: Points subtracted from the trajectories, shape (N, n). If None, the estimated steady states are used.

        Returns:
            Y: Centered, delay-embedded trajectories stacked along time, shape (n * (n_delays + 1), N * (T - drop)).
            steady_states: Steady states estimated as the last sample of each trajectory, shape (N, n).
        """
        # extract steady states
        steady_states = trajectories[:, :, -1].copy()

        # center trajectories
        if shift is None:
            trajectories = trajectories.copy() - steady_states[:, :, None]
        else:
            trajectories = trajectories.copy() - shift[:, :, None]

        # delay embed trajectories
        embedded_trajectories = np.stack(
            [self.delay_embed(trajectory, n_delays=n_delays, delay=delay, drop=drop) for trajectory in trajectories],
            axis=0)

        Y = self._flatten_trajectory_indices(embedded_trajectories)

        return Y, steady_states

    def learn_assm(self, trajectories, ssm_dim, ssm_poly_order, ssm_static_poly_order,
                   ssm_ridgeprm = 1e-3, n_delays=None, delay=None, drop=None, static_inputs=None,
                   regression_mode="pinv", steady_states=None, scaling_mode="max"):
        """Learn the parametrisation of the aSSM in the delay-embedded observable space.

        Args:
            trajectories: Observed trajectories, shape (N, n, T).
            ssm_dim: Dimension of the reduced state space.
            ssm_poly_order: Polynomial order for the SSM parametrization w.r.t the reduced coordinates.
            ssm_static_poly_order: Polynomial order for the SSM parametrization w.r.t the anchor parameters (steady states or static inputs).
            ssm_ridgeprm: Regularization weight for ridge regression.
            n_delays: Number of delay embeddings to use.
            delay: Length of the delay (in time steps).
            drop: Number of initial time steps to drop.
            static_inputs: Static input of each trajectory, shape (N, n_u). Used when assm_param is "static_input".
            regression_mode: "linsolve", "pinv", "iterative", or "cv".
            steady_states: Steady state of each trajectory, shape (N, n), used for centering and, when assm_param is "steady_state", as anchor parameters. If None, steady states are estimated as the last point of each trajectory.
            scaling_mode: Scaling mode for reduced coordinates, "max" (reduced coordinates scaled to [-1, 1]^d) or "mean" (each component has mean 1 over time in the training data).

        Returns:
            None
        """
        length = trajectories.shape[2]
        t0 = time.time()

        self.ssm_dim = ssm_dim
        if drop is None:
            drop = self.drop
        else:
            self.drop = drop
        if n_delays is None:
            n_delays = self.n_delays
        else:
            self.n_delays = n_delays
        if delay is None:
            delay = self.delay
        else:
            self.delay = delay

        if steady_states is None:
            Y, steady_states = self.preprocess_trajectories(trajectories, n_delays, delay, drop)
        else:   # steady_states can also be explicitly provided
            Y, _ = self.preprocess_trajectories(trajectories, n_delays, delay, drop, shift=steady_states)

        anchor_parameters = self._get_anchor_parameters(static_inputs=static_inputs, steady_states=steady_states)
        n_ss = anchor_parameters.shape[1]
        anchor_parameters_broadcast = np.repeat(anchor_parameters[:, :, None], length-drop, axis=2)

        # fit parametric SSM
        u, s, v = np.linalg.svd(Y, full_matrices=False)
        if scaling_mode == "max":   # reduced coordinates scaled to [-1, 1]^d
            scaling = np.max(np.abs(v), axis=1)[None, :ssm_dim]
        elif scaling_mode == "mean":    # mean (over time) of each component close to 1
            scaling = np.mean(np.abs(v), axis=1)[None, :ssm_dim]
        else:
            raise ValueError("scaling_mode must be \"max\" or \"mean\"")

        self.V = scaling * u[:, :ssm_dim] @ np.diag(s[:ssm_dim])
        reduced_Y = linalg.pinv(self.V) @ Y
        print("reduced shape:", reduced_Y.shape)
        print("steady state shape:", anchor_parameters_broadcast.shape)
        self.mfd_exps = monomial_exponents(ssm_dim, n_ss, ssm_poly_order, ssm_static_poly_order)
        anchor_parameters_flat = self._flatten_trajectory_indices(anchor_parameters_broadcast)
        X = monomial_eval(np.concatenate((reduced_Y, anchor_parameters_flat), axis=0), self.mfd_exps)

        alphas_range = [ssm_ridgeprm * 2 ** n for n in range(-4, 5)]
        self.M = self._fit_ridge_model(X, Y, regression_mode, ssm_ridgeprm, alphas_range=alphas_range, cv_folds=3)
        if self.verbose >= 1:
            print("Learned aSSM in {0} seconds.".format(round(time.time() - t0, 2)))

    def learn_rom(self, trajectories, times, dyn_poly_order=2, dyn_static_poly_order=1, dyn_ridgeprm=5e-2,
                  static_inputs=None, use_scaling=True, steady_states=None, regression_mode="linsolve"):
        """Learn reduced-order dynamics in the aSSM reduced state space.

        Args:
            trajectories: Observed trajectories, shape (N, n, T).
            times: Time values for each trajectory sample, shape (N, T).
            dyn_poly_order: Polynomial order for reduced dynamics.
            dyn_static_poly_order: Polynomial order for anchor parameters (steady states or static inputs).
            dyn_ridgeprm: Regularization weight for ridge regression.
            static_inputs: Static inputs corresponding to the recorded trajectories, shape (N, n_u).
            use_scaling: Whether to use automatic scaling for states and parameters.
            steady_states: Optional steady-state shifts for trajectory centering, shape (N, n). If None, steady states are estimated as the last point of each trajectory.
            regression_mode: "linsolve", "pinv", "iterative", or "cv".

        Returns:
            None
        """

        t0 = time.time()

        self.dt = (times[0, -1] - times[0, 0]) / (times.shape[1] -1)

        reduced, estimated_steady_states = self._reduced_trajectories(trajectories, shift=steady_states)
        if steady_states is None:
            steady_states = estimated_steady_states
        reduced_Y = self._flatten_trajectory_indices(reduced)

        anchor_parameters = self._get_anchor_parameters(static_inputs=static_inputs, steady_states=steady_states)

        if use_scaling:
            self.reduced_state_scaling = np.mean(np.abs(reduced_Y), axis=1)     # TODO: include in the construction of V (?)
            self.static_state_scaling = np.mean(np.abs(steady_states), axis=0)  # do we need this still?
            self.anchor_param_scaling = np.mean(np.abs(anchor_parameters), axis=0)
        else:
            self.reduced_state_scaling = np.ones(reduced_Y.shape[0])
            self.static_state_scaling = np.ones(steady_states.shape[1])
            self.anchor_param_scaling = np.ones(anchor_parameters.shape[1])

        print("reduced state scaling: {}".format(self.reduced_state_scaling))
        # print("static state scaling: {}".format(self.static_state_scaling))
        print("anchor parameter scaling: {}".format(self.anchor_param_scaling))

        # fit ROM, on the samples where the finite-difference stencil fits
        reduced_dot, reduced, _ = self.finitediff(times[:, self.drop:], reduced)
        scaled_anchors = np.repeat((anchor_parameters / self.anchor_param_scaling)[:, :, None], reduced.shape[2], axis=2)
        rom_regression_x = self._flatten_trajectory_indices(
            np.concatenate((reduced / self.reduced_state_scaling[:, None], scaled_anchors), axis=1))
        reduced_Y_dot = self._flatten_trajectory_indices(reduced_dot)

        scaling = np.mean(np.abs(reduced_Y_dot), axis=1)

        self.rom_exps = monomial_exponents(self.ssm_dim, anchor_parameters.shape[1], dyn_poly_order, dyn_static_poly_order)
        X = monomial_eval(rom_regression_x, self.rom_exps)

        if regression_mode == "linsolve":
            self.R = scaling[:, None] * linalg.solve(X @ X.T + dyn_ridgeprm * np.eye(X.shape[0]), X @ (reduced_Y_dot / scaling[:, None]).T).T
        else:
            alphas_range = [dyn_ridgeprm * 2 ** n for n in range(-5, 6)]
            self.R = self._fit_ridge_model(X, reduced_Y_dot, regression_mode, dyn_ridgeprm, alphas_range=alphas_range, cv_folds=3)
        if self.verbose >= 1:
            print("Learned reduced-order dynamics in {0} seconds.".format(round(time.time()-t0, 2)))



    def learn_critical_mfd(self, static_inputs, steady_states, *args, **kwargs):
        """Fit the critical manifold to pairs of static inputs and steady states.

        Args:
            static_inputs: Static values from input space the critical manifold is defined over, shape (N, n_u).
            steady_states: Steady-state values corresponding to static inputs, shape (N, n).
            *args, **kwargs: Settings of the fit, passed on to CriticalManifold.learn; see there.

        Returns:
            None
        """
        self.critical_mfd.learn(static_inputs, steady_states, *args, verbose=self.verbose, **kwargs)

    def static_input(self, steady_state):
        """Predict the corresponding static input for a given steady state.

        Args:
            steady_state: Steady-state vector, shape (n,), or a trajectory of steady states, shape (n, T).

        Returns:
            The predicted static input vector, shape (n_u,) or (n_u, T).
        """
        return self.critical_mfd.static_input(steady_state)

    def steady_state(self, static_input):
        """Predict the corresponding steady state for a given static input.

        Args:
            static_input: Static input vector, shape (n_u,), or a trajectory of static inputs, shape (n_u, T).

        Returns:
            The predicted steady-state vector, shape (n,) or (n, T).
        """
        return self.critical_mfd.steady_state(static_input)

    def _flatten_trajectory_indices(self, trajectory_data):
        """Flatten trajectory-indexed data from (n_traj, n_feature, n_time) to (n_feature, n_traj*n_time).

        The result is C-contiguous, so that sums over it do not depend on the memory layout of the input.
        """
        return np.ascontiguousarray(np.reshape(np.transpose(trajectory_data, (1, 0, 2)), (trajectory_data.shape[1], -1)))

    def _unflatten_trajectory_indices(self, flat_data, n_traj):
        """Inverse of _flatten_trajectory_indices: (n_feature, n_traj*n_time) to (n_traj, n_feature, n_time)."""
        return np.transpose(np.reshape(flat_data, (flat_data.shape[0], n_traj, -1)), (1, 0, 2))

    def _reduced_trajectories(self, trajectories, shift=None):
        """Center, delay-embed and project a batch of trajectories onto the reduced coordinates.

        Args:
            trajectories: Observed trajectories, shape (N, n, T).
            shift: Points subtracted from the trajectories, shape (N, n). If None, the estimated steady states are used.

        Returns:
            reduced: Reduced trajectories, shape (N, d, T - drop).
            steady_states: Steady states estimated as the last sample of each trajectory, shape (N, n).
        """
        Y, steady_states = self.preprocess_trajectories(trajectories, self.n_delays, self.delay, self.drop, shift=shift)
        return self._unflatten_trajectory_indices(self.encode(Y), len(trajectories)), steady_states

    def _fit_ridge_model(self, X, Y, mode, alpha_prm, alphas_range=None, cv_folds=3):
        """Fit ridge regression model with specified mode.
        
        Args:
            X: Feature matrix (n_features, n_samples)
            Y: Target matrix (n_targets, n_samples)
            mode: "pinv", "linsolve", "iterative", or "cv"
            alpha_prm: Base regularization parameter
            alphas_range: List of alphas for cross-validation (auto-generated if None)
            cv_folds: Number of CV folds
            
        Returns:
            coeff: Regression coefficients (n_targets, n_features)
        """
        if mode == "pinv":
            return Y @ X.T @ linalg.pinv(X @ X.T + alpha_prm * np.eye(X.shape[0]))
        elif mode == "linsolve":
            return linalg.solve(X @ X.T + alpha_prm * np.eye(X.shape[0]), X @ Y.T).T
        elif mode == "iterative":
            clf = Ridge(alpha=alpha_prm, fit_intercept=False, copy_X=False, solver="svd")
            clf.fit(X.T, Y.T)
            return clf.coef_.reshape(Y.shape[0], -1)    # scikit-learn drops the first axis for a single target
        elif mode == "cv":
            if alphas_range is None:
                alphas_range = [alpha_prm * 2 ** n for n in range(-4, 5)]
            clf = RidgeCV(alphas=alphas_range, fit_intercept=False, alpha_per_target=False, cv=cv_folds)
            clf.fit(X.T, Y.T)
            if self.verbose >= 2:
                print(f"Ridge parameter: {clf.alpha_}")
            return clf.coef_.reshape(Y.shape[0], -1)    # scikit-learn drops the first axis for a single target
        else:
            raise ValueError(f"Invalid regression mode: {mode}. Choose from \"linsolve\", \"pinv\", \"iterative\", or \"cv\".")

    def learn_control_calibration(self, noisy_trajectories, input_deviation, times, steady_states, input_poly_order=1, static_poly_order=1,
                                  calibration_ridgeprm=5e-3, static_inputs=None, use_scaling=True):
        """Learn calibration coefficients mapping fast input deviations to reduced-order dynamics.

        Args:
            noisy_trajectories: Noisy observed trajectories used for calibration, shape (N, n, T).
            input_deviation: Fast input deviations during calibration experiments, shape (N, n_u, T).
            times: Time values for each trajectory sample, shape (N, T).
            steady_states: Steady-state values associated with the trajectories WITHOUT noise, shape (N, n).
            input_poly_order: Polynomial order for input-deviation terms.
            static_poly_order: Polynomial order for anchor-parameter terms.
            calibration_ridgeprm: Regularization weight for ridge regression.
            static_inputs: Static input values when assm_param is "static_input", shape (N, n_u).
            use_scaling: Whether to normalize input deviations (component-wise).

        Returns:
            None
        """

        anchor_parameters = self._get_anchor_parameters(static_inputs=static_inputs, steady_states=steady_states)

        self.input_deviation_scaling = np.mean(np.abs(input_deviation[0, :, self.drop:]), axis=1)\
            if use_scaling else np.ones(input_deviation.shape[1])
        # print(self.input_deviation_scaling)

        reduced, _ = self._reduced_trajectories(noisy_trajectories, shift=steady_states)

        # time derivatives, on the samples where the finite-difference stencil fits
        derivative, reduced, trunc_input_deviation = self.finitediff(times[:, self.drop:], reduced,
                                                                     input_deviation[:, :, self.drop:], causal_shift=False)
        n_samples = reduced.shape[2]
        anchors = np.repeat(anchor_parameters[:, :, None], n_samples, axis=2)
        scaled_anchors = np.repeat((anchor_parameters / self.anchor_param_scaling)[:, :, None], n_samples, axis=2)

        # the part of the derivative that the reduced dynamics do not explain is regressed on the input deviation
        flatten = self._flatten_trajectory_indices
        derivative_deviation = flatten(derivative) - self.reduced_rhs(0, flatten(reduced), flatten(anchors))
        calibration_regression_x = flatten(
            np.concatenate((trunc_input_deviation / self.input_deviation_scaling[:, None], scaled_anchors), axis=1))
        self.calibration_exps = monomial_exponents(input_deviation.shape[1], anchor_parameters.shape[1], input_poly_order,
                                                   static_poly_order)
        X = monomial_eval(calibration_regression_x, self.calibration_exps)
        alphas_range = [calibration_ridgeprm * 2 ** n for n in range(-6, 7)]
        self.B = self._fit_ridge_model(X, derivative_deviation, "cv", calibration_ridgeprm, alphas_range=alphas_range, cv_folds=5)



    def finitediff(self, t, x, aux=None, causal_shift=False):
        """Time derivative by central finite differences, on the samples where the 9-point stencil fits.

        Args:
            t: Sampling times, shape (T,), or (N, T) for a batch of trajectories.
            x: Trajectory, shape (n, T), or a batch of trajectories, shape (N, n, T).
            aux: Optional signal sampled at the same times, shape (m, T) or (N, m, T).
            causal_shift: Whether to return aux one sample earlier than x.

        Returns:
            dxdt: Time derivative of x, shape (..., n, T - 8).
            x: x at the samples where the derivative is available, shape (..., n, T - 8).
            aux: aux at the same samples (one sample earlier with causal_shift), shape (..., m, T - 8), or None.
        """
        ind = np.linspace(4, x.shape[-1] - 5, x.shape[-1] - 8, dtype=int)
        dx = 4 / 5 * (x[..., ind + 1] - x[..., ind - 1]) - 1 / 5 * (x[..., ind + 2] - x[..., ind - 2]) + 4 / 105 * (
                    x[..., ind + 3] - x[..., ind - 3]) - 1 / 280 * (x[..., ind + 4] - x[..., ind - 4])
        dt = t[..., ind + 1] - t[..., ind]
        dxdt = dx / dt[..., None, :]

        if aux is not None:
            if causal_shift:
                return dxdt, x[..., ind], aux[..., ind - 1]
            return dxdt, x[..., ind], aux[..., ind]
        else:
            return dxdt, x[..., ind], None

    def reduced_rhs(self, t, y, anchor_param):
        """Evaluate the reduced-order right-hand side for the current aSSM model.

        Args:
            t: Current time value.
            y: Current reduced state vector, shape (d,), or a trajectory of reduced states, shape (d, T).
            anchor_param: Anchor parameter vector used by the reduced dynamics, shape (n_a,), or its value at each sample, shape (n_a, T).

        Returns:
            Reduced-order time derivative, shape (d,) or (d, T).
        """
        if self.reduced_state_scaling is not None:
            if y.ndim == 1:
                # return self.R @ self.monomial_eval(np.concatenate((y / self.reduced_state_scaling, steady_state / self.static_state_scaling)), self.rom_exps)
                y = y[:, None]
                anchor_param = anchor_param[:, None]

            return (self.R @ monomial_eval(np.concatenate((y / self.reduced_state_scaling[:, None], anchor_param / self.anchor_param_scaling[:, None]), axis=0), self.rom_exps)).squeeze()
        else:   # for backward compatibility
            return self.R @ monomial_eval(np.concatenate((y, self.static_state_scaling * anchor_param)), self.rom_exps)

    def rom_spectrum(self, x, anchor_param):
        """Evaluate the eigenvalues of the Jacobian of the reduced-order dynamics at a given point."""
        R_jac, rom_exps_jac = compute_Jacobian(self.R, self.rom_exps)
        if self.reduced_state_scaling is not None:
            # reduced_rhs evaluates the polynomial at scaled arguments; the chain rule gives the factor 1 / scaling
            z = np.concatenate((x / self.reduced_state_scaling, anchor_param / self.anchor_param_scaling))
            A = evaluate_Jacobian(R_jac, rom_exps_jac, z)[:, :self.ssm_dim] / self.reduced_state_scaling[None, :]
        else:   # for backward compatibility
            z = np.concatenate((x, self.static_state_scaling * anchor_param))
            A = evaluate_Jacobian(R_jac, rom_exps_jac, z)[:, :self.ssm_dim]
        return np.linalg.eigvals(A)


    def calibrated_reduced_rhs(self, t, y, anchor_param, input_deviation):
        """Evaluate the reduced-order right-hand side with control calibration for the current aSSM model."""
        deviation = self.B @ monomial_eval(np.concatenate((input_deviation(t) / self.input_deviation_scaling,
                                                              anchor_param/self.anchor_param_scaling)),
                                                  self.calibration_exps)
        return deviation + self.reduced_rhs(t, y, anchor_param)
