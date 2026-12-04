"""
Copyright (c) 2026, ETH Zurich.
"""

import numpy as np
import scipy.spatial.distance as distance
from scipy.integrate import solve_ivp


def monomial_eval(x, exps):
    """Compute all monomials of x with exponents exps.

    Args:
        x: Vector(s) to compute monomials of, shape (d,) or (d, N).
        exps: Exponents in multi-index notation, shape (M, d).

    Returns:
        Monomials of x, shape (M,) or (M, N).
    """
    x, exps = np.asarray(x), np.asarray(exps)
    if x.ndim not in (1, 2) or exps.ndim != 2 or exps.shape[1] != x.shape[0]:
        # shapes outside the documented ones: raise every variable to every exponent, with numpy broadcasting
        return np.array([np.prod(x ** e.squeeze()) for e in exps]) if x.ndim == 1 \
            else np.stack([np.prod(x ** (e.reshape(-1, 1)), axis=0) for e in exps], axis=0)

    if x.ndim == 1 or x.shape[1] == 1:
        # a single point: one (M, d) table of powers is the cheapest
        return np.prod(x.reshape(1, -1) ** exps, axis=1).reshape((-1,) + x.shape[1:])

    # many points: a monomial contains only a few of the variables, so multiply just those
    monomials = np.ones((exps.shape[0], x.shape[1]), dtype=np.result_type(x, exps))
    powers = {}     # (variable, exponent) -> x[variable] ** exponent, shared between monomials
    rows, cols = np.nonzero(exps)
    for i, j, e in zip(rows.tolist(), cols.tolist(), exps[rows, cols].tolist()):
        if e == 1:
            factor = x[j]
        else:
            if (j, e) not in powers:
                powers[j, e] = x[j] ** e
            factor = powers[j, e]
        monomials[i] *= factor
    return monomials

def NMTE(ground_truth, prediction):
    """Compute normalized mean trajectory error.

    This is the mean over time of the error norm, divided by the largest norm of the ground truth over time.

    Args:
        ground_truth: Trajectory, shape (n, T).
        prediction: Predicted trajectory, shape (n, T).

    Returns:
        The error, or np.inf if the two trajectories have a different number of samples.
    """
    if ground_truth.shape[1] == prediction.shape[1]:
        nmte = np.mean(np.linalg.norm(ground_truth - prediction, axis=0))
        nmte /= np.max(np.linalg.norm(ground_truth, axis=0))
    else:
        nmte = np.inf
    return nmte

def rbf_eval(x, centers, rbf_W, case_rbf=0, eps=None, char_size=None):
    """Evaluate RBF approximation of a function R^d -> R^p.

    Args:
        x: Vector(s) to evaluate the fit at, shape (d,) or (d, N).
        centers: RBF centers (as columns), shape (d, M).
        rbf_W: Weights corresponding to the centers, shape (M, p).
        case_rbf: 0 for linear RBF, 1 for Gaussian RBF.
        eps: Shape parameter for Gaussian RBF.
        char_size: Characteristic sizes of the coordinates, shape (d,). Must match the fit.

    Returns:
        Evaluation of the RBF approximation at the input vector(s), shape (p,) or (p, N).
    """
    d = x.shape[0]
    single = x.ndim == 1
    if single:
        x = x.reshape(-1, 1)
    scaling = np.ones([d, 1]) / char_size[:, None] if char_size is not None else np.ones([d, 1])
    dist = distance.cdist((centers * scaling).T, (x * scaling).T, metric='euclidean')
    if case_rbf == 0:
        A = dist
    elif case_rbf == 1:
        A = np.exp(-(eps*dist)**2)
    else:
        raise ValueError("case_rbf must be 0 (linear RBF) or 1 (Gaussian RBF)")

    out = np.atleast_2d(rbf_W.T @ A)
    return out[:, 0] if single else out

def monomial_exponents(dim, static_dim, order, static_order, bias=False):
    """Exponents (in multi-index notation) of all monomials of [x^T  y^T]^T.

    If bias is True, 0th-order monomials are included for x, otherwise not.
    0-th order monomials are always included for y.

    Args:
        dim: Dimension of x.
        static_dim: Dimension of y.
        order: Maximal total order in x.
        static_order: Maximal total order in y.
        bias: Whether to include monomials of order 0 in x.

    Returns:
        Matrix with a multi-index notation row for each monomial term.
    """
    shape = (order + 1,) * dim + (static_order + 1,) * static_dim
    A = np.indices(shape).reshape(len(shape), -1).T
    sum1 = np.sum(A[:, :dim], axis=1)
    if bias:
        exps1 = A[sum1 <= order]
    else:
        exps1 = A[(1 <= sum1) & (sum1 <= order)]
    sum2 = np.sum(exps1[:, dim:], axis=1)
    exps2 = exps1[sum2 <= static_order]
    row_sums = np.sum(exps2, axis=1)
    exps = exps2[np.argsort(row_sums)]
    return exps


def rbf_interp_matrix(centers, char_size, case_rbf=0, eps=1e-3):
    """Input matrix for RBF interpolation.

    Pairwise distances of RBF centers for linear RBF or exponentials of pairwise distances
    for Gaussian RBF.

    Args:
        centers: RBF centers (as columns), shape (d, M).
        char_size: Characteristic sizes for each coordinate, shape (d,).
        case_rbf: 0 for linear RBF, 1 for Gaussian RBF.
        eps: Shape parameter for Gaussian RBF.

    Returns:
        The interpolation matrix, shape (M, M).
    """
    d = centers.shape[0]
    scaling = np.ones([d, 1]) / char_size[:, None]
    dist = distance.cdist((centers * scaling).T, (centers * scaling).T, metric='euclidean')

    if case_rbf == 0:
        A = dist
    elif case_rbf == 1:
        A = np.exp(-(eps*dist)**2)
    else:
        raise ValueError("case_rbf must be 0 (linear RBF) or 1 (Gaussian RBF)")

    return A

def partial_derivative(W, E, j):
    """Compute the partial derivative of x -> W @ x^E w.r.t. x[j].

    Args:
        W: Weight matrix.
        E: Exponent matrix. Each row encodes a monomial with multi-index notation.
        j: The component of x w.r.t. which the partial derivative is computed.

    Returns:
        W_j, E_j such that the partial derivative is x -> W_j @ x^E_j.
    """
    coeffs = E[:, j]
    zero_out = np.array(coeffs != 0, dtype=float)
    E_j = E.copy()
    E_j[:, j] = zero_out * (coeffs - np.ones_like(coeffs))
    W_j = W @ np.diag(coeffs)
    return W_j, E_j

def compute_Jacobian(W, E):
    """Compute the Jacobian of x -> W @ x^E.

    Args:
        W: Weight matrix.
        E: Exponent matrix. Each row encodes a monomial with multi-index notation.

    Returns:
        W_jac, E_jac such that x -> W_jac[j] @ x^E_jac[j] is column j of the Jacobian.
    """
    W_jac = []
    E_jac = []
    for j in range(E.shape[1]):
        W_j, E_j = partial_derivative(W, E, j)
        W_jac.append(W_j)
        E_jac.append(E_j)
    W_jac = np.stack(W_jac, axis=0)
    E_jac = np.stack(E_jac, axis=0)
    return W_jac, E_jac

def evaluate_Jacobian(W_jac, E_jac, x):
    """Evaluate the Jacobian of x -> W @ x^E at x.

    Args:
        W_jac: Computed by compute_Jacobian.
        E_jac: Computed by compute_Jacobian.
        x: Point to evaluate the Jacobian at.

    Returns:
        Jacobian at x.
    """
    jac = np.stack([W_jac[j] @ monomial_eval(x, E_jac[j]) for j in range(x.shape[0])], axis=1)
    return jac

def load_fields(target, data, fields, optional=()):
    """Set attributes of an object from the contents of a .mat file.

    Args:
        target: Object whose attributes are set.
        data: Dictionary returned by scipy.io.loadmat.
        fields: (attribute, key in the file, kind) triplets. The kind is the shape to restore: "matrix" (2-D),
            "vector" (1-D), "int" or "float" (Python scalars), or a pair of option names that are stored as 0 and 1.
        optional: Keys that may be missing from the file; their attributes are then left unchanged.

    Returns:
        None
    """
    for attribute, key, kind in fields:
        if key in optional and key not in data:
            continue
        value = data[key]
        if kind == "vector":
            value = value.ravel()
        elif kind == "int":
            value = int(value.item())
        elif kind == "float":
            value = float(value.item())
        elif kind != "matrix":      # one of two named options
            value = kind[0] if value.item() == 0 else kind[1]
        setattr(target, attribute, value)

def collect_fields(source, fields, optional=()):
    """Gather attributes of an object in a dictionary that scipy.io.savemat can write.

    Args:
        source: Object whose attributes are read.
        fields: (attribute, key in the file, kind) triplets, as in load_fields.
        optional: Keys that are left out if their attribute is None. All other attributes must be set.

    Returns:
        Dictionary of the values by key.
    """
    data = {}
    for attribute, key, kind in fields:
        value = getattr(source, attribute)
        if isinstance(kind, tuple):     # one of two named options
            value = 0 if value == kind[0] else 1
        if value is None:
            if key in optional:
                continue
            raise ValueError("{0} must be learned before saving".format(key))
        data[key] = value
    return data

def plot_test_trajectory(model, ground_truth, time, coordinates=None, static_input=None, use_critical_mfd=False,
                         plot=True, steady_state=None):
    """Predict a test trajectory with the reduced-order model of an aSSM object and compare it to the ground truth.

    The trajectory is centered at its steady state and projected to the reduced coordinates. The reduced dynamics
    are then integrated from the first delay-embedded sample and lifted back to the observables.

    Args:
        model: aSSM object with a learned parametrization and learned reduced dynamics.
        ground_truth: Observed trajectory, shape (n, T). It is not modified.
        time: Sampling times of ground_truth, shape (T,).
        coordinates: Indices of the observables to plot. All of them if None.
        static_input: Static input of the trajectory, shape (n_u,). Needed if use_critical_mfd is True or if the
            aSSM is parametrized by static inputs.
        use_critical_mfd: Whether to compute the steady state from static_input through the critical manifold.
        plot: Whether to create a figure.
        steady_state: Steady state of the trajectory, shape (n,). If None (and use_critical_mfd is False), the last
            sample of ground_truth is used.

    Returns:
        fig, ax1, ax2, nmte if plot is True, otherwise only nmte, the normalized mean trajectory error of the
        prediction (np.inf if the integration stopped early).
    """
    n = ground_truth.shape[0]
    drop = model.drop
    if use_critical_mfd:
        if static_input is None:
            raise ValueError("static_input must be provided to compute the steady state")
        steady_state = model.steady_state(static_input)
    elif steady_state is None:
        steady_state = ground_truth[:, -1]
    anchor_parameter = steady_state if model.assm_param == "steady_state" else static_input

    centered = ground_truth - steady_state[:, None]
    encoded_ground_truth = model.encode(centered, embed=True)
    encoded_decoded_ground_truth = model.decode(encoded_ground_truth, anchor_parameter)

    prediction = solve_ivp(model.reduced_rhs, [time[drop], time[-1]], encoded_ground_truth[:, 0], "BDF", time[drop:],
                           args=(anchor_parameter,)).y
    decoded_prediction = model.decode(prediction, anchor_parameter)
    nmte = NMTE(centered[:, drop:], decoded_prediction[:n])
    if not plot:
        return nmte

    from matplotlib import pyplot as plt    # imported here so that the library also works without a display

    fig, (ax1, ax2) = plt.subplots(1, 2)
    predicted_time = time[drop:drop + prediction.shape[1]]
    for k, j in enumerate(range(n) if coordinates is None else np.atleast_1d(coordinates)):
        first = k == 0      # one legend entry per line style
        ax1.plot(time[drop:], centered[j, drop:], color="black", label="ground truth" if first else None)
        ax1.plot(time[drop:], encoded_decoded_ground_truth[j], color="blue", linestyle="dashed",
                 label="ground truth on aSSM" if first else None)
        ax1.plot(predicted_time, decoded_prediction[j], color="red", linestyle="dotted", label="prediction" if first else None)
    for j in range(model.ssm_dim):
        ax2.plot(time[drop:], encoded_ground_truth[j], color="black")
        ax2.plot(predicted_time, prediction[j], color="red", linestyle="dotted")

    ax1.set_title("Observable space")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Observables")
    ax2.set_title("Reduced state space")
    ax2.set_ylabel("Reduced coordinates")
    ax2.set_xlabel("Time")
    ax1.legend()
    return fig, ax1, ax2, nmte