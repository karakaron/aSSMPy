"""
Copyright (c) 2026, ETH Zurich.

Critical manifold of an aSSM model: the steady states y and the static inputs u as functions of each other."""
import warnings

import numpy as np
from scipy.io import loadmat, savemat
from sklearn.linear_model import RidgeCV

from assm_utils import collect_fields, load_fields, monomial_eval, monomial_exponents, rbf_eval, rbf_interp_matrix


class _Map:
    """A map from R^d to R^p fitted to data. Base class of the two approximation types."""

    approx_type = None          # "rbf" or "poly"
    ridge_parameter = None      # selected by cross-validation in fit(); not stored in files

    @property
    def dim(self):
        """Dimension d of the input space."""
        raise NotImplementedError

    def _evaluate(self, points):
        """Values of the map, shape (p, T), at points of shape (d, T)."""
        raise NotImplementedError

    def __call__(self, points):
        """Evaluate the map.

        Args:
            points: A single point, shape (d,), or several points, shape (d, T) or flattened to (d * T,).

        Returns:
            The values of the map, shape (p,) for a single point and (p, T) otherwise.
        """
        points = np.asarray(points)
        if points.ndim > 2 or points.size % self.dim != 0 or (points.ndim == 2 and points.shape[0] != self.dim):
            raise ValueError("expected an array of shape ({0},) or ({0}, T), got {1}".format(self.dim, points.shape))
        single = points.ndim < 2 and points.size == self.dim
        values = self._evaluate(points.reshape(self.dim, -1))
        return values[:, 0] if single else values


class RBFMap(_Map):
    """Radial basis function approximation, with one basis function centered at each training point.

    Attributes:
        centers: Training points, shape (d, N).
        weights: Weights of the basis functions, shape (N, p).
        char_size: Characteristic size of each input coordinate, shape (d,). Distances are measured in these units.
        intercept: Constant added to the output, shape (p,), or None.
        case_rbf: 0 for the linear RBF, 1 for the Gaussian RBF.
        eps: Shape parameter of the Gaussian RBF; 0 for the linear RBF, which has none.
    """

    approx_type = "rbf"

    def __init__(self):
        self.centers = None
        self.weights = None
        self.char_size = None
        self.intercept = None
        self.case_rbf = None
        self.eps = None

    @property
    def dim(self):
        return self.centers.shape[0]

    def fit(self, points, targets, case_rbf, eps, use_scaling, coordinate_weights, use_intercept, alphas):
        """Fit the map by ridge regression.

        Args:
            points: Training points, shape (d, N).
            targets: Values of the map at the training points, shape (p, N).
            case_rbf: 0 for the linear RBF, 1 for the Gaussian RBF.
            eps: Shape parameter of the Gaussian RBF.
            use_scaling: Whether to measure each coordinate in units of its mean absolute value.
            coordinate_weights: Optional weights of the coordinates, shape (d,). A larger weight makes a coordinate
                count more in the distances.
            use_intercept: Whether to fit an intercept.
            alphas: Candidate ridge parameters.

        Returns:
            self
        """
        self.centers = points
        self.char_size = np.mean(np.abs(points), axis=1) if use_scaling else np.ones(points.shape[0])
        if coordinate_weights is not None:
            self.char_size /= coordinate_weights
        self.case_rbf = case_rbf
        self.eps = eps if case_rbf == 1 else 0.0

        clf = RidgeCV(alphas=alphas, alpha_per_target=False, fit_intercept=use_intercept)
        clf.fit(rbf_interp_matrix(points, self.char_size, case_rbf, eps), targets.T)
        self.weights = clf.coef_.reshape(targets.shape[0], -1).T    # scikit-learn drops the axis of a single target
        self.intercept = np.atleast_1d(clf.intercept_) if use_intercept else None
        self.ridge_parameter = clf.alpha_
        return self

    def _evaluate(self, points):
        values = rbf_eval(points, self.centers, self.weights, self.case_rbf, eps=self.eps, char_size=self.char_size)
        return values if self.intercept is None else values + self.intercept[:, None]


class PolynomialMap(_Map):
    """Polynomial approximation in shifted coordinates: x -> offset_out + weights @ monomials(x - offset_in).

    Attributes:
        exps: Exponents of the monomials, shape (m, d).
        weights: Coefficients of the monomials, shape (p, m).
        offset_in: Shift subtracted from the input, shape (d,).
        offset_out: Shift added to the output, shape (p,).
    """

    approx_type = "poly"

    def __init__(self):
        self.exps = None
        self.weights = None
        self.offset_in = None
        self.offset_out = None

    @property
    def dim(self):
        return self.exps.shape[1]

    def fit(self, points, targets, order, shift_in, shift_out, alphas):
        """Fit the map by ridge regression.

        Args:
            points: Training points, shape (d, N).
            targets: Values of the map at the training points, shape (p, N).
            order: Polynomial order.
            shift_in: Optional shift of the input, shape (d,). Zero if None.
            shift_out: Optional shift of the output, shape (p,). If None, it is zero and a constant term is fitted
                instead.
            alphas: Candidate ridge parameters.

        Returns:
            self
        """
        self.offset_in = np.zeros(points.shape[0]) if shift_in is None else shift_in
        self.offset_out = np.zeros(targets.shape[0]) if shift_out is None else shift_out
        self.exps = monomial_exponents(points.shape[0], 0, order, 0, bias=shift_out is None)

        clf = RidgeCV(alphas=alphas, alpha_per_target=False, cv=4, fit_intercept=False)
        clf.fit(monomial_eval(points - self.offset_in[:, None], self.exps).T, (targets - self.offset_out[:, None]).T)
        self.weights = clf.coef_.reshape(targets.shape[0], -1)      # scikit-learn drops the axis of a single target
        self.ridge_parameter = clf.alpha_
        return self

    def _evaluate(self, points):
        return self.weights @ monomial_eval(points - self.offset_in[:, None], self.exps) + self.offset_out[:, None]


_MAP_CLASSES = {"rbf": RBFMap, "poly": PolynomialMap}
_APPROX_TYPES = ("rbf", "poly")     # stored in files as 0 and 1

# Layout of the .mat file: (attribute of the map, key, kind) for each of the two maps and each approximation type;
# see assm_utils.load_fields for the kinds. The keys are fixed by existing files and their other readers: centers,
# weights, sizes and exponents are named after the variable the map is a function of, intercepts after the variable
# it approximates. The two maps share the kernel settings (caseRbf, epsilon) and the shifts (uOffset, yOffset).
_Y_MAP_FIELDS = {
    "rbf": (("centers", "uRbfCenters", "matrix"), ("weights", "WU", "matrix"), ("char_size", "uCharSize", "vector"),
            ("intercept", "yRbfIntercept", "vector"), ("case_rbf", "caseRbf", "int"), ("eps", "epsilon", "float")),
    "poly": (("exps", "uExps", "matrix"), ("weights", "uWeights", "matrix"),
             ("offset_in", "uOffset", "vector"), ("offset_out", "yOffset", "vector")),
}
_U_MAP_FIELDS = {
    "rbf": (("centers", "yRbfCenters", "matrix"), ("weights", "WY", "matrix"), ("char_size", "yCharSize", "vector"),
            ("intercept", "uRbfIntercept", "vector"), ("case_rbf", "caseRbf", "int"), ("eps", "epsilon", "float")),
    "poly": (("exps", "yExps", "matrix"), ("weights", "yWeights", "matrix"),
             ("offset_in", "yOffset", "vector"), ("offset_out", "uOffset", "vector")),
}
_RBF_INTERCEPT_KEYS = ("yRbfIntercept", "uRbfIntercept")    # written only if the RBF fit used an intercept


def _stored_type(data, key, default):
    """Approximation type stored under a key of a .mat file, or the default if the file does not have the key."""
    return default if key not in data else _APPROX_TYPES[0 if data[key].item() == 0 else 1]


class CriticalManifold:
    """Manifold of steady states, described by two maps fitted to pairs of static inputs u and steady states y.

    Attributes:
        y_map: Approximation of y as a function of u, an RBFMap or a PolynomialMap. None until learned or loaded.
        u_map: Approximation of u as a function of y, an RBFMap or a PolynomialMap. None until learned or loaded.
    """

    def __init__(self):
        self.y_map = None
        self.u_map = None

    def learn(self, static_inputs, steady_states, approx_type="rbf", case_rbf=0, eps=1e-3, ridgeprm=5e-3,
              use_scaling=True, use_intercept=False, y_weights=None, u_weights=None, u_shift=None, y_shift=None,
              input_poly_order=4, state_poly_order=4, alpha_range=None, y_approx_type=None, u_approx_type=None,
              verbose=1):
        """Fit the two maps of the critical manifold, each using RBF or polynomial regression.

        Each fit is the same whether or not the other map uses the same approximation type.

        Args:
            static_inputs: Static values from input space the critical manifold is defined over, shape (N, n_u).
            steady_states: Steady-state values corresponding to static inputs, shape (N, n).
            approx_type: Approximation type of both maps, either "rbf" (Radial Basis Functions) or "poly" (Polynomial).
            case_rbf: RBF case indicator (0 for linear, 1 for Gaussian).
            eps: RBF shape parameter for Gaussian RBF.
            ridgeprm: Regularization weight for critical manifold fitting through ridge regression.
            use_scaling: Whether to normalize input and state coordinates (RBF approximation only).
            use_intercept: Whether to fit an intercept term for ridge regression (RBF approximation only).
            y_weights: Optional weights applied to steady-state scaling (RBF approximation only).
            u_weights: Optional weights applied to static-input scaling (RBF approximation only).
            u_shift: Optional static-input shift for polynomial models.
            y_shift: Optional steady-state shift for polynomial models (recommended to set this equal to the fixed
                point corresponding to the static input u_shift).
            input_poly_order: Polynomial order of the approximation of the steady states (if polynomial).
            state_poly_order: Polynomial order of the approximation of the static inputs (if polynomial).
            alpha_range: Optional alpha search range for RidgeCV.
            y_approx_type: Approximation type of the steady states (as a function of the static inputs), if
                different from approx_type.
            u_approx_type: Approximation type of the static inputs (as a function of the steady states), if
                different from approx_type.
            verbose: Prints the selected ridge parameters and the RBF characteristic sizes if at least 2.

        Returns:
            None
        """
        y_type = approx_type if y_approx_type is None else y_approx_type
        u_type = approx_type if u_approx_type is None else u_approx_type
        if y_type not in _MAP_CLASSES or u_type not in _MAP_CLASSES:
            raise ValueError("approx_type must be 'rbf' or 'poly'")
        if "poly" not in (y_type, u_type) and (u_shift is not None or y_shift is not None):
            warnings.warn("u_shift and y_shift are used only when approx_type='poly'")
        if alpha_range is None:
            alpha_range = np.linspace(ridgeprm / 1000, ridgeprm * 1000, int(5e2))

        # the maps store points as columns, as the .mat files do: (N, n) -> (n, N)
        u = np.array(static_inputs.T, order="C")
        y = np.array(steady_states.T, order="C")

        def fit(map_type, points, targets, coordinate_weights, order, shift_in, shift_out):
            """Fit one map, with the settings that apply to its approximation type."""
            if map_type == "rbf":
                return RBFMap().fit(points, targets, case_rbf, eps, use_scaling, coordinate_weights, use_intercept,
                                    alpha_range)
            return PolynomialMap().fit(points, targets, order, shift_in, shift_out, alpha_range)

        self.y_map = fit(y_type, u, y, u_weights, input_poly_order, u_shift, y_shift)
        self.u_map = fit(u_type, y, u, y_weights, state_poly_order, y_shift, u_shift)

        if verbose >= 2:
            for fitted, coordinates, name in ((self.y_map, "u", "parametrization"), (self.u_map, "y", "charts")):
                if fitted.approx_type == "rbf":
                    print("{0}_scale:".format(coordinates), fitted.char_size)
                print("Ridge parameter for fitting critical manifold {0}: ".format(name), fitted.ridge_parameter)

    def steady_state(self, static_input):
        """Predict the corresponding steady state for a given static input.

        Args:
            static_input: Static input vector, shape (n_u,), or a trajectory of static inputs, shape (n_u, T).

        Returns:
            The predicted steady-state vector, shape (n,) or (n, T).
        """
        self._require_learned()
        return self.y_map(static_input)

    def static_input(self, steady_state):
        """Predict the corresponding static input for a given steady state.

        Args:
            steady_state: Steady-state vector, shape (n,), or a trajectory of steady states, shape (n, T).

        Returns:
            The predicted static input vector, shape (n_u,) or (n_u, T).
        """
        self._require_learned()
        return self.u_map(steady_state)

    def save(self, filename):
        """Save the critical manifold to a .mat file.

        Args:
            filename: Path where the critical manifold should be saved.

        Returns:
            None
        """
        self._require_learned()
        data = {}
        for fitted, fields in ((self.y_map, _Y_MAP_FIELDS), (self.u_map, _U_MAP_FIELDS)):
            for key, value in collect_fields(fitted, fields[fitted.approx_type], optional=_RBF_INTERCEPT_KEYS).items():
                if key in data and not np.array_equal(data[key], value):
                    raise ValueError("the two maps must agree on {0} to be saved in one file".format(key))
                data[key] = value

        y_code, u_code = _APPROX_TYPES.index(self.y_map.approx_type), _APPROX_TYPES.index(self.u_map.approx_type)
        if y_code == u_code:
            data["approxType"] = y_code     # one key for both maps, as older code and other readers expect
        else:
            data["yApproxType"], data["uApproxType"] = y_code, u_code
        savemat(filename, data)

    def load(self, filename):
        """Load a critical manifold from a .mat file.

        Args:
            filename: Path to a .mat file containing a critical manifold.

        Returns:
            None
        """
        data = loadmat(filename)
        # older files state one type for both maps, the oldest (RBF only) none at all
        common_type = _stored_type(data, "approxType", "rbf")
        y_type = _stored_type(data, "yApproxType", common_type)
        u_type = _stored_type(data, "uApproxType", common_type)
        y_map, u_map = _MAP_CLASSES[y_type](), _MAP_CLASSES[u_type]()

        if y_type == u_type == "rbf":
            # one earlier version stored the RBF intercepts under the keys of the polynomial shifts
            load_fields(y_map, data, (("intercept", "yOffset", "vector"),), optional=("yOffset",))
            load_fields(u_map, data, (("intercept", "uOffset", "vector"),), optional=("uOffset",))
        load_fields(y_map, data, _Y_MAP_FIELDS[y_type], optional=_RBF_INTERCEPT_KEYS)
        load_fields(u_map, data, _U_MAP_FIELDS[u_type], optional=_RBF_INTERCEPT_KEYS)
        self.y_map, self.u_map = y_map, u_map

    def _require_learned(self):
        if self.y_map is None or self.u_map is None:
            raise ValueError("the critical manifold must be learned or loaded first")
