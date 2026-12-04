"""
Copyright (c) 2026, ETH Zurich.

Example: an aSSM-reduced model of the soft arm SoPrA, learned from simulated recordings.

The arm has seven inputs: the rotation of its base and six chamber pressures. Six observables describe its tip:
an orientation vector (observables 0-2) and the position (3-5). The script fits the critical manifold, the aSSM,
the reduced dynamics and the control calibration, then tests them on recordings that were not used for the fits.

    python example/sopra_example.py

The library must be installed first; see the README.
"""
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from scipy.integrate import solve_ivp
from scipy.io import loadmat

from assm import aSSM
from assm_utils import NMTE, plot_test_trajectory

DATA = Path(__file__).parent / "data"
N_PAIRED = 150              # the first 150 static training recordings have a noisy twin with the same static input
ORIENTATION_SCALE = 0.3     # scaling of the orientation vectors
DROP = 10                   # samples dropped at the start of a static recording, while the input still changes
NOISY_START = 300           # noisy recordings are used from here on, once they have settled around the steady state
HORIZON = 20                # samples predicted in the test of the control calibration
N_PLOTS = 3                 # test recordings shown in the figures
TEST_DURATION = 2.0         # seconds of a static test recording that are predicted; the arm has settled by then


# ------------------------------------------------------------------------------------------------------ recordings
# Each recording has 599 samples at 100 Hz. In a static one the input is held constant and the arm settles to a
# steady state. In a noisy one a small, fast deviation is added to a static input.
static, noisy = loadmat(DATA / "static_training.mat"), loadmat(DATA / "noisy_training.mat")
static_test, noisy_test = loadmat(DATA / "static_test.mat"), loadmat(DATA / "noisy_test.mat")

# Recordings that failed in the simulator are flagged. A static recording and its noisy twin are kept only if both
# succeeded; every test recording has a twin.
valid = static["nonzero"].ravel() != 0
valid[:N_PAIRED] &= noisy["nonzero"].ravel() != 0
valid_test = (static_test["nonzero"].ravel() != 0) & (noisy_test["nonzero"].ravel() != 0)


def observables(recordings, keep):
    """Tip trajectories of the kept recordings, shape (N, 6, T), with the orientation vector scaled."""
    trajectories = recordings["tipTrajectories"][keep]
    trajectories[:, :3] *= ORIENTATION_SCALE
    return trajectories


trajectories = observables(static, valid)
times = static["times"][valid]                              # (N, T)
static_inputs = static["inputs"][valid][:, :, -1]           # (N, 7)
steady_states = trajectories[:, :, -1]                      # (N, 6): where each static recording ends
noisy_trajectories = observables(noisy, valid[:N_PAIRED])
input_deviations = (noisy["inputs"] - noisy["staticInputs"])[valid[:N_PAIRED]]      # (N_noisy, 7, T)

test_trajectories = observables(static_test, valid_test)
test_static_inputs = static_test["inputs"][valid_test][:, :, -1]
test_steady_states = test_trajectories[:, :, -1]
noisy_test_trajectories = observables(noisy_test, valid_test)
test_input_deviations = (noisy_test["inputs"] - noisy_test["staticInputs"])[valid_test]

time = times[0]                         # all recordings share the sampling times
dt = time[1] - time[0]
rest = trajectories[0, :, 0].copy()     # the arm at rest, where the first recording starts
n_noisy = len(noisy_trajectories)       # the paired static recordings come first


# ----------------------------------------------------------------------------------------------------------- model
model = aSSM()

# Critical manifold: polynomials approximate the steady states as a function of the static inputs, relative to the
# rest position; Gaussian RBFs approximate the static inputs as a function of the steady states.
model.learn_critical_mfd(static_inputs, steady_states, ridgeprm=1e-5,
                         y_approx_type="poly", input_poly_order=3, y_shift=rest,
                         u_approx_type="rbf", case_rbf=1, eps=0.25)

# aSSM: a 7-dimensional manifold in the space of the observables and two delayed copies of them, anchored at the
# steady state.
model.learn_assm(trajectories, ssm_dim=7, ssm_poly_order=2, ssm_static_poly_order=1, ssm_ridgeprm=1e-2,
                 n_delays=2, delay=1, drop=DROP, regression_mode="cv", scaling_mode="max")

# Reduced dynamics on the aSSM.
model.learn_rom(trajectories, times, dyn_poly_order=2, dyn_static_poly_order=1, dyn_ridgeprm=5e-3,
                regression_mode="cv", use_scaling=False)

# Control calibration: the effect of fast input deviations on the reduced dynamics.
model.drop = NOISY_START
model.learn_control_calibration(noisy_trajectories, input_deviations, times[:n_noisy], steady_states[:n_noisy],
                                input_poly_order=1, static_poly_order=1, calibration_ridgeprm=1e-5, use_scaling=False)
model.drop = DROP


# ----------------------------------------------------------------------------------------------------------- tests
def mean_relative_error(predictions, truth):
    return np.mean(np.linalg.norm(predictions - truth, axis=1) / np.linalg.norm(truth, axis=1))


# Critical manifold. Several static inputs can lead to the same steady state, so the map back to the inputs is
# tested by the steady state that its result produces.
predicted_states = np.array([model.steady_state(u) for u in test_static_inputs])
recovered_states = np.array([model.steady_state(model.static_input(y)) for y in test_steady_states])
print("\nSteady state from static input, mean relative error: {0:.1%}".format(
    mean_relative_error(predicted_states, test_steady_states)))
print("Steady state -> static input -> steady state, mean relative error: {0:.1%}".format(
    mean_relative_error(recovered_states, test_steady_states)))

print("Eigenvalues of the reduced dynamics at rest:", np.round(model.rom_spectrum(np.zeros(model.ssm_dim), rest), 2))

# Decay to a steady state: the reduced dynamics predict the start of a static recording from its first samples.
# The steady state is either predicted from the static input by the critical manifold, or measured at the end of
# the recording. Comparing the two shows how much of the error comes from the critical manifold.
n_test = round(TEST_DURATION / dt)


def decay_test(i, steady_state_source, plot):
    """NMTE of the prediction of static test recording i; the figure, if requested, shows it in its title."""
    if steady_state_source == "critical manifold":
        steady_state = {"static_input": test_static_inputs[i], "use_critical_mfd": True}
    else:
        steady_state = {"steady_state": test_steady_states[i]}
    result = plot_test_trajectory(model, test_trajectories[i][:, :n_test], time[:n_test], plot=plot, **steady_state)
    if not plot:
        return result
    fig, _, _, error = result
    fig.suptitle("Static test recording {0}, steady state from {1}: NMTE {2:.1%}".format(i, steady_state_source, error))
    fig.set_size_inches(10, 4)
    return error


errors = {"critical manifold": [], "measurement": []}
for i in range(len(test_trajectories)):
    for source in errors:
        errors[source].append(decay_test(i, source, plot=i < N_PLOTS))
for source, values in errors.items():
    print("Static test recordings, first {0:g} s, steady state from {1}: NMTE mean {2:.1%}, worst {3:.1%}".format(
        TEST_DURATION, source, np.mean(values), np.max(values)))

# Fast input deviations: predict HORIZON samples of a noisy recording, with and without the calibrated input term.
window = slice(NOISY_START, NOISY_START + HORIZON)
model.drop = NOISY_START    # the delay embedding then starts at the first sample of the window
errors = {"with input deviation term": [], "without input deviation term": []}
styles = {"ground truth": {"color": "black"}, "with input deviation term": {"color": "red", "linestyle": "dotted"},
          "without input deviation term": {"color": "gray", "linestyle": "dashed"}}
fig, axes = plt.subplots(1, N_PLOTS, figsize=(4 * N_PLOTS, 3.5), sharex=True, constrained_layout=True)
for i, (trajectory, steady_state, deviation) in enumerate(zip(noisy_test_trajectories, test_steady_states,
                                                               test_input_deviations)):
    centered = trajectory - steady_state[:, None]
    reduced = model.encode(centered, embed=True)

    def held_deviation(t):      # the input deviation at the sample nearest to time t
        return deviation[:, round((t - time[0]) / dt)]

    predictions = {}
    for label, rhs, args in (("with input deviation term", model.calibrated_reduced_rhs, (steady_state, held_deviation)),
                             ("without input deviation term", model.reduced_rhs, (steady_state,))):
        solution = solve_ivp(rhs, time[window][[0, -1]], reduced[:, 0], t_eval=time[window], max_step=dt, args=args)
        predictions[label] = model.decode(solution.y, steady_state)[:len(centered)]     # drop the delayed copies
        errors[label].append(NMTE(centered[:, window], predictions[label]))

    if i < N_PLOTS:
        for label, values in {"ground truth": centered[:, window], **predictions}.items():
            axes[i].plot(time[window], values.T, **styles[label])[0].set_label(label)   # one legend entry per group
        axes[i].set_title("Noisy test recording {0}".format(i))
        axes[i].set_xlabel("Time")
axes[0].set_ylabel("Observables, relative to the steady state")
axes[0].legend()
model.drop = DROP
for label, values in errors.items():
    print("Noisy test recordings, {0} samples, NMTE {1}: mean {2:.1%}".format(HORIZON, label, np.mean(values)))

plt.show()
