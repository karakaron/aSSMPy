# aSSMPy: data-driven model reduction with adiabatic spectral submanifolds

Code accompanying the paper *Orientation control of soft robots via adiabatic spectral submanifolds* by Aron Karakai,
Roshan S. Kaundinya, Mike Y. Michelis, Robert K. Katzschmann and George Haller. It is a tool to learn a reduced-order model of a
system with slowly varying inputs from trajectory data: the critical manifold of steady states, the adiabatic
spectral submanifold (aSSM) anchored to it, the reduced dynamics on the aSSM, and the effect of fast input
deviations on them (control calibration). The models can be saved to and loaded from `.mat` files.

## Contents

- `assm.py`: the `aSSM` class, with the aSSM parametrization, the reduced dynamics and the control calibration.
- `critical_manifold.py`: the critical manifold, approximated by radial basis functions or polynomials.
- `assm_utils.py`: monomials, radial basis functions, error measures and plotting.

## Setup

The project runs in a conda environment, which installs the code in editable mode together with its dependencies:

```sh
conda env create -f environment.yml
conda activate assmpy
```

To use the library in an existing environment instead, run `pip install -e .` in this folder.

## Usage

For a theoretical description of the model-reduction procedure, please see the paper. See the `example` folder for a detailed example script that shows how to use the package. You can run this example by

```sh
python example/sopra_example.py    # fits and tests a model of the soft arm SoPrA from simulated recordings
```

The example data is generated using the Soft Over Rigid Simulator (SORS), see [*SORS: A Modular, High-Fidelity Simulator for Soft Robots*](https://arxiv.org/pdf/2512.15994) by Manuel Mekkattu, Mike Y. Michelis, and Robert K. Katzschmann, in RoboSoft 2026. To read more about the soft arm SoPrA, see [*SoPrA: Fabrication & dynamical modeling of a scalable soft continuum robotic arm with integrated proprioceptive sensing*](https://arxiv.org/pdf/2103.10726) by Yasunori Toshimitsu, Ki Wan Wong, Thomas Buchner, Robert K. Katzschmann, in IROS 2021. 

## Citation

If you use this code, please cite the paper, to appear at IEEE CDC 2026 (preprint: [arXiv:2609.14376](https://arxiv.org/abs/2609.14376)):

```bibtex
@inproceedings{karakai2026orientation,
  title         = {Orientation control of soft robots via adiabatic spectral submanifolds},
  author        = {Karakai, Aron and Kaundinya, Roshan S. and Michelis, Mike Y. and Katzschmann, Robert K. and
                   Haller, George},
  booktitle     = {65th IEEE Conference on Decision and Control (CDC)},
  year          = {2026},
  publisher     = {IEEE},
  note          = {To appear},
  eprint        = {2609.14376},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2609.14376}
}
```
