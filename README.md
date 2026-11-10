# PySPH MHD

A smoothed particle hydrodynamics (SPH) solver for magnetohydrodynamics (MHD), built on PySPH with CUDA acceleration.

## Installation

```bash
pip install 'pysph[cuda13x] @ git+https://github.com/xsjk/pysph.git'
```

Commands assume the default `python` has the required dependencies and CUDA support.

## Run

```bash
python -m src.run configs/alfven.toml
```

Standard MHD benchmarks are configured in `configs/`: `alfven`, `jadvect`,
`mhdblast`, `mhdrotor`, `mhdshock`, `mhdsine`, `mhdvortex`, `mhdwave`, and `orstang`.

## Ar/H jets with ionization

Generate the local EOS table before the first run with ionization:

```bash
python -m src.eos.download
python -m src.eos.generate
python -m src.eos.plot
python -m src.run configs/jet/44_Ar_2_H.toml
```

Every simulation TOML explicitly selects its EOS in `[physics]`:

```toml
[physics]
plasma_eos = true

[execution]
backend = "cuda"
fused = false
```

`true` enables the single-temperature LTE Saha-Boltzmann model;
`false` selects the ideal-gas EOS without loading a table. The option controls
both initial energy and time integration, independently of the case name.
The combined Ar/H configuration passes this option to both species, including
the Ar preflight stage. The supplied jet configs enable it; the MHD benchmarks
disable it. Ideal jets use neutral Ar and fixed, fully ionized H.
The supplied jet configs use CUDA with `fused = false`; the fused backend
does not yet support the static lookup-table arguments.

With ionization enabled, internal energy includes translation, ionization and bound-level
excitation. Each material solves its own charge neutrality; Ar and H do not
share an electron bath.

The generated `src/data/plasma_eos.npz` covers nucleus number densities
from 1e14 to 1e28 m^-3 and temperatures from 0.001 to 1e5 eV. Lookup is bilinear
in linear number density and temperature. Energy is inverted for temperature;
pressure and adiabatic sound speed follow the same interpolant. States outside
the table trigger a CUDA device assertion, without a per-step host error check. Saved `T` is
in kelvin and `mean_charge` is the average ion charge.
The video reader requires the saved `T` and `material_id` fields.

The downloader fetches Ar I-VI energy levels in eV and angular momenta J directly
from the [NIST ASD levels service](https://physics.nist.gov/PhysRefData/ASD/levels_form.html),
omits ionization-limit rows, and saves energies and weights 2J+1 to
`src/data/argon_levels.json`. The EOS generator keeps levels below the isolated
ionization threshold; higher Ar charge states use ground weights. ASD data can
change, so retain the downloaded JSON and generated EOS table with simulation
results when reproducibility matters. The script contains
the Ar ionization thresholds from [Saloman (2010)](https://srd.nist.gov/jpcrdreprint/1.3337661.pdf)
and the 25 H levels through n=5 from the [NIST Handbook](https://physics.nist.gov/PhysRefData/Handbook/Tables/hydrogentable5.htm).
Generated data stay in the ignored `src/data/` directory. The model omits
radiation, non-LTE kinetics and density-dependent nonideal effects.
The plot reads the existing EOS table and saves a mean-charge map under
`visualization/argon_eos/`. Its half-integer contours separate integer charge
states; the [argon ionization energies](src/eos/ionization.md) list the
thresholds used to generate the EOS.
