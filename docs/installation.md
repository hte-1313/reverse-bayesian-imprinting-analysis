
---
title: Installation
description: Install and configure Reverse Bayesian Imprinting Analysis for scientific computing and mathematical modelling.
---

# Installation

This guide explains how to install Reverse Bayesian Imprinting
Analysis (RBIA), configure a scientific computing environment
and verify that the library is functioning correctly.

## System requirements

| Requirement | Minimum |
|---|---|
| Python | 3.10 |
| NumPy | 1.26 |
| Package manager | pip |
| Git | Required for direct GitHub installation |

The recorded continuous integration workflow verifies RBIA
on Linux using Python 3.10, 3.11, 3.12 and 3.13.

Independent Windows and macOS compatibility verification
remains a development objective.

!!! info "Lightweight implementation"

    NumPy is the only required third-party runtime dependency.
    Additional scientific and development dependencies are optional.

---

## Install RBIA

### Direct installation from GitHub

The current development version can be installed directly
from the public GitHub repository.

```bash
python -m pip install git+https://github.com/hte-1313/reverse-bayesian-imprinting-analysis.git
```

Git must be installed on your computer for this method.

!!! note "Distribution status"

    RBIA is currently distributed through GitHub.

    Formal PyPI publication is planned. Until publication
    is confirmed, use the GitHub installation command above.

---

## Recommended Python environment

Using a dedicated virtual environment prevents dependency
conflicts with other Python projects.

### Create a virtual environment

```bash
python -m venv rbia-env
```

### Activate the environment

=== "Windows PowerShell"

    ```powershell
    .\rbia-env\Scripts\Activate.ps1
    ```

=== "Windows Command Prompt"

    ```bat
    rbia-env\Scripts\activate.bat
    ```

=== "Linux / macOS"

    ```bash
    source rbia-env/bin/activate
    ```

### Update pip

```bash
python -m pip install --upgrade pip
```

### Install the library

```bash
python -m pip install git+https://github.com/hte-1313/reverse-bayesian-imprinting-analysis.git
```

---

## Install from source

Researchers and developers may prefer to maintain a local
copy of the complete RBIA repository.

### Clone the repository

```bash
git clone https://github.com/hte-1313/reverse-bayesian-imprinting-analysis.git
cd reverse-bayesian-imprinting-analysis
```

### Install the package

```bash
python -m pip install .
```

### Editable development installation

```bash
python -m pip install -e ".[dev]"
```

Editable installation allows changes to the local Python
source files to be reflected in subsequent Python sessions
without reinstalling the package.

---

## Optional scientific dependencies

RBIA separates runtime requirements from additional
verification and research tools.

| Dependency group | Purpose |
|---|---|
| `dev` | Software development, testing and package construction |
| `audit` | Independent high-precision numerical verification |
| `empirical` | External empirical evaluation and statistical benchmarking |

Run the following commands from the cloned repository.

=== "Development"

    ```bash
    python -m pip install -e ".[dev]"
    ```

=== "Numerical audits"

    ```bash
    python -m pip install -e ".[audit]"
    ```

=== "Empirical research"

    ```bash
    python -m pip install -e ".[empirical]"
    ```

=== "Complete research environment"

    ```bash
    python -m pip install -e ".[dev,audit,empirical]"
    ```

---

## Verify installation

After installation, run:

```bash
python -m pip show rbia
```

This displays the installed package metadata, including
the version and installation location.

### Verify the public interface

```python
from rbia import (
    ImprintModel,
    bootstrap_brier_score,
    equivalent_histories,
    exponential_means,
    fit_temperature,
    posterior_credible_set,
    posterior_entropy,
    prior_sensitivity,
    simulate,
    temperature_scale,
)

print("RBIA imported successfully.")
```

Expected output:

```text
RBIA imported successfully.
```

### Verify software version

```python
from importlib.metadata import version

print("RBIA:", version("rbia"))
```

### Verify numerical environment

```python
import platform
import sys

import numpy as np

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Platform:", platform.platform())
```

These details should be recorded when conducting
reproducible computational research.

---

## Test the mathematical inference engine

The following minimal example verifies that the
Bayesian inference engine can produce posterior
probabilities.

```python
import numpy as np

from rbia import ImprintModel

model = ImprintModel(
    means=[[0.0], [2.0]],
    noise=1.0,
    prior=[0.5, 0.5],
    names=["History A", "History B"],
)

observations = np.array([
    [0.0],
    [1.0],
    [2.0],
])

posterior = model.predict_proba(observations)

print(posterior.round(6))

assert np.allclose(
    posterior.sum(axis=1),
    1.0,
)

print("Posterior normalisation verified.")
```

Expected output:

```text
[[0.880797 0.119203]
 [0.5      0.5     ]
 [0.119203 0.880797]]

Posterior normalisation verified.
```

This example checks basic model execution and posterior
normalisation. It is not a replacement for the complete
numerical verification suite.

---

## Run automated verification

From the cloned repository, install the development
and numerical audit dependencies:

```bash
python -m pip install -e ".[dev,audit]"
```

### Regression tests

```bash
python -m pytest
```

### Statement and branch coverage

```bash
python -m pytest --cov=rbia --cov-branch --cov-report=term-missing
```

### Static code analysis

```bash
ruff check .
```

### Numerical audit

```bash
python benchmarks/numerical_audit.py
```

### Synthetic recovery experiment

```bash
python examples/synthetic_recovery.py
```

### Empirical evaluation

```bash
python -m pip install -e ".[empirical]"
python benchmarks/empirical_audit.py
```

The empirical benchmark evaluates classification and
predictive performance under its recorded experimental
protocol.

Successful execution does not independently establish
the validity of real-world historical reconstruction.

[Verification report](verification.md){ .md-button }
[Empirical evaluation](empirical.md){ .md-button }

---

## Reproducible installation

The main development branch may change as RBIA evolves.

To reproduce a specific software revision, install
from an exact Git commit.

For example, the following command installs the recorded
bootstrap optimisation commit:

```bash
python -m pip install "git+https://github.com/hte-1313/reverse-bayesian-imprinting-analysis.git@0df9665d430a6ac79141af9b46533994781307a1"
```

For academic research, record:

- Exact repository commit or formal release.
- Python version.
- NumPy version.
- Optional dependency versions.
- Operating system and hardware.
- Random seeds.
- Historical model parameters.
- Input data and preprocessing procedures.

The installed dependency environment can be recorded using:

```bash
python -m pip freeze > requirements-lock.txt
```

A frozen dependency list supports reproducibility but
does not guarantee identical numerical behaviour across
different platforms.

---

## Updating RBIA

To update to the latest development version:

```bash
python -m pip install --upgrade git+https://github.com/hte-1313/reverse-bayesian-imprinting-analysis.git
```

If the package version has not changed, pip may retain
the existing installation. To explicitly reinstall RBIA
from the current repository revision:

```bash
python -m pip install --force-reinstall --no-deps git+https://github.com/hte-1313/reverse-bayesian-imprinting-analysis.git
```

For local source installations:

```bash
git pull
python -m pip install .
```

Avoid updating a research environment during an
experiment unless the software changes are documented.

---

## Troubleshooting

### ModuleNotFoundError

If Python reports:

```text
ModuleNotFoundError: No module named 'rbia'
```

Confirm that the package is installed in the same
Python environment used to execute your program.

```bash
python -m pip show rbia
```

If necessary, reinstall RBIA using the GitHub
installation command.

### Unsupported Python version

Check your installed Python version:

```bash
python --version
```

RBIA requires Python 3.10 or newer.

### Git is unavailable

Check whether Git is installed:

```bash
git --version
```

Git is available from:

https://git-scm.com/

Alternatively, download the repository source archive,
extract it and install the package from its root directory.

### Dependency conflicts

Create a fresh virtual environment and reinstall RBIA
rather than modifying an unrelated scientific environment.

### Numerical or statistical errors

Check that:

- Input arrays have compatible dimensions.
- Measurement standard deviations are positive.
- Prior weights are nonnegative.
- At least one prior weight is positive.
- Missing observations are represented using `np.nan`.
- Infinite numerical inputs are not supplied.
- Historical model parameters are scientifically justified.

See the [API reference](api.md) for detailed input
requirements and numerical limitations.

### Report an issue

If an installation or computational problem persists,
submit a reproducible report through the GitHub issue tracker.

[Report an issue](https://github.com/hte-1313/reverse-bayesian-imprinting-analysis/issues){ .md-button }

Include the software version, environment details,
error message and a minimal reproducible example.

Do not include confidential data or credentials.

---

## Next steps

<div class="grid cards" markdown>

-   **Quick Start**

    ---

    Construct your first historical forward model and
    calculate Bayesian posterior probabilities.

    [Read the quick-start guide](quickstart.md)

-   **Mathematical Foundations**

    ---

    Explore the formal mathematics underlying the
    RBIA inference framework.

    [Explore mathematics](theory.md)

-   **Python API**

    ---

    Review functions, parameters, return values
    and modelling assumptions.

    [Read API documentation](api.md)

-   **Scientific Verification**

    ---

    Examine numerical verification, empirical results
    and statistical limitations.

    [Explore verification](verification.md)

</div>

---

**Reverse Bayesian Imprinting Analysis (RBIA)**

Experimental scientific software distributed under
the BSD 3-Clause licence.
