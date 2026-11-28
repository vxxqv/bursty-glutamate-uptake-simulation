# Contributing to Temporal clustering and glutamate uptake

Check [open issues](https://github.com/vxxqv/bursty-glutamate-uptake-simulation/issues) before filing a report. For a bug, include the version or commit, your environment, the command you ran, and the output you expected. A small example that others can run is especially useful.

Create a feature or fix branch and run the checks from the repository root in a clean Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

In your pull request, describe the change, link any relevant issue, and list the checks you ran. If a change affects a result, state which result, identify the inputs, and explain how you verified it. See [Verification and examples](docs/verification.md) for project-specific guidance.

Describe output as a simulation. Include the configuration and assumptions when comparing curves.

Follow the [Code of Conduct](CODE_OF_CONDUCT.md), and report security issues through the [Security Policy](SECURITY.md).
