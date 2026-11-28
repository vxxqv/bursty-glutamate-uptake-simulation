# Verify the project and inspect an example

## Install and check

From the repository root, use Python 3.12. A fresh virtual environment keeps the check independent of other projects.

```bash
python -m venv .venv
# macOS or Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The test suite exercises the Python model and its numerical invariants. Keep the configured input and output paths with any result you share.

## Example

Run `python -m glutamate_uptake` from the repository root and compare the output with the README example.

Describe output as a simulation. Include the configuration and assumptions when comparing curves.

For the full workflow and project context, see the [README](../README.md).
