#!/usr/bin/env bash
# Entry point of the GPU container. The Azure app runs "bash run_on_gpu.sh 30 3" from a tarball of the main branch.
# The arguments are not used any more: job.json says which stage to run. See run_stage.py.
exec python "$(cd "$(dirname "$0")" && pwd)/run_stage.py"
