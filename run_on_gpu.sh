#!/usr/bin/env bash
# Entry point of the GPU container. The Azure app runs "bash run_on_gpu.sh 30 3" from a tarball of the main branch.
# The arguments are not used any more: job.json says which stage to run. See run_stage.py.
# chain.py runs that job, then every job with a new id that appears on the main branch, without a restart of the container.
exec python "$(cd "$(dirname "$0")" && pwd)/chain.py"
