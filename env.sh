# Source this in every new shell before running experiments:   source env.sh
# Activates .venv, loads the API keys and selects headless rendering on Linux.
_FADAP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
if [ ! -f "$_FADAP_ROOT/.venv/bin/activate" ]; then
    echo "No .venv here yet. Run: bash setup.sh" >&2
    return 1 2>/dev/null || exit 1
fi
. "$_FADAP_ROOT/.venv/bin/activate"
[ -f "$_FADAP_ROOT/.secrets/keys.sh" ] && . "$_FADAP_ROOT/.secrets/keys.sh"
# MuJoCo needs an off-screen renderer on a Linux machine without a display.
if [ "$(uname -s)" = "Linux" ] && [ -z "${MUJOCO_GL:-}" ]; then export MUJOCO_GL=egl; fi
cd "$_FADAP_ROOT"
