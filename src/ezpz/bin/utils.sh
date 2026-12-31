#!/bin/bash
# @file utils.sh
# @brief `ezpz` helper script with functions to make life ez.
# @description
#     This file provides multiple helper functions, all prefixed with "ezpz_"
#      - `ezpz_setup_job`
#      - `ezpz_setup_python`
#      - ...

# --- Strict Mode & Options ---
# Exit immediately if a command exits with a non-zero status.
# Treat unset variables as an error when substituting.
# The return value of a pipeline is the status of the last command to exit
# with a non-zero status, or zero if no command exited with a non-zero status.
# set -euo pipefail
#
EZPZ_SHELL_TYPE="$(basename "${SHELL}")"

if [[ "${EZPZ_SHELL_TYPE}" == "bash" ]]; then
	# Allow aliases to be expanded (needed for `launch` alias)
	shopt -s expand_aliases
fi

###############################################
# Helper functions for printing colored text
###############################################
if [[ -n "${NO_COLOR:-}" || -n "${NOCOLOR:-}" || "${COLOR:-}" == 0 || "${TERM}" == "dumb" ]]; then
	RESET=''
	BLACK=''
	RED=''
	BRIGHT_RED=''
	GREEN=''
	BRIGHT_GREEN=''
	YELLOW=''
	BRIGHT_YELLOW=''
	BLUE=''
	BRIGHT_BLUE=''
	MAGENTA=''
	BRIGHT_MAGENTA=''
	CYAN=''
	BRIGHT_CYAN=''
	WHITE=''
	BRIGHT_WHITE=''
else
	# --- Color Codes ---
	# Usage: printf "${RED}This is red text${RESET}\n"
	RESET='\e[0m'
	# BLACK='\e[1;30m' # Avoid black text
	RED='\e[1;31m'
	BRIGHT_RED='\e[1;91m'
	GREEN='\e[1;32m'
	BRIGHT_GREEN='\e[1;92m'
	YELLOW='\e[1;33m'
	BRIGHT_YELLOW='\e[1;93m'
	BLUE='\e[1;34m'
	BRIGHT_BLUE='\e[1;94m'
	MAGENTA='\e[1;35m'
	BRIGHT_MAGENTA='\e[1;95m'
	CYAN='\e[1;36m'
	BRIGHT_CYAN='\e[1;96m'
	WHITE='\e[1;37m'        # Avoid white on light terminals
	BRIGHT_WHITE='\e[1;97m' # Added for emphasis
fi

# --- tiny helpers (safe in bash + zsh) ---------------------------------------
ezpz_is_sourced() { [[ "${BASH_SOURCE[0]:-}" != "${0}" ]]; }

ezpz_has() { command -v "$1" >/dev/null 2>&1; }

ezpz_realpath() {
	# realpath isn't always there (mac, minimal images)
	# if ezpz_has realpath; then realpath "$1"; else python3 -c 'import os,sys;print(os.path.abspath(sys.argv[1]))' "$1"; fi
	# p
	python3 -c 'import os,sys;print(os.path.abspath(sys.argv[1]))' "$1"
}

ezpz_require_file() {
	local fp="$1" what="${2:-file}"
	[[ -n "${fp}" && -f "${fp}" ]] || {
		log_message ERROR "${what} not found: ${fp}"
		return 1
	}
}

ezpz_ensure_micromamba_hook() {
	local shell_type
	shell_type="$(basename "${SHELL:-bash}")"
	eval "$(micromamba shell hook --shell "${shell_type}")"
}

# --- Helper Functions ---

# Set the default log level to INFO if the
# environment variable isn't already set.
EZPZ_LOG_LEVEL="${EZPZ_LOG_LEVEL:-INFO}"
export EZPZ_LOG_LEVEL

###########################################################################
# Run Lmod's `module` with `nounset` temporarily disabled.
#
# Lmod's own init reads $ZSH_EVAL_CONTEXT, which is unbound under bash.
# If the CALLER's script uses `set -u` (a completely reasonable thing to
# do), the very first `module load` inside this file aborts the job with
#
#   /usr/share/lmod/lmod/init/bash: line 211: ZSH_EVAL_CONTEXT: unbound variable
#
# and it dies mid-setup, after the frameworks module has already printed
# its banner -- so the failure looks like an ezpz or ALCF problem rather
# than a shell-option interaction. Reported from a MORPH job on Aurora
# (8773348) and hit independently on Sunspot (12473855).
#
# This is a wrapper FUNCTION named `module`, so it intercepts every
# existing `module ...` call in this file without touching any of them,
# and it restores the caller's `set -u` afterwards rather than silently
# leaving nounset off for the rest of their script.
###########################################################################
_ezpz_module() {
	local _had_u=0 _rc=0
	case "$-" in
	*u*) _had_u=1 ;;
	esac
	set +u
	# NOTE: use `type -w`/command lookup, NOT `declare -F`. In zsh
	# `declare -F nosuchfn` SUCCEEDS for a function that does not exist,
	# so a `declare -F`-guarded rename silently never happens and this
	# wrapper then calls a missing _ezpz_real_module. That broke
	# ezpz_setup_env on Sunspot and Aurora (both zsh) while working on
	# Polaris (bash).
	if _ezpz_have_fn _ezpz_real_module; then
		_ezpz_real_module "$@"
		_rc=$?
	elif [[ -n "${LMOD_CMD:-}" ]]; then
		# No pre-existing shell function (e.g. a non-login shell that
		# only sourced Lmod's init): drive lmod directly.
		eval "$("${LMOD_CMD}" bash "$@")"
		_rc=$?
	else
		log_message WARN "no \`module\` command available; skipping: module $*"
		_rc=127
	fi
	[[ "${_had_u}" -eq 1 ]] && set -u
	return "${_rc}"
}

# Portable "is this a shell function?" -- works in bash AND zsh.
# `declare -F` is unreliable here: zsh returns success for names that do
# not exist.
_ezpz_have_fn() {
	if [ -n "${ZSH_VERSION:-}" ]; then
		# zsh: $functions is an associative array of defined functions.
		# shellcheck disable=SC2154,SC2296
		eval '[[ -n "${functions[$1]:-}" ]]'
	else
		[[ "$(type -t "$1" 2>/dev/null)" == function ]]
	fi
}

# Rename Lmod's own `module` function to _ezpz_real_module (once), then
# shadow `module` with the nounset-safe wrapper above. Guarded so
# re-sourcing this file does not wrap the wrapper.
#
# CRITICAL: only define the shim when Lmod is ACTUALLY available. Defining
# `module` unconditionally makes `command -v module` succeed on machines
# and shells where Lmod was never initialised, so existing guards like
#     command -v module >/dev/null 2>&1 && module list
# stop skipping and instead take a branch that returns 127 -- converting a
# correctly-skipped module listing into a setup failure (fatal under
# `set -e`, or when the guarded call is a function's last command).
if _ezpz_have_fn module && ! _ezpz_have_fn _ezpz_real_module; then
	if [ -n "${ZSH_VERSION:-}" ]; then
		# shellcheck disable=SC2154,SC2296
		eval "_ezpz_real_module() { ${functions[module]} }"
	else
		eval "_ezpz_real_module() $(declare -f module | tail -n +2)"
	fi
fi
if _ezpz_have_fn _ezpz_real_module || [ -n "${LMOD_CMD:-}" ]; then
	module() { _ezpz_module "$@"; }
fi

# Numeric verbosity rank for EZPZ_LOG_LEVEL filtering. Messages below the
# configured threshold are dropped. Ranks: DEBUG=10 INFO=20 WARN=30 ERROR=40
# FATAL=50. An unrecognised value disables filtering (logs everything).
_ezpz_log_rank() {
	case "$(printf '%s' "${1:-}" | tr '[:lower:]' '[:upper:]')" in
	D | DEBUG) echo 10 ;;
	I | INFO | '') echo 20 ;;
	W | WARN | WARNING) echo 30 ;;
	E | ERROR) echo 40 ;;
	F | FATAL) echo 50 ;;
	*) echo 0 ;;
	esac
}

log_message() {
	local level="$1"
	shift || true
	local string="$*"
	local date log_level log_msg
	local msg_rank threshold_rank
	msg_rank="$(_ezpz_log_rank "${level}")"
	threshold_rank="$(_ezpz_log_rank "${EZPZ_LOG_LEVEL}")"
	# Unrecognised EZPZ_LOG_LEVEL (rank 0) disables filtering; err on the
	# side of emitting rather than silently swallowing diagnostics.
	if [ "${threshold_rank}" -gt 0 ] && [ "${msg_rank}" -lt "${threshold_rank}" ]; then
		return 0
	fi

	date="$(ezpz_get_tstamp)"
	log_level="${level:-$EZPZ_LOG_LEVEL}"

	case "${log_level}" in
	D | DEBUG) log_level="${CYAN}D${RESET}" ;;
	I | INFO) log_level="${GREEN}I${RESET}" ;;
	W | WARN | WARNING) log_level="${YELLOW}W${RESET}" ;;
	E | ERROR) log_level="${RED}E${RESET}" ;;
	F | FATAL) log_level="${RED}F${RESET}" ;;
	*) log_level="${GREEN}I${RESET}" ;;
	esac

	log_msg="[${date}][${log_level}][${BASH_SOURCE[1]}:${BASH_LINENO[0]}] ${string}"
	# Write to STDERR — not stdout. Many helpers in this file use
	# `value=$(some_helper)` patterns, and any log_message emitted inside
	# `some_helper` would otherwise be captured into `value` along with
	# the intended return string. Example failure pre-fix: in
	# `ezpz_get_venv_dir`, a "Found python root at: ..." log line ended
	# up concatenated onto the venv path (which then propagated to a
	# literal mkdir of a directory named after the log line). Sending
	# logs to stderr keeps them visible in the terminal while making
	# them invisible to `$(...)`.
	printf "%b\n" "${log_msg}" >&2
}

# --- Global Variables ---
# These are determined dynamically or expected from the environment
# HOSTNAME="$(hostname)"
PBS_ENV_FILE="${HOME}/.pbsenv"
SLURM_ENV_FILE="${HOME}/.slurmenv"
WORKING_DIR="" # Determined in utils_main

# --- Debugging and No-Op ---
# Check if running in DEBUG=1 mode.
# Usage: DEBUG=1 source utils_modern.sh
if [[ -n "${DEBUG:-}" ]]; then
	log_message DEBUG "!! RUNNING IN DEBUG MODE !!"
	set -x # Print command traces before executing command.
fi

# Print (but DO NOT EXECUTE !!) each command that would be run.
# Usage: NOOP=1 source utils_modern.sh
if [[ -n "${NOOP+x}" ]]; then
	log_message WARN "!! RUNNING IN NOOP MODE (Dry Run) !!"
	set -o noexec # Read commands but do not execute them.
fi

# Deprecated: kept for backward compatibility with shell setups that source
# this file. `ezpz kill --all-nodes` is the maintained implementation.
ezpz_kill_mpi() {
	printf '%s\n' "ezpz_kill_mpi is deprecated; use 'ezpz kill --all-nodes' instead." >&2
	if command -v ezpz >/dev/null 2>&1; then
		ezpz kill --all-nodes
	else
		echo "ezpz CLI not found on PATH; nothing to do" >&2
		return 1
	fi
}

# Use the first `n` lines from `PBS_NODEFILE` to create a new hostfile
ezpz_head_n_from_pbs_nodefile() {
	if [[ "$#" -ne 1 ]]; then
		log_message ERROR "Usage: $0 <NHOSTS>"
		return 1
	fi
	local _num_nodes="$1"
	if [[ -z "${PBS_NODEFILE}" ]]; then
		log_message ERROR "${RED}PBS_NODEFILE is not set. Cannot tail nodefile.${RESET}"
		return 1
	fi
	if [[ ! -f "${PBS_NODEFILE}" ]]; then
		log_message ERROR "${RED}PBS_NODEFILE does not exist: ${PBS_NODEFILE}${RESET}"
		return 1
	fi
	_of="nodefile-0-${_num_nodes}"
	head -n "${_num_nodes}" "${PBS_NODEFILE}" >"${_of}" && wc -l "${_of}"
}

# Function to use the last `n` lins from `PBS_NODEFILE` to create a new hostfile.
ezpz_tail_n_from_pbs_nodefile() {
	if [[ "$#" -ne 1 ]]; then
		log_message ERROR "Usage: $0 <NHOSTS>"
		return 1
	fi
	local _num_nodes="$1"
	[[ -n "${PBS_NODEFILE:-}" ]] || {
		log_message ERROR "${RED}PBS_NODEFILE is not set. Cannot tail nodefile.${RESET}"
		return 1
	}
	ezpz_require_file "${PBS_NODEFILE}" "PBS_NODEFILE" || return 1

	local total _of
	total="$(wc -l <"${PBS_NODEFILE}")"
	_of="nodefile-$((total - _num_nodes))-${total}"
	tail -n "${_num_nodes}" "${PBS_NODEFILE}" >"${_of}" && wc -l "${_of}"
}

# @description Get name of shell.
# Strip off `/bin/` substr from "${SHELL}" env var and return this string.
#
# @example
#    $ echo "${SHELL}"
#    /bin/zsh
#    $ ezpz_get_shell_name
#    zsh
ezpz_get_shell_name() {
	basename "${SHELL}"
}

# @description Get current timestamp.
# Format: `YYYY-MM-DD-HHMMSS`
#
# @example
#    local timestamp
#    timestamp=$(ezpz_get_tstamp)
#    echo "${timestamp}"
#
# @output
#    The current timestamp string
ezpz_get_tstamp() {
	date "+%Y-%m-%d-%H%M%S"
}

# --- PBS Related Functions ---

# -----------------------------------------------------------------------------
# @brief Prints information about running PBS jobs owned by the current user.
# @description prints 1 line for each running job owned by $USER
#    each line of the form:
#
#    <jobid> <elapsed_time> <node0> <node1> <node2> ...
#
#
#    Parses `qstat` output to show Job ID, elapsed time, and assigned nodes.
#
#    Note: This function relies on the specific output format of `qstat -n1rw`
#          and uses `sed`, `tr`, `awk`, and `grep` for parsing. Changes in
#          `qstat` output might break this function. Consider using `qstat -f -F json`
#          or `qstat -x` (XML) and a proper parser (like `jq` or `xmlstarlet`)
#          if available and more robustness is needed.
#
# @example:
#   ezpz_qsme_running
#
# @output:
#      <jobid0> <elapsed_time0> <node0> <node1> ...
#      <jobid1> <elapsed_time1> <nodeA> <nodeB> ...
#
#    Outputs:
#      Lines describing running jobs, one job per line. Format: <jobid> <nodes...>
#      Returns 1 if qstat command is not found.
# -----------------------------------------------------------------------------
ezpz_qsme_running() {
	# Check if qstat exists
	if ! command -v qstat &>/dev/null; then
		log_message ERROR "'qstat' command not found. Cannot list PBS jobs."
		return 1
	fi
	# -u "${USER}": Filter for the current user.
	# -n1: Show nodes assigned to the job on the first line.
	# -r: Show running jobs.
	# -w: Wide format.
	qstat -u "${USER}" -n1rw |
		sed -e "s/\/0\*208/\ /g" | # Remove CPU/core counts like /8*16
		tr "+|." "\ " |            # Replace '+', '|', '.' with spaces
		awk '{
            a = "";
            # Fields from 13 onwards are node names in this specific format
            for (i = 13; i <= NF; i++) {
                a = a " " $i;
            }
        # Print the first field (Job ID) and the rest of the line
        print $1 a
    }' |
		grep -vE 'aurora-pbs|Req|Job|-----' # Filter out headers / separators
}

# -----------------------------------------------------------------------------
# @description Identify jobid containing "$(hostname)"
# from all active (running) jobs owned by the $USER.
#
# @example
#    Look for `$(hostname)` in output from `ezpz_qsme_running`, and print the first
#    column
#
#     |   jobid   |   host0  |   host1   |  host2   |
#     |:---------:|:--------:|:---------:|:--------:|
#     |  jobid0   |  host00  |  host10   |  host20  |
#     |  jobid1   |  host01  |  host11   |  host21  |
#     |  jobid2   |  host02  |  host12   |  host22  |
# ezpz_get_jobid_from_hostname() {
#     # jobid=$(ezpz_qsme_running | sed 's/\/.*\ /\ /g' | sed 's/\/.*//g' | grep "$(hostname | sed 's/\..*//g')" | awk '{print $1}')
#     jobid=$(ezpz_qsme_running | grep "^[0-9]" | grep "$(hostname)" | awk '{print $1}')
#     echo "${jobid}"
# }

# -----------------------------------------------------------------------------
# Get the PBS Job ID associated with the current hostname.
# It identifies the job by finding the current hostname in the list of nodes
# assigned to the user's running jobs obtained via `ezpz_qsme_running`.
#
# Relies on:
#   - `ezpz_qsme_running`
#
# Usage:
#   local jobid
#   jobid=$(ezpz_get_jobid_from_hostname)
#   if [[ -n "${jobid}" ]]; then
#       printf "Current host is part of Job ID: %s\n" "${jobid}"
#   fi
#
# Example:
#    Look for `$(hostname)` in output from `ezpz_qsme_running`, and print the first
#    column
#
#     |   jobid   |   host0  |   host1   |  host2   |
#     |:---------:|:--------:|:---------:|:--------:|
#     |  jobid0   |  host00  |  host10   |  host20  |
#     |  jobid1   |  host01  |  host11   |  host21  |
#     |  jobid2   |  host02  |  host12   |  host22  |
#
# Outputs:
#   The PBS Job ID if the current hostname is found in a running job's node list.
#   An empty string otherwise. Returns 1 if `ezpz_qsme_running` fails.
# -----------------------------------------------------------------------------
ezpz_get_jobid_from_hostname() {
	local jobid=""
	local running_jobs_output
	# Capture output or handle error
	if ! running_jobs_output=$(ezpz_qsme_running); then
		return 1 # Propagate error from ezpz_qsme_running
	fi

	# Grep for lines starting with a digit (likely Job IDs)
	# Then grep for the current hostname
	# Awk prints the first field (Job ID)
	# Use grep -m 1 to stop after the first match for efficiency
	jobid=$(echo "${running_jobs_output}" | grep "^[0-9]" | grep -m 1 "$(hostname)" | awk '{print $1}')
	echo "${jobid}"
}

#######################
# Unset all:
#
# - `PBS_*`
# - {host,HOST}file
#
# environment variables
#######################
ezpz_reset_pbs_vars() {
	wd="${PBS_O_WORKDIR:-${WORKING_DIR:-$(pwd)}}"
	vars=($(printenv | grep -iE "^PBS" | tr "=" " " | awk '{print $1}'))
	for v in ${vars[@]}; do echo "Unsetting $v" && unset -v "${v}"; done
	export PBS_O_WORKDIR="${wd}"
}

ezpz_show_env() {
	log_message INFO "Current environment:"
	log_message INFO "Loaded modules:"
	if command -v module &>/dev/null; then
		module list
	else
		log_message WARN "lmod 'module' not found. Skipping module list."
	fi
	vars=(
		"CONDA_PREFIX"
		"CONDA_DEFAULT_ENV"
		"CONDA_NAME"
		"VENV_DIR"
		"VIRTUAL_ENV"
		"PYTHON_EXEC"
		"PBS_JOBID"
		"PBS_NODEFILE"
		"HOSTFILE"
		"NGPUS"
		"NHOSTS"
		"NTILE_PER_HOST"
		"WORLD_SIZE"
	)
	log_message INFO "Showing important environment variables:"
	printenv | grep -E "($(
		IFS='|'
		echo "${vars[*]}"
	))"
}

ezpz_reset() {
	log_message INFO "Current environment before reset:"
	log_message INFO "$(ezpz_show_env)"

	if command -v module &>/dev/null; then
		log_message INFO "Unloading all loaded modules..."
		module reset
	else
		log_message WARN "lmod 'module' not found. Skipping module purge."
	fi

	if [[ -n "${VIRTUAL_ENV:-}" ]]; then
		log_message INFO "Deactivating virtual environment at: ${VIRTUAL_ENV}"
		deactivate
	else
		log_message WARN "No virtual environment is active."
		log_message INFO "Skipping virtual environment deactivation step."
	fi

	if [[ -n "${CONDA_PREFIX:-}" ]]; then
		log_message INFO "Deactivating conda environment at: ${CONDA_PREFIX}"
		if command -v conda &>/dev/null; then
			conda deactivate
		fi
	else
		log_message WARN "No conda environment is active."
		log_message INFO "Skipping conda environment deactivation step."
	fi

	# if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
	#     log_message ERROR "No virtual environment or conda environment is active. Please activate one before installing ezpz."
	#     return 1
	# fi
	vars=(
		"ezlaunch"
		"CONDA_DEFAULT_ENV"
		"CONDA_NAME"
		"CONDA_PREFIX"
		"CONDA_SHLVL"
		"DEFAULT_PYTHON_VERSION"
		"DIST_LAUNCH"
		"EZPZ_LOG_LEVEL"
		"GPU_TYPE"
		"HOSTFILE"
		"HOSTS"
		"HOSTS_ARR"
		"JOBENV_FILE"
		"LAUNCH"
		"NGPU_PER_HOST"
		"NGPU_PER_TILE"
		"NGPUS"
		"NHOSTS"
		"NTILE_PER_HOST"
		"PYTHONPATH"
		"PYTHON_EXEC"
		"PYTHON_ROOT"
		"VENV_DIR"
		"VIRTUAL_ENV"
		"VIRTUAL_ENV_PROMPT"
		"WORLD_SIZE"
		"WORKING_DIR"
		# "RESET"
		# "RED"
		# "BRIGHT_RED"
		# "GREEN"
		# "BRIGHT_GREEN"
		# "YELLOW"
		# "BRIGHT_YELLOW"
		# "BLUE"
		# "BRIGHT_BLUE"
		# "MAGENTA"
		# "BRIGHT_MAGENTA"
		# "CYAN"
		# "BRIGHT_CYAN"
		# "WHITE"
		# "BRIGHT_WHITE"
	)
	for v in "${vars[@]}"; do
		echo "Unsetting ${v}"
		unset -v "${v}"
	done
	log_message INFO "ezpz_reset completed!"
}

######################################
# ezpz_get_pbs_nodefile_from_hostname
#
# Return path to PBS_NODEFILE corresponding to the jobid that was identified as
# containing the (currently active, determined by `$(hostname)`) host.
#
# Example:
# --------
# Look for $(hostname) in output from `ezpz_qsme_running`
#
#  |   jobid   |   host0  |   host1   |  host2   |
#  |:---------:|:--------:|:---------:|:--------:|
#  |  jobid0   |  host00  |  host10   |  host20  |
#  |  jobid1   |  host01  |  host11   |  host21  |
#  |  jobid2   |  host02  |  host12   |  host22  |
#
# then, once we've identified the `jobid` containing `$(hostname)`, we can use
# that to reconstruct the path to our jobs' `PBS_NODEFILE`, which is located at
#
#     ```bash
#     /var/spool/pbs/aux/${jobid}
#     ````
######################################
ezpz_get_pbs_nodefile_from_hostname() {
	jobid=$(ezpz_get_jobid_from_hostname)
	if [[ -n "${jobid}" ]]; then
		match=$(/bin/ls /var/spool/pbs/aux/ | grep "${jobid}")
		hostfile="/var/spool/pbs/aux/${match}"
		if [[ -f "${hostfile}" ]]; then
			export PBS_NODEFILE="${hostfile}"
			_pbs_jobid=$(echo "${PBS_NODEFILE}" | tr "/" " " | awk '{print $NF}')
			export PBS_JOBID="${_pbs_jobid}"
			echo "${hostfile}"
		fi
	fi
}

ezpz_save_dotenv() {
	if [[ "$#" -ne 1 ]]; then
		estr="[error]"
		# echo "Expected exactly one argument, specifying outputdir. Received $#"
		log_message ERROR "${RED}${estr}${RESET} Expected one argument (outdir). Received: ${#}"
	else
		outdir="$1"
		mkdir -p "${outdir}"
		if ! command -v module &>/dev/null; then
			log_message WARN "lmod 'module' not found. Skipping module list save."
			return 0
		fi
		module list
		dotenv_file="${outdir}/.env"
		log_message INFO "Saving environment to ${dotenv_file}"
		printenv | grep -v "LS_COLORS" >"${dotenv_file}"
		export DOTENV_FILE="${dotenv_file}"
	fi
}

# Function to activate (or create, if not found) a conda environment using
# [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)
#
# - Usage: `activate_or_create_micromamba_env <envdir> [<python_version>]`
# - Parameters:
#   - `<envdir>`: Directory to look for the conda environment.
#   - `[<python_version>]`: Optional Python version to use for the environment.
#     If not specified, it defaults to the value of `${DEFAULT_PYTHON_VERSION:-3.11}`.
ezpz_activate_or_create_micromamba_env() {
	if ! command -v micromamba &>/dev/null; then
		log_message INFO "micromamba not found. Installing micromamba..."
		ezpz_install_micromamba || {
			log_message INFO "Failed to install micromamba. Please ensure you have curl installed."
			return 1
		}
	fi
	if [[ "$#" -eq 2 ]]; then
		log_message INFO "Received two arguments: envdir=$1, python_version=$2"
		envdir="$(realpath "$1")"
		python_version="$2"
	elif [[ "$#" -eq 1 ]]; then
		log_message INFO "Received one argument: envdir=$1"
		envdir="$(realpath "$1")"
		python_version="${DEFAULT_PYTHON_VERSION:-3.11}"
	else
		log_message INFO "Usage: $0 <envdir> [<python_version>]"
		log_message INFO "If no python version is specified, it defaults to ${DEFAULT_PYTHON_VERSION:-3.11}."
		return 1
	fi

	# Initialize shell for micromamba
	shell_type="$(basename "${SHELL}")"
	eval "$(micromamba shell hook --shell "${shell_type}")"
	# Check if the environment already exists
	if [[ -d "${envdir}" ]] && [[ -n "$(ls -A "${envdir}")" ]]; then
		log_message INFO "Found existing conda environment at ${envdir}. Activating it..."
		micromamba activate "${envdir}" || {
			log_message INFO "Failed to activate existing conda environment at ${envdir}."
			return 1
		}
	else
		log_message INFO "Creating conda environment in: ${envdir}"
		micromamba create --prefix "${envdir}" \
			--yes \
			--verbose \
			--override-channels \
			--channel https://software.repos.intel.com/python/conda/linux-64 \
			--channel conda-forge \
			--strict-channel-priority \
			"python=${python_version}" || {
			log_message INFO "Failed to create conda environment at ${envdir}."
			return 1
		}
		# Activate the newly created environment
		log_message INFO "Activating the conda environment at ${envdir}..."
		micromamba activate "${envdir}" || {
			log_message INFO "Failed to create or activate conda environment at ${envdir}."
			return 1
		}
	fi
}

# Generic function to clone a GitHub repository and build a wheel from it.
# NOTE: THIS HASNT BEEN TESTED YET
# But, something like this should work and could _possibly_ be used as a
# generic replacement instead of having to manually build each library
# one-by-one as we're doing now.
ezpz_build_bdist_wheel_from_github_repo() {
	if [[ "$#" -ne 1 ]]; then
		log_message INFO "Usage: $0 <wheel_name>"
		return 1
	fi
	local repo_url="$1"
	git clone "${repo_url}" && cd "${repo_url##*/}" || return 1
	git submodule sync
	git submodule update --init --recursive
	if [[ -f "requirements.txt" ]]; then
		uv pip install -r requirements.txt
	fi
	if [[ -f "setup.py" ]]; then
		log_message INFO "Building wheel from setup.py..."
		uv pip install --upgrade pip setuptools wheel
		python3 setup.py bdist_wheel
		uv pip install dist/*.whl
	elif [[ -f "pyproject.toml" ]]; then
		log_message INFO "Building wheel from pyproject.toml..."
		python3 -m build --installer=uv
	fi
	uv pip install dist/*.whl || {
		log_message INFO "Failed to install the built wheel."
		return 1
	}
	log_message INFO "Successfully built and installed the wheel from ${repo_url}."
	cd - || return 1
}

# Function to prepare a repository in the specified build directory.
#
# - Usage: prepare_repo_in_build_dir `<build_dir>` `<repo_url>`
#   Where <build_dir> is the directory where the repository will be cloned.
#
# - Example:
#
#   ```bash
#   prepare_repo_in_build_dir build-2025-07-05-203137 "https://github.com/pytorch/pytorch"
#   ```
ezpz_prepare_repo_in_build_dir() {
	# build_dir, repo_url
	if [[ "$#" -ne 2 ]]; then
		log_message INFO "Usage: $0 <build_dir> <repo_url>"
		log_message INFO "Where <build_dir> is the directory where the repository will be cloned."
		return 1
	fi
	local bd
	bd="$(realpath "$1")"
	local src
	src="$2"
	local name
	name="${src##*/}" # Extract the repository name from the URL
	local fp
	fp="${bd}/${name}" # Full path
	if [[ ! -d "${fp}" ]]; then
		log_message INFO "Cloning ${name} from ${src} into ${fp}"
		git clone "${src}" "${fp}" || {
			log_message INFO "Failed to clone ${src}."
			return 1
		}
	else
		log_message INFO "${name} already exists in ${bd}. Skipping clone."
	fi
	cd "${fp}" || {
		log_message INFO "Failed to change directory to ${fp}. Please ensure it exists."
		return 1
	}
	git submodule sync
	git submodule update --init --recursive
	cd - || return 1
}

# Function to check if the wheel file already exists in the build directory.
# - Usage: check_if_already_built `<libdir>`
ezpz_check_if_already_built() {
	# Check if the wheel file already exists in the build directory
	if [[ "$#" -ne 1 ]]; then
		log_message INFO "Usage: $0 libdir"
		return 1
	fi

	local ldir
	ldir="$(realpath "$1")"
	log_message INFO "Checking for existing wheels in ${ldir}/dist..."

	if [[ -d "${ldir}/dist" ]] && [[ -n "$(ls -A "${ldir}/dist")" ]]; then
		log_message INFO "Found existing wheels in ${ldir}/dist:"
		ls "${ldir}/dist"/*.whl
		return 0
	else
		return 1
	fi
}

# function to get name of machine, as lowercase string, based on hostname
# Returns one of:
#  aurora
#  sunspot
#  sophia
#  polaris
#  sirius
#  frontier
#  perlmutter
#  <other hostname>
ezpz_get_machine_name() {
	local mn
	mn="$(hostname | tr '[:upper:]' '[:lower:]')"
	case "${mn}" in
	sophia*) machine="sophia" ;;
	# MUST precede the `uan*` arm below. Sirius login nodes are named
	# `sirius-uan-NNNN` (same `<machine>-uan-N` shape as `aurora-uan-0009`),
	# and only the COMPUTE nodes are `x3*`. Without this arm a login node
	# fell through to `*)` and returned the raw hostname, so every
	# downstream machine test missed -- `ezpz_load_modules` errored with
	# "Supported: aurora, sunspot, polaris" and `ezpz_setup_conda` fell
	# back to installing micromamba, on the node you were sitting on.
	sirius*) machine="sirius" ;;
	x1* | uan* | sunspot*) machine="sunspot" ;;
	x3* | polaris*)
		if [[ "${PBS_O_HOST:-}" == sirius* ]]; then
			machine="sirius"
		else
			machine="polaris"
		fi
		;;
	x4* | aurora*) machine="aurora" ;;
	frontier*) machine="frontier" ;;
	nid* | login*) machine="perlmutter" ;;
	*) machine="${mn}" ;;
	esac
	echo "${machine}"
}

ezpz_check_and_kill_if_running() {
	# Kill the process holding the rendezvous port, if any. Defaults to 29500
	# (torch DDP default); pass an explicit port for custom rendezvous.
	local port="${1:-29500}"
	local running_pids
	running_pids=$(lsof -i:"${port}" -Fp | head -n 1 | sed 's/^p//')
	if [[ -n "${running_pids}" ]]; then
		echo "Caught ${running_pids} on port ${port}" && kill "${running_pids}"
	else
		echo "Not currently running on port ${port}. Continuing!"
	fi
}

ezpz_get_slurm_running_jobid() {
	if [[ -n $(command -v sacct) ]]; then
		jobid=$(sacct --format=JobID,NodeList%-30,state%20 --user "${USER}" -s R | grep -Ev "\.int|\.ext|^JobID|^---" | awk '{print $1}')
		jobid="$(echo "${jobid}" | tr "." " " | awk '{print $1}' | uniq)"
		echo "${jobid}"
	fi
}

ezpz_get_slurm_running_nodelist() {
	# export jobid=$(ezpz_get_slurm_running_jobid | tr "." " " | awk '{print $1}' | uniq)

	if [[ -n $(command -v sacct) ]]; then
		local jobid
		local nodelist
		jobid=$(ezpz_get_slurm_running_jobid)
		nodelist=$(scontrol show job "${jobid}" | grep -E "\ NodeList=" | tr ',' '\n' | tr '-' '\n' | tr -d 'NodeList=nid[]' | sed 's/^/nid/g;s/\ //g')
		echo "${nodelist}"
	fi
}

ezpz_make_slurm_nodefile() {
	if [[ "$#" == 1 ]]; then
		outfile="$1"
	else
		outfile="nodefile-$(ezpz_get_slurm_running_jobid)"
	fi
	ezpz_get_slurm_running_nodelist >"${outfile}"
	# nodelist="$(ezpz_get_slurm_running_nodelist)"
	# log_message INFO "Detected $(echo "${snodelist}" | wc -l) nodes, saving to: ${outfile}"
	# echo "${snodelist}" >"${outfile}"
	echo "${outfile}"
}

ezpz_setup_srun() {
	# if [[ $(hostname) == login* || $(hostname) == nid* ]]; then
	export NHOSTS="${SLURM_NNODES:-1}"
	export NGPU_PER_HOST="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"
	export HOSTFILE="${HOSTFILE:-$(ezpz_make_slurm_nodefile "$@")}"
	export NGPUS="$((NHOSTS * NGPU_PER_HOST))"
	export SRUN_EXEC="srun -l -u --verbose -N${SLURM_NNODES} -n$((SLURM_NNODES * SLURM_GPUS_ON_NODE))"
	# export SRUN_EXEC="srun --gpus ${NGPUS} --gpus-per-node ${NGPU_PER_HOST} -N ${NHOSTS} -n ${NGPUS} -l -u --verbose"
	# else
	#     echo "Skipping ezpz_setup_srun() on $(hostname)"
	# fi
}

ezpz_set_proxy_alcf() {
	#############################################################################
	# ezpz_set_proxy_alcf
	#
	# Set proxy variables for ALCF
	#
	export HTTP_PROXY="http://proxy.alcf.anl.gov:3128"
	export HTTPS_PROXY="http://proxy.alcf.anl.gov:3128"
	export http_proxy="http://proxy.alcf.anl.gov:3128"
	export https_proxy="http://proxy.alcf.anl.gov:3128"
	export ftp_proxy="http://proxy.alcf.anl.gov:3128"
}

ezpz_save_ds_env() {
	############################################################################
	# ezpz_save_ds_env
	#
	# Save important environment variables to .deepspeed_env, which will be
	# forwarded to ALL ranks with DeepSpeed
	############################################################################
	echo "Saving {PATH, LD_LIBRARY_PATH, htt{p,ps}_proxy, CFLAGS, PYTHONUSERBASE} to .deepspeed_env"
	{
		echo "PATH=${PATH}"
		echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}"
		echo "http_proxy=${http_proxy:-}"
		echo "https_proxy=${https_proxy:-}"
		echo "CFLAGS=${CFLAGS}"
		echo "PYTHONUSERBASE=$PYTHONUSERBASE"
	} >.deepspeed_env
}

ezpz_setup_conda_frontier() {
	###########################
	# Setup conda on Frontier
	###########################
	if [[ -z "${CONDA_PREFIX:-}" ]]; then
		module load PrgEnv-gnu/8.5.0
		module load craype-accel-amd-gfx90a
		module load rocm
		micromamba activate /lustre/orion/csc613/scratch/foremans/envs/micromamba/py3.10-torch2.2-rocm5.7
		# module load miniforge3/23.11.0-0
		# eval "$(/autofs/nccs-svm1_sw/frontier/miniforge3/23.11.0-0/bin/conda "shell.$(echo $SHELL | tr '/' ' ' | awk '{print $NF}')" hook)"
		# conda activate pytorch2.2-rocm5.7
	fi
}

ezpz_setup_conda_sunspot() {
	###########################
	# Setup conda on Sunspot
	###########################
	# Save CCL_OP_SYNC across `module load`: the modulefile is outside
	# this repo's control and can set or unset it, silently replacing an
	# explicit caller choice. (The ezpz_load_modules_* helpers get this
	# from _ezpz_load_xpu_modules_preserving_python; these call `module`
	# directly, so they must do it themselves.)
	local _ccl_set=0 _ccl_val=
	if [[ -n "${CCL_OP_SYNC+x}" ]]; then
		_ccl_set=1
		_ccl_val="${CCL_OP_SYNC}"
	fi
	if [[ -z "${CONDA_PREFIX:-}" ]] || [[ -z "${PYTHON_ROOT:-}" ]]; then
		module load frameworks
	fi
	if [[ "${_ccl_set}" -eq 1 ]]; then
		export CCL_OP_SYNC="${_ccl_val}"
	else
		# Recommended path (ezpz_setup_env -> ezpz_setup_python_alcf ->
		# here) never reaches ezpz_load_modules_*/ezpz_setup_xpu, so the
		# correctness default has to be applied here too or the standard
		# flow stays in the configuration that hangs ~90% of FSDP2+TP runs.
		export CCL_OP_SYNC=1
	fi
}

ezpz_setup_conda_aurora() {
	###########################
	# Setup conda on Aurora
	###########################
	# Save CCL_OP_SYNC across `module load` -- see ezpz_setup_conda_sunspot.
	local _ccl_set=0 _ccl_val=
	if [[ -n "${CCL_OP_SYNC+x}" ]]; then
		_ccl_set=1
		_ccl_val="${CCL_OP_SYNC}"
	fi
	if [[ -z "${CONDA_PREFIX:-}" ]]; then
		# NOTE: Updated 2024-10-08 [@saforem2]
		module load frameworks
		# module load mpich/opt/4.3.0rc3
	else
		log_message WARN "Caught CONDA_PREFIX=${CONDA_PREFIX} from environment, using this!"
	fi
	log_message INFO "Setting FI_MR_CACHE_MONITOR=userfaultfd"
	export FI_MR_CACHE_MONITOR="${FI_MR_CACHE_MONITOR:-userfaultfd}"
	if [[ "${_ccl_set}" -eq 1 ]]; then
		export CCL_OP_SYNC="${_ccl_val}"
	else
		export CCL_OP_SYNC=1
	fi
}

ezpz_setup_conda_sirius() {
	########################
	# Setup conda on Sirius
	########################
	#
	# PROBES rather than assumes. This used to go straight to micromamba
	# under `/lus/tegu/...`, on the premise that Sirius has no conda
	# modules. `module avail conda` on Sirius lists six of them, and
	# `/lus/tegu` is a SUNSPOT filesystem (see
	# docs/notes/alcf-tickets.md) that is not mounted on Polaris — so the
	# hard-coded path is the less likely of the two to exist. Prefer the
	# module stack; keep micromamba as a fallback; fail loudly naming both
	# paths rather than leaving the env silently unconfigured (which
	# surfaced several layers later as "CONDA_PREFIX still not set").
	if [[ -n "${CONDA_PREFIX:-}" || -n "${VIRTUAL_ENV:-}" ]]; then
		echo "Found existing python at: $(which python3)"
		# An existing env does not guarantee the Sirius CUDA 13 runtime. Load
		# only its system modules here; do not replace a caller's Python env.
		ezpz_sirius_load_cuda13_modules
		return $?
	fi
	local _module_root="${EZPZ_SIRIUS_MODULE_ROOT:-/soft/modulefiles}"
	if [[ -d "${_module_root}" ]]; then
		if ezpz_sirius_load_cuda13_stack; then
			conda activate base 2>/dev/null
			# Assert, do not assume. The conda modulefiles can silently fail
			# when a Cray PE dependency is unavailable.
			if [[ -n "${CONDA_PREFIX:-}" ]]; then
				return 0
			fi
			log_message WARN "ezpz_setup_conda_sirius: module load left CONDA_PREFIX unset; trying micromamba"
		fi
	fi
	local _mamba_root="${MAMBA_ROOT_PREFIX:-/lus/tegu/projects/PolarisAT/foremans/micromamba}"
	if [[ -x "${_mamba_root}/bin/micromamba" ]]; then
		export MAMBA_ROOT_PREFIX="${_mamba_root}"
		local shell_name
		shell_name=$(basename "${SHELL}")
		eval "$("${MAMBA_ROOT_PREFIX}/bin/micromamba" shell hook --shell "${shell_name}")"
		if micromamba activate 2024-04-23; then
			ezpz_sirius_load_cuda13_modules
			return $?
		fi
		log_message WARN "ezpz_setup_conda_sirius: micromamba activate 2024-04-23 failed; trying remaining sources"
	fi
	log_message ERROR "ezpz_setup_conda_sirius: no conda source found (tried /soft/modulefiles and ${_mamba_root}/bin/micromamba)"
	return 1
}

# Sirius's default `conda` module still selects the CUDA 12.9 / cuDNN 9.13
# Polaris stack. The 2026-10-09 Sirius conda build uses Torch CUDA 13.0 and
# cuDNN 9.26; mixing the default module with that Torch fails at the first
# convolution with CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED.
# Set EZPZ_SIRIUS_CONDA_MODULE to override the site version when it changes.
ezpz_sirius_load_cuda13_stack() {
	local _module_root="${EZPZ_SIRIUS_MODULE_ROOT:-/soft/modulefiles}"
	if [[ ! -d "${_module_root}" ]]; then
		log_message ERROR "ezpz_sirius_load_cuda13_stack: ${_module_root} not found -- are you on Sirius?"
		return 1
	fi
	module use "${_module_root}"
	local _conda_module="${EZPZ_SIRIUS_CONDA_MODULE:-conda/2026-10-09}"
	if ! module load "${_conda_module}"; then
		log_message ERROR "ezpz_sirius_load_cuda13_stack: failed to load ${_conda_module}; set EZPZ_SIRIUS_CONDA_MODULE to an installed CUDA 13 Sirius module"
		return 1
	fi
	if ! module is-loaded "${_conda_module}"; then
		log_message ERROR "ezpz_sirius_load_cuda13_stack: module load returned success but ${_conda_module} is not active"
		return 1
	fi
}

# Load only the system runtime modules needed by custom Python environments.
# The dated conda module includes a prebuilt Python environment and is reserved
# for ezpz_setup_conda_sirius; the bare-module flow must not import that env.
#
# cudnn is pinned to 9.26.0 by default (the CUDA 13 runtime Sirius shipped
# for its 2026-10 stack) but can be overridden with EZPZ_SIRIUS_CUDNN_MODULE
# when the site bumps or retires that build. Set EZPZ_SIRIUS_CUDNN_MODULE=none
# to skip the cudnn module entirely -- wheels such as nvidia-cudnn-cu13 bundle
# cuDNN 9.x and are enough for a bare-venv flow that never dlopens the system
# cuDNN.
ezpz_sirius_load_cuda13_modules() {
	local _module_root="${EZPZ_SIRIUS_MODULE_ROOT:-/soft/modulefiles}"
	local _cudnn_module="${EZPZ_SIRIUS_CUDNN_MODULE:-cudnn/9.26.0}"
	if [[ ! -d "${_module_root}" ]]; then
		log_message ERROR "ezpz_sirius_load_cuda13_modules: ${_module_root} not found -- are you on Sirius?"
		return 1
	fi
	module use "${_module_root}"
	local _modules=(PrgEnv-gnu craype-x86-milan cray-hdf5-parallel)
	if [[ "${_cudnn_module}" != "none" ]]; then
		_modules+=("${_cudnn_module}")
	fi
	_modules+=(gcc-native)
	if ! module load "${_modules[@]}"; then
		log_message ERROR "ezpz_sirius_load_cuda13_modules: failed to load the CUDA 13 system runtime modules (${_modules[*]})"
		return 1
	fi
	if [[ "${_cudnn_module}" != "none" ]] && ! module is-loaded "${_cudnn_module}"; then
		log_message ERROR "ezpz_sirius_load_cuda13_modules: module load returned success but ${_cudnn_module} is not active"
		return 1
	fi
}

ezpz_setup_conda_sophia() {
	# ########################
	# # Setup conda on Sophia
	# ########################
	if [[ -z "${CONDA_PREFIX:-}" ]]; then
		module load conda
		conda activate base
	else
		echo "Caught CONDA_PREFIX=${CONDA_PREFIX}"
	fi
}

_ezpz_setup_conda_polaris() {
	###### check if CONDA_PREFIX non-empty ################
	if [[ -z "${CONDA_PREFIX:-}" ]]; then
		# if so, load the default conda/2024-04-29
		# module and activate base environment
		module use /soft/modulefiles
		module load conda/2025-09-25
		conda activate base
	else
		echo "Caught CONDA_PREFIX=${CONDA_PREFIX}"
	fi
}

ezpz_setup_conda_polaris() {
	########################
	# Setup conda on Polaris
	########################
	# unset MPICH_GPU_SUPPORT_ENABLED
	if [[ "${PBS_O_HOST:-}" == sirius* ]]; then
		ezpz_setup_conda_sirius
	else
		_ezpz_setup_conda_polaris
	fi
}

ezpz_setup_conda_perlmutter() {
    module load cudatoolkit/12.9 nccl/2.24.3 pytorch cray-mpich
}

###############################################
# Load the ALCF Aurora module stack — everything
# `module load frameworks` would pull in EXCEPT
# the framework module itself.
#
# Use this when you want to bring up your own
# Python/venv on top of the system stack instead
# of using the prebuilt frameworks env.
#
# Sets the same XPU runtime env vars as
# `ezpz_setup_xpu` so collectives and oneAPI
# device selection work the same way.
#
# @example
#    ezpz_load_modules_aurora
#    uv venv --python=$(which python3)
#    source .venv/bin/activate
#
# @stdout Prints loaded module names
###############################################
###############################################
# Load the XPU module stack WITHOUT evicting an
# already-active Python environment.
#
# `module load oneapi/release` prepends its own Python to PATH and
# UNSETS CONDA_PREFIX, so an active conda env (e.g. the frameworks-RC
# stack) is silently thrown away: `python3` flips to /usr/bin/python3
# and `import torch` becomes ModuleNotFoundError. Measured on Sunspot:
#
#   conda activate <RC4 env>      -> python3 = <env>/bin/python3
#   module load oneapi/release    -> python3 = /usr/bin/python3,
#                                    CONDA_PREFIX = <empty>
#
# That turns a helper meant to PREPARE the XPU stack into one that
# destroys it. ezpz_setup already works around this locally via
# _preloaded_py; this fixes it at the source so every caller benefits.
#
# We capture the active interpreter's directory BEFORE loading and put
# it back on the front of PATH afterwards. Only done when the
# pre-existing python actually has torch -- otherwise there is nothing
# worth preserving and we leave the module-provided python in place.
#
# @stdout Nothing (module output is the caller's concern)
###############################################
_ezpz_load_xpu_modules_preserving_python() {
	# Predicate is "a managed env is ACTIVE", not "torch imports right
	# now". Those differ in exactly the case that matters: on the
	# frameworks-RC stack torch is installed but not yet importable
	# before this function runs, because the pti-gpu module we are
	# about to load is what supplies libpti_view.so.0. An
	# `import torch` probe would fail, preserve nothing, and let the
	# module load evict the env anyway -- which is precisely the bug.
	local _py_dir="" _conda_prefix="${CONDA_PREFIX:-}" _virtual_env="${VIRTUAL_ENV:-}"
	if [[ -n "${_conda_prefix}" || -n "${_virtual_env}" ]] \
		&& command -v python3 >/dev/null 2>&1; then
		_py_dir="$(dirname "$(command -v python3)")"
	fi

	# Modulefiles may set or unset arbitrary variables. Preserve both the
	# caller's exact CCL_OP_SYNC value and whether it was set at all.
	local _ccl_op_sync_was_set=0 _ccl_op_sync_value=""
	if [[ -n "${CCL_OP_SYNC+x}" ]]; then
		_ccl_op_sync_was_set=1
		_ccl_op_sync_value="${CCL_OP_SYNC}"
	fi

	module load oneapi/release hdf5 pti-gpu

	if ((_ccl_op_sync_was_set)); then
		export CCL_OP_SYNC="${_ccl_op_sync_value}"
	else
		unset CCL_OP_SYNC
	fi

	if [[ -n "${_py_dir}" ]] \
		&& [[ "$(dirname "$(command -v python3 2>/dev/null)")" != "${_py_dir}" ]]; then
		log_message INFO "Restoring active python env evicted by module load: ${_py_dir}"
		export PATH="${_py_dir}:${PATH}"
		# The oneapi module also UNSETS these; put them back so conda /
		# venv tooling downstream still sees an activated environment.
		[[ -n "${_conda_prefix}" ]] && export CONDA_PREFIX="${_conda_prefix}"
		[[ -n "${_virtual_env}" ]] && export VIRTUAL_ENV="${_virtual_env}"
	fi
	return 0
}

ezpz_load_modules_aurora() {
	# oneAPI runtime + HDF5 + PTI profiler. Same as ezpz_setup_xpu;
	# kept here so the function is self-contained / discoverable.
	#
	# NOTE: deliberately UNVERSIONED. This used to pin
	# oneapi/release/2025.3.1, which as of the 26.181.0 stack is not the
	# site default (2026.1.0 is) and lives only in the older 26.26.0
	# module tree. Loading it SUCCEEDS but silently downgrades the
	# already-loaded default and swaps MODULEPATH. Let the site default
	# win; pin again only if a specific version is required, and verify
	# it still exists in the active module tree.
	_ezpz_load_xpu_modules_preserving_python
	export ZE_FLAT_DEVICE_HIERARCHY=FLAT
	export CCL_PROCESS_LAUNCHER=pmix
	# Default CCL_OP_SYNC=1; an explicit caller value always wins.
	#
	# This is a CORRECTNESS default, not a performance one. On oneCCL
	# 2022.x (frameworks/2026.1.0) FSDP2 + TP>1 HANGS without it: measured
	# on Sunspot, 24 ranks / 2 nodes, arms alternating inside single
	# allocations, 20/20 completions with CCL_OP_SYNC=1 vs 2/20 without
	# (~90% hang with SequenceParallel, ~8% without). The hang has no
	# error, no traceback and no watchdog -- ranks sit in a collective
	# that never returns. See ezpz #252.
	#
	# The prior async-by-default position came from throughput: a 64-node
	# / 768-rank TorchTitan run was ~27x slower synchronous. That trade is
	# real and unresolved at scale, which is why an explicit
	# `export CCL_OP_SYNC=0` is still honoured -- but silently hanging 90%
	# of FSDP2+TP runs is the worse default for someone who has not chosen.
	# Cost here: ~11% (240 steps, async 83-88s vs sync 92s).
	# `${VAR+x}`, not `${VAR:-1}`: the latter treats an explicitly empty
	# CCL_OP_SYNC="" as unset and overwrites it, which the suite's
	# "empty string is preserved as empty" case catches.
	if [[ -z "${CCL_OP_SYNC+x}" ]]; then
		export CCL_OP_SYNC=1
	fi
	export ONEAPI_DEVICE_SELECTOR="opencl:gpu;level_zero:gpu"
	export TORCH_CPP_LOG_LEVEL=ERROR
	# Aurora-specific MR cache monitor (matches ezpz_setup_conda_aurora).
	export FI_MR_CACHE_MONITOR="${FI_MR_CACHE_MONITOR:-userfaultfd}"
}

###############################################
# Load the ALCF Sunspot module stack — everything
# `module load frameworks` would pull in EXCEPT
# the framework module itself.
#
# Sunspot ships the same Intel XPU runtime as
# Aurora, so this is the same set of modules.
#
# @example
#    ezpz_load_modules_sunspot
#    uv venv --python=$(which python3)
#    source .venv/bin/activate
#
# @stdout Prints loaded module names
###############################################
ezpz_load_modules_sunspot() {
	# NOTE: Currently identical to ezpz_load_modules_aurora's XPU stack
	# (minus FI_MR_CACHE_MONITOR, which is Aurora-specific). Kept as a
	# separate function for grep-ability and so the two stacks can
	# diverge independently if Sunspot's oneAPI version ever differs.
	#
	# Unversioned + python-preserving -- see
	# _ezpz_load_xpu_modules_preserving_python.
	_ezpz_load_xpu_modules_preserving_python
	export ZE_FLAT_DEVICE_HIERARCHY=FLAT
	export CCL_PROCESS_LAUNCHER=pmix
	# Default CCL_OP_SYNC=1; an explicit caller value always wins.
	#
	# This is a CORRECTNESS default, not a performance one. On oneCCL
	# 2022.x (frameworks/2026.1.0) FSDP2 + TP>1 HANGS without it: measured
	# on Sunspot, 24 ranks / 2 nodes, arms alternating inside single
	# allocations, 20/20 completions with CCL_OP_SYNC=1 vs 2/20 without
	# (~90% hang with SequenceParallel, ~8% without). The hang has no
	# error, no traceback and no watchdog -- ranks sit in a collective
	# that never returns. See ezpz #252.
	#
	# The prior async-by-default position came from throughput: a 64-node
	# / 768-rank TorchTitan run was ~27x slower synchronous. That trade is
	# real and unresolved at scale, which is why an explicit
	# `export CCL_OP_SYNC=0` is still honoured -- but silently hanging 90%
	# of FSDP2+TP runs is the worse default for someone who has not chosen.
	# Cost here: ~11% (240 steps, async 83-88s vs sync 92s).
	# `${VAR+x}`, not `${VAR:-1}`: the latter treats an explicitly empty
	# CCL_OP_SYNC="" as unset and overwrites it, which the suite's
	# "empty string is preserved as empty" case catches.
	if [[ -z "${CCL_OP_SYNC+x}" ]]; then
		export CCL_OP_SYNC=1
	fi
	export ONEAPI_DEVICE_SELECTOR="opencl:gpu;level_zero:gpu"
	export TORCH_CPP_LOG_LEVEL=ERROR
}

###############################################
# Load the ALCF Polaris module stack — everything
# `module load conda/<DATE>` would pull in EXCEPT
# the conda module itself.
#
# Use this when you want to bring up your own
# Python/venv on top of the CUDA + MPICH + cuDNN
# stack instead of using the prebuilt conda env.
#
# Pulls the deps documented by
# `/soft/modulefiles/conda/2025-09-25.lua` —
# PrgEnv-gnu, craype-x86-milan, cray-hdf5-parallel,
# cudnn, gcc-native — and exports the same set of
# envvars (CUDA paths, NCCL/TensorRT lib paths,
# ALCF proxy, MPICH GPU support).
#
# @example
#    ezpz_load_modules_polaris
#    uv venv --python=$(which python3)
#    source .venv/bin/activate
#
# @stdout Prints loaded module names
###############################################
ezpz_load_modules_polaris() {
	# Defensive: bail early on the wrong system. /soft/modulefiles is a
	# Polaris-only path; without this guard, `module use` silently no-ops
	# on (e.g.) Aurora and the subsequent module load fails with a
	# less-informative error.
	if [[ ! -d /soft/modulefiles ]]; then
		log_message ERROR "/soft/modulefiles not found — are you on Polaris?"
		return 1
	fi
	module use /soft/modulefiles
	# Same module deps as the Polaris conda module, in the same order.
	#
	# cray-hdf5-parallel and gcc-native are deliberately UNPINNED. They
	# were pinned to 1.14.3.5 and 14.2, both of which have since been
	# removed from Polaris (now 1.14.3.9 and 14). Lmod then reports
	# "The following module(s) are unknown", conda/2025-09-25 refuses to
	# load because it requires gcc-native, `conda` is never on PATH, and
	# the whole thing surfaces several layers later as the thoroughly
	# unhelpful "CONDA_PREFIX still not set after ezpz_setup_conda".
	# A site can bump a point release at any time; pinning one buys
	# nothing here and breaks the environment when it moves.
	module load PrgEnv-gnu craype-x86-milan cray-hdf5-parallel \
		cudnn/9.13.0 gcc-native

	# Compiler shims expected by C/C++ extensions (matches conda module).
	export CC="/usr/bin/gcc-14"
	export CXX="/usr/bin/g++-14"

	# CUDA toolkit paths — used by torch, flash-attn, etc.
	export CUDA_HOME="/soft/compilers/cudatoolkit/cuda-12.9.1/"
	export CUDA_PATH="${CUDA_HOME}"
	export CUDA_TOOLKIT_BASE="${CUDA_HOME}"
	export PATH="${CUDA_HOME}/bin:${PATH}"
	# Build LD_LIBRARY_PATH conditionally — `${VAR:+:${VAR}}` only emits
	# `:VAR` when VAR is non-empty, so we never produce a trailing colon
	# (which the dynamic loader interprets as "search cwd" — real footgun
	# on a clean shell).
	LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CUDA_HOME}/extras/CUPTI/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
	export LD_LIBRARY_PATH
	export TORCH_CUDA_ARCH_LIST="8.0"
	export FLASHINFER_CUDA_ARCH_LIST="8.0"

	# NCCL and TensorRT — keep the same versions the conda module pins.
	local _nccl="/soft/libraries/nccl/nccl_2.28.3-1+cuda12.9_x86_64"
	local _trt="/soft/libraries/trt/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9"
	# NOTE: putting an include/ dir on PATH is unusual (it's for headers,
	# not executables). Kept here for bug-compatible parity with the
	# canonical Polaris conda module, which does the same in
	# /soft/modulefiles/conda/2025-09-25.lua. Don't "fix" without also
	# updating the conda module — divergence here would be more
	# confusing than the original quirk.
	export PATH="${_nccl}/include:${PATH}"
	# Same trailing-colon guard pattern as above.
	LD_LIBRARY_PATH="${_nccl}/lib:${_trt}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
	export LD_LIBRARY_PATH

	# ALCF HTTP proxy (compute nodes can't reach the internet otherwise).
	# Same `${VAR:-default}` pattern as FI_MR_CACHE_MONITOR — defer to
	# whatever the login env already set, only fall back to the hard-
	# coded value when unset. Avoids silent regressions if ALCF ever
	# changes the proxy.
	export http_proxy="${http_proxy:-http://proxy.alcf.anl.gov:3128}"
	export https_proxy="${https_proxy:-${http_proxy}}"

	# MPI + GPU enablement, JAX hints (kept for parity with conda module).
	# NOTE (#308): MPICH_GPU_SUPPORT_ENABLED now defaults to 0 on the Cray
	# CUDA path — the value 1 broke torch builds whose libmpi does not match
	# the Cray MPICH (see ezpz_fix_accelerator_libpaths). Set
	# EZPZ_MPICH_GPU_SUPPORT_ENABLED=1 to restore the old behavior.
	export MPICH_GPU_SUPPORT_ENABLED="${EZPZ_MPICH_GPU_SUPPORT_ENABLED:-${MPICH_GPU_SUPPORT_ENABLED:-0}}"
	export MPI4JAX_USE_CUDA_MPI=1
	export XLA_FLAGS="--xla_gpu_force_compilation_parallelism=1 --xla_gpu_cuda_data_dir=${CUDA_HOME}"
	export XLA_PYTHON_CLIENT_PREALLOCATE="false"
	# The conda module sets NCCL_HOME but does not select the AWS OFI
	# plugin, so multi-node jobs would otherwise silently use sockets.
	ezpz_setup_polaris_nccl
}

###############################################
# Select the ALCF-recommended AWS OFI NCCL transport on Polaris.
#
# The conda module sets NCCL_HOME but leaves NCCL_NET unset and does not
# put libnccl-net.so on LD_LIBRARY_PATH, so NCCL silently falls back to
# TCP sockets. That is 3-4x slower for FSDP/ViT across nodes (see
# ezpz #343). ALCF documents this configuration:
# https://docs.alcf.anl.gov/polaris/applications-and-libraries/libraries/nccl/
#
# Without --strict, a missing plugin is a warning, not a failure: ordinary
# single-node jobs can still run. --strict is for benchmark harnesses that
# must not silently measure the wrong transport. Callers must invoke this
# function after the whole file is sourced (the normal usage); its body
# calls helpers defined later in the file.
#
# Usage:
#    ezpz_setup_polaris_nccl [--strict]
#
# Environment overrides (defaults are the current ALCF paths):
#    EZPZ_POLARIS_OFI_ROOT
#    EZPZ_POLARIS_LIBFABRIC_ROOT
#    EZPZ_POLARIS_HWLOC_ROOT
###############################################
ezpz_setup_polaris_nccl() {
	local strict=0
	if [[ "${1:-}" == "--strict" ]]; then
		strict=1
	fi

	local machine
	machine="$(ezpz_get_machine_name 2>/dev/null || true)"
	if [[ "${machine}" != "polaris" ]]; then
		return 0
	fi

	local _ofi_root="${EZPZ_POLARIS_OFI_ROOT:-/soft/libraries/aws-ofi-nccl/v1.9.1-aws}"
	local _ofi_plugin_dir="${_ofi_root}/lib"
	local _libfabric_root="${EZPZ_POLARIS_LIBFABRIC_ROOT:-/opt/cray/libfabric/2.3.1}"
	local _hwloc_root="${EZPZ_POLARIS_HWLOC_ROOT:-/soft/libraries/hwloc}"

	if [[ -z "${NCCL_NET:-}" || "${NCCL_NET}" == "AWS Libfabric" ]]; then
		local _ofi_plugin="${_ofi_plugin_dir}/libnccl-net.so"
		local _libfabric_lib="${_libfabric_root}/lib64/libfabric.so.1"
		if [[ ! -f "${_ofi_plugin}" || ! -f "${_libfabric_lib}" || ! -d "${_hwloc_root}/lib" ]]; then
			if [[ "${strict}" == "1" ]]; then
				log_message ERROR "AWS OFI NCCL plugin, libfabric, or hwloc not found on Polaris"
				log_message ERROR "  plugin: ${_ofi_plugin}"
				log_message ERROR "  libfabric: ${_libfabric_lib}"
				log_message ERROR "  hwloc: ${_hwloc_root}/lib"
				return 1
			fi
			log_message WARN "AWS OFI NCCL not found; Polaris multi-node jobs will use sockets"
			return 0
		fi
		export NCCL_NET="AWS Libfabric"
		# Track which tuning variables this helper actually supplies so an
		# explicit non-OFI transport can remove our defaults without clobbering
		# values the user set themselves. This marker is shell-local (not
		# exported) and only needs to survive until the next call.
		local _entry _var _val
		local _managed="${_ezpz_polaris_ofi_managed_vars:-}"
		local -a _ofi_defaults=(
			"NCCL_NET_GDR_LEVEL=PHB"
			"NCCL_CROSS_NIC=1"
			"NCCL_COLLNET_ENABLE=1"
			"FI_CXI_DISABLE_HOST_REGISTER=1"
			"FI_MR_CACHE_MONITOR=userfaultfd"
			"FI_CXI_DEFAULT_CQ_SIZE=131072"
		)
		for _entry in "${_ofi_defaults[@]}"; do
			_var="${_entry%%=*}"
			_val="${_entry#*=}"
			if [[ -z "${!_var:-}" ]]; then
				export "${_var}=${_val}"
				case " ${_managed} " in
				*" ${_entry} "*) ;;
				*) _managed="${_managed:+${_managed} }${_entry}" ;;
				esac
			fi
		done
		_ezpz_polaris_ofi_managed_vars="${_managed}"
		# libnccl-net.so needs libfabric.so.1, which is not on the default
		# loader path. Prepend in reverse order so the plugin dir wins.
		_ezpz_prepend_ld_library_path "${_libfabric_root}/lib64"
		_ezpz_prepend_ld_library_path "${_hwloc_root}/lib"
		_ezpz_prepend_ld_library_path "${_ofi_plugin_dir}"
		log_message INFO "Polaris NCCL: using AWS Libfabric (aws-ofi-nccl)"
	else
		# An explicit non-OFI transport must not inherit the OFI plugin dir.
		# Leave libfabric/hwloc alone: without libnccl-net they are inert,
		# and other software may rely on them.
		_ezpz_remove_ld_library_path "${_ofi_plugin_dir}"
		local _managed_entry
		for _managed_entry in ${_ezpz_polaris_ofi_managed_vars:-}; do
			local _managed_name="${_managed_entry%%=*}"
			local _managed_value="${_managed_entry#*=}"
			# Only unset values that are still ours. If the user changed one
			# after the OFI call, preserve their explicit choice.
			if [[ "${!_managed_name:-}" == "${_managed_value}" ]]; then
				unset "${_managed_name}"
			fi
		done
		unset _ezpz_polaris_ofi_managed_vars
		log_message INFO "Polaris NCCL: honoring NCCL_NET=${NCCL_NET}; AWS OFI not selected"
	fi
	return 0
}

ezpz_load_modules_sirius() {
	# Unlike Polaris, Sirius's current Torch build is CUDA 13.0. Load only the
	# system runtime modules; a custom venv must not inherit the conda Python env.
	ezpz_sirius_load_cuda13_modules
}

###############################################
# Dispatcher: load the bare module stack for
# the detected machine without bringing in the
# `frameworks` (Aurora/Sunspot) or `conda`
# (Polaris) prebuilt Python env.
#
# Use this when you want to bring your own venv
# (e.g. `uv venv`) on top of the system's module
# stack. The complementary path is
# `ezpz_setup_python`, which DOES load frameworks
# /conda and gives you the prebuilt Python env.
# **Don't combine the two** — that would either
# double-load modules or, worse, load incompatible
# versions in the wrong order.
#
# Machine detection uses `ezpz_get_machine_name`,
# which keys off `hostname`. Sirius uses its own
# CUDA 13 system runtime modules; they differ from
# Polaris's CUDA 12.9 stack.
#
# @example
#    ezpz_load_modules
#    uv venv --python=$(which python3)
#    source .venv/bin/activate
#
# @stdout Machine-specific module load output.
# @exitcode 0 on success, 1 on unsupported machine.
###############################################
ezpz_load_modules() {
	local machine
	machine=$(ezpz_get_machine_name)
	case "${machine}" in
	aurora)
		ezpz_load_modules_aurora
		;;
	sunspot)
		ezpz_load_modules_sunspot
		;;
	polaris)
		ezpz_load_modules_polaris
		;;
	sirius)
		ezpz_load_modules_sirius
		;;
	*)
		log_message ERROR "ezpz_load_modules: no loader for machine='${machine}'. Supported: aurora, sunspot, polaris, sirius."
		return 1
		;;
	esac
}

ezpz_install_and_setup_micromamba() {
	ezpz_install_micromamba
}

ezpz_setup_conda() {
	# Sirius must verify/select its CUDA 13 runtime even when the caller has
	# already activated a Python environment. Other machines retain the legacy
	# CONDA_PREFIX short-circuit below.
	if [[ "$(ezpz_get_machine_name)" == "sirius" ]]; then
		echo "Conda version: $(conda --version 2>/dev/null || true)"
		ezpz_setup_conda_sirius
		return $?
	fi
	if command -v conda &>/dev/null; then
		log_message INFO "Conda version: $(conda --version)"
	fi
	if [[ -z "${CONDA_PREFIX:-}" ]]; then
		case "$(ezpz_get_machine_name)" in
		aurora*) ezpz_setup_conda_aurora ;;
		sunspot*) ezpz_setup_conda_sunspot ;;
		polaris*) ezpz_setup_conda_polaris ;;
		sirius*) ezpz_setup_conda_sirius ;;
		sophia*) ezpz_setup_conda_sophia ;;
		frontier*) ezpz_setup_conda_frontier ;;
		perlmutter*) log_message INFO "Skipping conda setup on Perlmutter" ;;
		*) log_message WARN "Unknown machine for conda setup: $(hostname)" && ezpz_install_micromamba ;;
		esac
	else
		log_message INFO "Skipping conda setup, CONDA_PREFIX already set to ${CYAN}${CONDA_PREFIX}${RESET}"
	fi
	log_message INFO "List of active modules:"
	if [[ -n $(command -v module) ]]; then
		module list
	else
		echo "Module command not found. Skipping module list."
	fi
}

# ezpz_install_uv
#
# Install `uv` package.
# See: https://docs.astral.sh/uv/#installation
ezpz_install_uv() {
	curl -LsSf https://astral.sh/uv/install.sh | sh
}

ezpz_install_micromamba() {
	if ! command -v micromamba &>/dev/null; then
		if ! command -v curl &>/dev/null; then
			log_message ERROR "curl command not found. Cannot install micromamba."
			return 1
		fi
		log_message INFO "micromamba not found in PATH."
		log_message INFO "Installing micromamba to ${MAMBA_ROOT_PREFIX:-${HOME}/micromamba}..."
		"${SHELL}" <(curl -L micro.mamba.pm/install.sh)
		log_message INFO "Installed micromamba. Adding to PATH..."
		shell_type="$(basename "${SHELL}")"
		eval "$(micromamba shell hook --shell "${shell_type}")"
	else
		log_message INFO "micromamba already installed at: $(command -v micromamba). Skipping installation."
		return 0
	fi
}

# ezpz_ensure_uv() {
# 	curl -LsSf https://astral.sh/uv/install.sh | sh
# 	# # if ezpz_has uv; then
# 	# # 	return 0
# 	# # fi
# 	#    if ! command -v uv &>/dev/null; then
# 	#        log_message INFO "Installing uv..."
# 	#        curl -LsSf https://astral.sh/uv/install.sh | sh
# 	#        ezpz_install_uv
# 	#    fi
# }

ezpz_ensure_uv() {
	if ! command -v uv &>/dev/null; then
		log_message INFO "Installing uv..."
		ezpz_install_uv
	fi
}

# Function to setup (build + activate) a new `uv` virtual environment.
#
# - Usage:
#
#  `ezpz_build_new_uv_venv [<venv_dir>] [<python_version>]`
#
#   - Parameters:
#     - `<python_version>`: Optional Python version to use for the environment.
#       - If not specified, it defaults to the value of `${DEFAULT_PYTHON_VERSION:-3.12}`.
#     - `<venv_dir>`: Directory to create the virtual environment in.
#       - If not specified, it will be placed in the working directory.
#
# - Side Effects:
#  - Installs `uv` if not already installed.
#  - Prints status messages.
#  - Example:
#
#    ```bash
#    ezpz_build_new_uv_venv 3.10 ~/.venv
#    ```
#
#  - Relies on:
#    - `uv` command must be available or will be installed.
ezpz_link_dotvenv() {
	local target="$1"
	local force="${EZPZ_FORCE_DOTVENV:-0}"
	if [[ -z "${target:-}" ]]; then
		return
	fi
	# If the caller explicitly points to ".venv", there's nothing to link.
	if [[ "$(basename "${target}")" == ".venv" ]]; then
		return
	fi
	local wd="${WORKING_DIR:-$(pwd)}"
	local link="${wd}/.venv"
	if [[ -e "${link}" && "${force}" != "1" ]]; then
		log_message INFO "  - Skipping .venv link (already exists: ${CYAN}${link}${RESET}); set EZPZ_FORCE_DOTVENV=1 to repoint."
		return
	fi
	log_message INFO "  - Linking ${CYAN}${link}${RESET} -> ${CYAN}${target}${RESET}"
	ln -sfn "${target}" "${link}"
}

ezpz_setup_new_uv_venv() {
	ezpz_ensure_uv || return 1

	local py_version venv_dir fpactivate mn
	mn="$(ezpz_get_machine_name)"

	if [[ "$#" -eq 2 ]]; then
		py_version="$1"
		venv_dir="$2"
    elif [[ "$#" -eq 1 ]]; then
		py_version="$1"
		if [[ "${EZPZ_USE_DOT_VENV:-1}" == "1" ]]; then
			venv_dir="${WORKING_DIR:-$(pwd)}/.venv/"
		else
			venv_dir=$(ezpz_get_venv_dir)
		fi
		# venv_dir="${WORKING_DIR:-$(pwd)}/venvs/${mn}/py${py_version}"
	else
		py_version="${DEFAULT_PYTHON_VERSION:-3.12}"
		if [[ "${EZPZ_USE_DOT_VENV:-0}" == "1" ]]; then
			venv_dir="${WORKING_DIR:-$(pwd)}/.venv/"
		else
			venv_dir=$(ezpz_get_venv_dir)
		fi
		# venv_dir="${WORKING_DIR:-$(pwd)}/venvs/${mn}/py${py_version}"
	fi

	fpactivate="${venv_dir}/bin/activate"

	if [[ -f "${fpactivate}" ]]; then
		log_message INFO "  - venv already exists at: ${CYAN}${venv_dir}${RESET}"
		log_message INFO "  - Activating existing venv..."
		# shellcheck disable=SC1090
		source "${fpactivate}"
		return $?
	fi

	log_message INFO "  - Creating (new) venv in ${CYAN}${venv_dir}${RESET}..."
	mkdir -p "${venv_dir%/*}" 2>/dev/null || true
	uv venv --python="python${py_version}" --system-site-packages "${venv_dir}" || return 1
	# ezpz_link_dotvenv "${venv_dir}"
	# shellcheck disable=SC1090
    if [[ -f "${fpactivate}" ]]; then
        log_message INFO "  - Successfully created venv at: ${CYAN}${venv_dir}${RESET}"
        log_message INFO "  - Activating venv..."
        source "${fpactivate}"
    else
        log_message ERROR "  - Failed to create venv at: ${CYAN}${venv_dir}${RESET}"
        return 1
    fi
}

# Function to set up a Python virtual environment using `uv`.
#
# - Relies on:
#   - `uv` command must be available.
#   - `CONDA_PREFIX` environment variable must be set.
#   - `WORKING_DIR` environment variable must be set.
#   - `python3` command must exist and point to the Conda Python.
#
# - Usage:
#
#   `ezpz_setup_uv_venv`
#
# - Side Effects:
#   - Creates a virtual environment under "${WORKING_DIR}/venvs/".
#   - Activates the created virtual environment. Prints status messages.
#   - Returns 1 on failure.
#   - Exports CONDA_NAME, VENV_DIR.
ezpz_setup_uv_venv() {
	if ! command -v uv &>/dev/null; then
		echo "uv already installed. Skipping..."
	else
		echo "Installing uv..."
		ezpz_install_uv
	fi
	if [[ -z "${CONDA_PREFIX:-${PYTHON_ROOT:-${PYTHONUSERBASE}}}" ]]; then
		WORKING_DIR="${WORKING_DIR:-$(pwd)}"
		log_message ERROR "  - None of {CONDA_PREFIX, PYTHON_ROOT, PYTHONUSERBASE} are set."
		log_message WARN " - Creating (NEW!) venv without conda base. This may lead to unexpected behavior."
		if [[ "$#" -eq 1 ]]; then
			py_version="$1"
			log_message INFO "  - Using python version: ${CYAN}${py_version}${RESET}"
			CONDA_PREFIX="python${py_version}"
		else
			log_message INFO "  - Using default python version: ${CYAN}python${DEFAULT_PYTHON_VERSION:-3.12}${RESET}"
			CONDA_PREFIX="python${DEFAULT_PYTHON_VERSION:-3.12}"
		fi
		# return 1
	else
		log_message INFO "  - Found conda at ${CYAN}${CONDA_PREFIX}${RESET}"
		CONDA_NAME=$(basename "${CONDA_PREFIX}") && export CONDA_NAME
		if [[ -z "${WORKING_DIR:-}" ]]; then
			log_message ERROR "  - WORKING_DIR is not set. Cannot create venv."
			return 1
		else
			log_message INFO "  - Found WORKING_DIR=${CYAN}${WORKING_DIR}${RESET}"
		fi

	fi
	venv_dir=$(ezpz_get_venv_dir)
	fpactivate="${venv_dir}/bin/activate"
	if [[ ! -f "${fpactivate}" ]]; then
		log_message INFO "  - Creating venv in ${CYAN}${venv_dir}${RESET}..."
		uv venv --python="$(which python3)" --system-site-packages "${venv_dir}"
		# ezpz_link_dotvenv "${venv_dir}"
	fi
	# shellcheck disable=SC1090
	[ -f "${fpactivate}" ] && log_message INFO "  - Activating: ${fpactivate}" && source "${fpactivate}"
}

ezpz_get_venv_dir() {
	local python_root
	python_root=$(ezpz_get_python_root)
	local wd
	wd=$(ezpz_get_working_dir)
	local wdname
	wdname="$(basename "$(ezpz_get_working_dir)")"
	local pyname
	local env_name
	env_name="${wdname}"
	if [[ -n "${python_root}" ]]; then
		log_message INFO "  - Found python root at: ${CYAN}${python_root}${RESET}"
		pyname="$(basename "${python_root}")"
		env_name="${env_name}-${pyname}"
	fi
	# else
	#     log_message WARN "  - Python root is not set. Using only working dir name for venv."
	# fi
	local ptmodstr
	if command -v module &>/dev/null; then
		ptmodstr="$(module list 2>&1 | grep -E "py-torch" | awk '{print $NF}')"
		if [[ -n "${ptmodstr}" ]]; then
			env_name="${env_name}-pt$(basename "${ptmodstr}")"
		fi
	fi
	env_name=$(echo "${env_name}" | sed -E 's/python([0-9\.]+)/py\1/')
	echo "${wd}/venvs/$(ezpz_get_machine_name)/${env_name}"
}

# -----------------------------------------------------------------------------
# @description Prepend a single directory to LD_LIBRARY_PATH, idempotently.
# Moves any existing occurrence to the front; no-op if already first.
_ezpz_prepend_ld_library_path() {
	local dir="$1"
	[[ -d "${dir}" ]] || return 0
	case ":${LD_LIBRARY_PATH:-}:" in
		":${dir}:"*)
			return 0
			;;
	esac
	local _cleaned=":${LD_LIBRARY_PATH:-}:"
	_cleaned="${_cleaned//:${dir}:/:}"
	_cleaned="${_cleaned#:}"
	_cleaned="${_cleaned%:}"
	export LD_LIBRARY_PATH="${dir}${_cleaned:+:${_cleaned}}"
	log_message INFO "  - Prepended ${CYAN}${dir}${RESET} to LD_LIBRARY_PATH"
}

# -----------------------------------------------------------------------------
# @description Remove every occurrence of a directory from LD_LIBRARY_PATH.
_ezpz_remove_ld_library_path() {
	local dir="$1"
	# Wrap with colons on both sides so a match works whether dir is
	# first, middle, last, or the only entry.
	local _cleaned=":${LD_LIBRARY_PATH:-}:"
	_cleaned="${_cleaned//:${dir}:/:}"
	_cleaned="${_cleaned#:}"
	_cleaned="${_cleaned%:}"
	export LD_LIBRARY_PATH="${_cleaned}"
}

# -----------------------------------------------------------------------------
# @description Fix accelerator library paths that callers otherwise have to
# hand-roll (issue #308). Called at the end of `ezpz_activate_venv` and
# `ezpz_setup` (after the venv is active / modules loaded).
#
# XPU (Aurora, Sunspot): a torch wheel newer than the loaded oneAPI module
#   ships its own Unified Runtime / SYCL / UMF / TCM libs inside the venv.
#   They must come BEFORE the system oneAPI paths on LD_LIBRARY_PATH, or
#   `import torch` dies with `libsycl.so.9: undefined symbol: urGraphGetIdExp`.
#   Prepending all of `${VIRTUAL_ENV}/lib` also shadows the system MPI /
#   libfabric (the venv ships its own OpenMPI/mpi4py), which breaks PMIx on
#   multi-node launches -- so we link ONLY the UR/SYCL/UMF/TCM family into a
#   small directory under the cache dir and prepend that instead. Set
#   EZPZ_LIBPATH_CACHE to override the cache root (default
#   ${XDG_CACHE_HOME:-$HOME/.cache}/ezpz/libpath-xpu/<venv-key>).
#
# Cray CUDA (Polaris, Sirius): pip's mpi4py dlopens the generic `libmpi.so.12`,
#   which Cray MPICH does not ship under that name; the ABI build lives in
#   `${CRAY_MPICH_DIR}/lib-abi-mpich/libmpi.so.12` (symlink to
#   `../lib/libmpi_nvidia.so.12`). We create a tiny cache dir holding
#   `libmpi.so.12 -> ${CRAY_MPICH_DIR}/lib-abi-mpich/libmpi.so.12` (falling
#   back to `lib/libmpi.so.12`, then to a symlink `libmpi.so.12 ->
#   lib/libmpi.so`) and prepend that. Also exports MPICH_GPU_SUPPORT_ENABLED
#   (default 0; see below) and PALS_TRANSFER=0.
#
# MPICH_GPU_SUPPORT_ENABLED: historically `ezpz_load_modules_polaris`
#   exported =1 (for JAX/CUDA-aware MPI). pip mpi4py is not linked against
#   Cray GTL, so MPI_Init aborts with "GPU_SUPPORT_ENABLED is requested, but
#   GTL library is not linked" when this is 1. The default is now 0 on the
#   Cray path. Set EZPZ_MPICH_GPU_SUPPORT_ENABLED=1 to restore the old
#   behavior; an explicitly-set MPICH_GPU_SUPPORT_ENABLED is honored as-is.
#
# Set EZPZ_SKIP_LIBPATH_SETUP=1 to disable this whole block (debugging).
_ezpz_libpath_cache_dir() {
	local key
	key="$(basename "${VIRTUAL_ENV:-novenv}")-$(printf '%s' "${1:-x}" | cksum | cut -d' ' -f1)"
	printf '%s/%s' "${EZPZ_LIBPATH_CACHE:-${XDG_CACHE_HOME:-${HOME}/.cache}/ezpz/libpath}" "${key}"
}

# Fingerprint the accelerator libs present in the venv. Used as the cache
# validity token so a recreated or upgraded venv re-links instead of serving
# a stale inventory forever.
_ezpz_libpath_fingerprint() {
	local venv="$1" lib
	for lib in "${venv}"/lib/libur_* \
	           "${venv}"/lib/libsycl.so* \
	           "${venv}"/lib/libumf* \
	           "${venv}"/lib/libtcm* \
	           "${venv}"/lib/python*/site-packages/torch/lib/libsycl.so* \
	           "${venv}"/lib/python*/site-packages/torch/lib/libur_* \
	           "${venv}"/lib/python*/site-packages/torch/lib/libumf* \
	           "${venv}"/lib/python*/site-packages/torch/lib/libtcm*; do
		[[ -e "${lib}" ]] || continue
		printf '%s\n' "${lib}"
	done | LC_ALL=C sort | cksum | cut -d' ' -f1
}

ezpz_fix_accelerator_libpaths() {
	if [[ "${EZPZ_SKIP_LIBPATH_SETUP:-0}" == "1" ]]; then
		log_message INFO "  - EZPZ_SKIP_LIBPATH_SETUP=1; skipping accelerator library path setup"
		return 0
	fi

	# --- Cray CUDA (Polaris, Sirius) ---------------------------------------
	local cray_mpi="${CRAY_MPICH_DIR:-${MPICH_DIR:-}}"
	if [[ -n "${cray_mpi}" ]]; then
		local mpi_src=""
		for candidate in \
			"${cray_mpi}/lib-abi-mpich/libmpi.so.12" \
			"${cray_mpi}/lib/libmpi.so.12" \
			"${cray_mpi}/lib64/libmpi.so.12"; do
			[[ -e "${candidate}" ]] && { mpi_src="${candidate}"; break; }
		done
		# Cray MPICH often ships only libmpi.so / libmpi_nvidia.so.12; alias it.
		if [[ -z "${mpi_src}" ]]; then
			for candidate in "${cray_mpi}/lib/libmpi.so" "${cray_mpi}/lib64/libmpi.so"; do
				[[ -e "${candidate}" ]] && { mpi_src="${candidate}"; break; }
			done
		fi
		if [[ -n "${mpi_src}" ]]; then
			local cache
			cache="$(_ezpz_libpath_cache_dir "${mpi_src}")"
			if [[ ! -e "${cache}/.complete" ]]; then
				mkdir -p "${cache}" || return 0
				ln -sfn "${mpi_src}" "${cache}/libmpi.so.12"
				touch "${cache}/.complete"
			fi
			_ezpz_prepend_ld_library_path "${cache}"
		else
			log_message WARN "  - Cray MPICH at ${cray_mpi}: no libmpi.so(.12) found; libmpi.so.12 NOT added to LD_LIBRARY_PATH"
		fi
		export MPICH_GPU_SUPPORT_ENABLED="${EZPZ_MPICH_GPU_SUPPORT_ENABLED:-${MPICH_GPU_SUPPORT_ENABLED:-0}}"
		export PALS_TRANSFER="${PALS_TRANSFER:-0}"
		log_message INFO "  - Cray MPICH: MPICH_GPU_SUPPORT_ENABLED=${MPICH_GPU_SUPPORT_ENABLED} PALS_TRANSFER=${PALS_TRANSFER}"
	fi

	# --- XPU (Aurora, Sunspot): link only the UR/SYCL/UMF/TCM family ----
	local venv="${VIRTUAL_ENV:-}"
	[[ -z "${venv}" ]] && return 0
	[[ -d "${venv}/lib" ]] || return 0
	local fp cache stamp
	fp="$(_ezpz_libpath_fingerprint "${venv}")"
	cache="$(_ezpz_libpath_cache_dir "${venv}")"
	stamp="${cache}/.fingerprint"
	if [[ "${fp}" != "$(cat "${stamp}" 2>/dev/null)" ]]; then
		mkdir -p "${cache}" || return 0
		find "${cache}" -mindepth 1 -maxdepth 1 ! -name '.fingerprint' -delete 2>/dev/null || true
		local found=0 lib
		for lib in "${venv}"/lib/libur_* \
		           "${venv}"/lib/libsycl.so* \
		           "${venv}"/lib/libumf* \
		           "${venv}"/lib/libtcm* \
		           "${venv}"/lib/python*/site-packages/torch/lib/libsycl.so* \
		           "${venv}"/lib/python*/site-packages/torch/lib/libur_* \
		           "${venv}"/lib/python*/site-packages/torch/lib/libumf* \
		           "${venv}"/lib/python*/site-packages/torch/lib/libtcm*; do
			[[ -e "${lib}" ]] || continue
			ln -sfn "${lib}" "${cache}/$(basename "${lib}")"
			found=1
		done
		if [[ "${found}" == "1" ]]; then
			printf '%s' "${fp}" > "${stamp}"
		else
			rm -f "${stamp}"
		fi
	fi
	[[ -f "${stamp}" ]] && _ezpz_prepend_ld_library_path "${cache}"
	return 0
}

# -----------------------------------------------------------------------------
# @description Activate a Python venv AND prepend its bundled libs to
# LD_LIBRARY_PATH.
#
# Why the LD_LIBRARY_PATH step matters: pip/uv wheels for accelerator builds
# (e.g. torch+xpu) ship their own runtime libs under `${VIRTUAL_ENV}/lib`
# (libsycl, libur_loader, ...). If `ezpz_load_modules` (or a system oneAPI
# module) put an OLDER copy of those libs on LD_LIBRARY_PATH, it shadows the
# wheel's bundled ones and `import torch` dies with errors like:
#   ImportError: libsycl.so.9: undefined symbol: urDeviceWaitExp, ...
# LD_LIBRARY_PATH takes precedence over a library's own RUNPATH ($ORIGIN), so
# the only robust fix is to prepend `${VIRTUAL_ENV}/lib` AFTER module setup.
#
# - Usage:
#     ezpz_activate_venv [venv_dir]
#   With no argument, defaults to `${WORKING_DIR:-$(pwd)}/.venv`.
#
# - Behavior / fallbacks:
#   - If `venv_dir/bin/activate` exists: source it, then prepend its lib dir.
#   - Else if a venv is already active (`VIRTUAL_ENV` set): skip activation but
#     still (re-)prepend its lib dir — useful right after `ezpz_load_modules`.
#   - Else: warn and return 1 (does NOT create a venv; use
#     `ezpz_setup_uv_venv` / `ezpz_build_new_uv_venv` for that).
#   - Ensures `${VIRTUAL_ENV}/lib` is FIRST on LD_LIBRARY_PATH: no-op if it
#     already is; otherwise any existing occurrence is removed and it is
#     prepended (so a present-but-not-first entry — e.g. when modules were
#     loaded after activation — is correctly moved to the front).
#   - Skipped if `${VIRTUAL_ENV}/lib` doesn't exist (e.g. a plain CPU venv).
ezpz_activate_venv() {
	local venv_dir fpactivate
	venv_dir="${1:-${WORKING_DIR:-$(pwd)}/.venv}"
	# Normalize trailing slash.
	venv_dir="${venv_dir%/}"
	fpactivate="${venv_dir}/bin/activate"

	if [[ -f "${fpactivate}" ]]; then
		log_message INFO "  - Activating venv at: ${CYAN}${venv_dir}${RESET}"
		# shellcheck disable=SC1090
		source "${fpactivate}" || {
			log_message ERROR "  - Failed to source ${fpactivate}"
			return 1
		}
	elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
		log_message INFO "  - No activate script at ${CYAN}${venv_dir}${RESET}; using already-active venv: ${CYAN}${VIRTUAL_ENV}${RESET}"
	else
		log_message WARN "  - No venv found at ${CYAN}${venv_dir}${RESET} and no VIRTUAL_ENV active."
		log_message WARN "  - Skipping activation. Create one with ezpz_setup_uv_venv (or uv venv .venv)."
		return 1
	fi

	# Ensure the venv's bundled libs are FIRST on LD_LIBRARY_PATH so
	# wheel-shipped runtime libs win over any module-provided copies.
	#
	# Being merely *present* is not enough: if the venv was activated first
	# and `ezpz_load_modules` later prepended the system oneAPI, the venv lib
	# is present-but-not-first and its libs are still shadowed. So:
	#   - if it's already the FIRST entry, no-op;
	#   - otherwise strip any existing occurrence(s) and prepend, so it
	#     always ends up at the front.
	local venv_lib="${VIRTUAL_ENV:-${venv_dir}}/lib"
	if [[ -d "${venv_lib}" ]]; then
		case ":${LD_LIBRARY_PATH:-}:" in
			":${venv_lib}:"*)
				log_message INFO "  - ${CYAN}${venv_lib}${RESET} already first on LD_LIBRARY_PATH"
				;;
			*)
				# Remove any existing occurrence(s) of venv_lib, then prepend.
				# Wrap in leading/trailing ':' so first/middle/last all match
				# the same way, strip venv_lib, collapse doubled ':', and trim
				# the sentinel colons.
				local _cleaned=":${LD_LIBRARY_PATH:-}:"
				_cleaned="${_cleaned//:${venv_lib}:/:}"
				_cleaned="${_cleaned#:}"
				_cleaned="${_cleaned%:}"
				export LD_LIBRARY_PATH="${venv_lib}${_cleaned:+:${_cleaned}}"
				log_message INFO "  - Prepended ${CYAN}${venv_lib}${RESET} to LD_LIBRARY_PATH"
				;;
		esac
	fi

	# Wheel-specific accelerator lib dirs + Cray MPICH path (issue #308).
	ezpz_fix_accelerator_libpaths
}

# -----------------------------------------------------------------------------
# @description Set up a standard Python `venv` on top of an active Conda environment.
# Creates a venv named after the Conda environment in a central 'venvs' directory.
# Activates the created venv. Inherits system site packages.
#
# Note: Similar purpose to `ezpz_setup_uv_venv` but uses the built-in `venv` module.
#
# Relies on:
#   - `CONDA_PREFIX` environment variable must be set.
#   - `WORKING_DIR` environment variable must be set.
#   - `python3` command must exist and point to the Conda Python.
#
# Usage:
#   ezpz_setup_venv_from_conda
#
# Side Effects:
#   Creates a virtual environment under "${WORKING_DIR}/venvs/".
#   Activates the created virtual environment. Prints status messages.
#   Returns 1 on failure. Exports CONDA_NAME, VENV_DIR.
# -----------------------------------------------------------------------------
ezpz_setup_venv_from_conda() {
	# local python_root="${CONDA_PREFIX:-${PYTHON_ROOT:-${PYTHONUSERBASE}}}"
	local python_root
	python_root=$(ezpz_get_python_root)
	if [[ -z "${python_root}" ]]; then
		log_message ERROR "  - Python root is not set. Cannot create venv."
		return 1
	fi
	local require_venv="${REQUIRE_VIRTUAL_ENV:-${REQUIRE_VENV:-1}}"
	if [[ "${require_venv}" -ne 1 ]]; then
		log_message INFO "  - NO_REQUIRE_VIRTUAL_ENV not set, not requiring VIRTUAL_ENV to be set."
		log_message INFO "  - Detected python root at: ${CYAN}${python_root}${RESET}"
		return 0
	else
		log_message INFO "  - Found python root at ${CYAN}${python_root}${RESET}"
		local wdname
		wdname="$(basename "$(ezpz_get_working_dir)")"
		local pyname
		pyname="$(basename "${python_root}")"
		# Conda module roots are all named mconda3, so basename alone reuses
		# a venv created on top of an older Torch/Python stack. Include the
		# dated parent directory in the cache key for module-managed roots.
		if [[ "${pyname}" == "mconda3" && "${python_root}" == *"/mconda3" ]]; then
			local conda_release
			conda_release="$(basename "$(dirname "${python_root}")")"
			if [[ "${conda_release}" =~ ^[0-9]{4}-[0-9]{2}(-[0-9]{2})?$ ]]; then
				pyname="${pyname}-${conda_release}"
			fi
		fi
		local env_name
		env_name="${wdname}-${pyname}"
		local ptmodstr
		ptmodstr="$(module list 2>&1 | grep -E "py-torch" | awk '{print $NF}')"
		if [[ -n "${ptmodstr}" ]]; then
			env_name="${env_name}-pt$(basename "${ptmodstr}")"
		fi
		env_name=$(echo "${env_name}" | sed -E 's/python([0-9\.]+)/py\1/')
		# CONDA_NAME=$(basename "${python_root}") && export CONDA_NAME
		if [[ -z "${VIRTUAL_ENV:-}" ]]; then
			log_message INFO "  - No VIRTUAL_ENV found in environment!"
			# log_message INFO "Trying to setup venv from ${GREEN}${CYAN}${RESET}..."
			VENV_DIR="${WORKING_DIR}/venvs/$(ezpz_get_machine_name)/${env_name}"
			log_message INFO "  - Looking for venv in venvs/$(ezpz_get_machine_name)/${CYAN}${env_name}${RESET}..."
			local fpactivate
			fpactivate="${VENV_DIR}/bin/activate"
			# make directory if it doesn't exist
			[[ ! -d "${VENV_DIR}" ]] && mkdir -p "${VENV_DIR}"
			if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
				log_message INFO "  - Creating venv (on top of ${GREEN}${env_name}${RESET}) in ${VENV_DIR}..."
				if command -v uv >/dev/null 2>&1; then
					log_message INFO "  - Using uv for venv creation"
				else
					log_message INFO "  - uv not found, installing..."
					ezpz_install_uv
					# else
					# log_message INFO "  - Using python for venv creation"
					# python3 -m venv "${VENV_DIR}" --system-site-packages
				fi
				uv venv --python="$(which python3)" --system-site-packages "${VENV_DIR}"
				# ezpz_link_dotvenv "${VENV_DIR}"
				# shellcheck disable=SC1090,SC1091
				source "${VENV_DIR}/bin/activate" || {
					log_message ERROR "  - Failed to source ${fpactivate} after creation."
					return 1
				}
			elif [[ -f "${VENV_DIR}/bin/activate" ]]; then
				log_message INFO "  - Activating existing venv in VENV_DIR=venvs/${CYAN}${env_name}${RESET}"
				# shellcheck disable=SC1090
				[ -f "${fpactivate}" ] && log_message INFO "  - Found ${fpactivate}" && source "${fpactivate}" && return 0
			else
				log_message ERROR "  - Unable to locate ${VENV_DIR}/bin/activate"
				return 1
			fi
		fi
	fi
	# fi

}

# -----------------------------------------------------------------------------
# @description Set up a standard Python `venv` on top of an active python build.
# Creates a venv named after the PYTHONUSERBASE environment in a central 'venvs' directory.
# Activates the created venv. Inherits system site packages.
#
# Note: Similar purpose to `ezpz_setup_uv_venv` but uses the built-in `venv` module.
#
# Relies on:
#   - `PYTHONUSERBASE` environment variable must be set.
#   - `WORKING_DIR` environment variable must be set.
#   - `python3` command must exist and point to the Conda Python.
#
# Usage:
#   ezpz_setup_venv_from_pythonuserbase
#
# Side Effects:
#   Creates a virtual environment under "${WORKING_DIR}/venvs/".
#   Activates the created virtual environment. Prints status messages.
#   Returns 1 on failure. Exports CONDA_NAME, VENV_DIR.
# -----------------------------------------------------------------------------
ezpz_setup_venv_from_pythonuserbase() {
	python_prefix="$(basename "${PYTHONUSERBASE:-}")"
	local wd="${WORKING_DIR:-$(python3 -c 'import os; print(os.getcwd())')}"
	if [[ -z "${python_prefix:-}" ]]; then
		log_message ERROR "  - python_prefix is not set. Cannot create venv."
		return 1
	else
		log_message INFO "  - Found python at ${CYAN}${python_prefix}${RESET}"
		PYTHON_NAME=$(basename "${python_prefix}") && export PYTHON_NAME
		if [[ -z "${VIRTUAL_ENV:-}" ]]; then
			log_message INFO "  - No VIRTUAL_ENV found in environment!"
			# log_message INFO "Trying to setup venv from ${GREEN}${CYAN}${RESET}..."
			VENV_DIR="${wd}/venvs/$(ezpz_get_machine_name)/${PYTHON_NAME}"
			log_message INFO "  - Looking for venv in venvs/$(ezpz_get_machine_name)/${CYAN}${PYTHON_NAME}${RESET}..."
			local fpactivate
			fpactivate="${VENV_DIR}/bin/activate"
			export VENV_DIR
			# make directory if it doesn't exist
			[[ ! -d "${VENV_DIR}" ]] && mkdir -p "${VENV_DIR}"
			if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
				log_message INFO "  - Creating venv (on top of ${GREEN}${PYTHON_NAME}${RESET}) in VENV_DIR..."
				python3 -m venv "${VENV_DIR}" --system-site-packages
				# ezpz_link_dotvenv "${VENV_DIR}"
				# shellcheck disable=SC1090,SC1091
				source "${VENV_DIR}/bin/activate" || {
					log_message ERROR "  - Failed to source ${fpactivate} after creation."
					return 1
				}
			elif [[ -f "${VENV_DIR}/bin/activate" ]]; then
				log_message INFO "  - Activating existing venv in VENV_DIR=venvs/${CYAN}${PYTHON_NAME}${RESET}"
				# shellcheck disable=SC1090
				[ -f "${fpactivate}" ] && log_message INFO "  - Found ${fpactivate}" && source "${fpactivate}" && return 0
			else
				log_message ERROR "  - Unable to locate ${VENV_DIR}/bin/activate"
				return 1
			fi
		fi
	fi

}

ezpz_get_python_root() {
	local python_root
	python_root="${CONDA_PREFIX:-${PYTHON_ROOT:-${PYTHONUSERBASE:-${VIRTUAL_ENV:-}}}}"
	echo "${python_root}"
}

# -----------------------------------------------------------------------------
# @brief Main Python environment setup function.
#
# @example:
#   ezpz_setup_python
#
# @description
#    Relies on:
#      - `ezpz_setup_conda`
#      - ~~`ezpz_setup_venv_from_conda` (or `ezpz_setup_uv_venv`)~~
#      - `ezpz_setup_uv_venv`
#      - `CONDA_PREFIX`, `VIRTUAL_ENV` environment variables.
#      - `which python3`
#
#    Side Effects:
#      Activates Conda and/or venv environments. Exports PYTHON_EXEC.
#      Prints status messages. Returns 1 on failure.
#
#    1. Setup `conda`
#       - if `conda` nonempty, and `venv` empty, use `conda` to setup `venv`.
#       - if `venv` nonempty, and `conda` empty, what do (???)
#       - if `venv` nonempty and `conda` nonempty, use these
#       - if `conda` empty and `venv` empty:
#          - if `hostname == x4*`, we're on Aurora
#          - if `hostname == x1*`, we're on Sunspot
#          - if `hostname == x3*`, we're on Polaris
#          - if `hostname == nid*`, we're on Perlmutter
#          - otherwise, you're on you're own
#
#    2. Activate (creating, if necessary) a `venv` on top of `base` conda
#       - use the $CONDA_PREFIX to create a venv in
#         `Megatron-DeepSpeed/venvs/${CONDA_PREFIX}`
#         - activate and use this
#
#    3. Print info about which python we're using
# -----------------------------------------------------------------------------
ezpz_setup_python_alcf() {
	log_message INFO "[${CYAN}PYTHON${RESET}]"
	local python_root
	python_root=$(ezpz_get_python_root)
	local virtual_env="${VIRTUAL_ENV:-}"

	# Scenario 1: Neither Conda nor venv active -> Setup Conda then venv
	if [[ -z "${python_root}" && -z "${virtual_env}" ]]; then
		log_message INFO "  - No conda_prefix OR pythonuserbase OR virtual_env found in environment. Setting up conda..."
		if ! ezpz_setup_conda; then
			log_message ERROR "  - ezpz_setup_conda failed."
			return 1
		fi
		# Re-check conda_prefix after setup attempt
		# conda_prefix="${CONDA_PREFIX:-}"
		python_root=$(ezpz_get_python_root)
		if [[ -z "${python_root}" ]]; then
			log_message ERROR "  - CONDA_PREFIX still not set after ezpz_setup_conda."
			return 1
		else
			# Now attempt to set up venv on top of the activated conda
			log_message INFO "  - Found Python at ${CYAN}${python_root}${RESET}"
			if ! ezpz_setup_venv_from_conda; then
				log_message ERROR "  - ezpz_setup_venv_from_conda failed."
				return 1
			fi
		fi

		# Scenario 2: Conda active, venv not active -> Setup venv
	elif [[ -n "${python_root}" && -z "${virtual_env}" ]]; then
		log_message INFO "  - Conda active, conda=${GREEN}${python_root}${RESET}..."
		log_message INFO "  - No virtual_env found in environment"
		# log_message INFO "Setting up venv from"
		if ! ezpz_setup_venv_from_conda; then
			log_message ERROR "  - ezpz_setup_venv_from_conda failed."
			return 1
		fi

		# Scenario 3: Venv active, Conda not active (less common/intended)
	elif [[ -n "${virtual_env}" && -z "${python_root}" ]]; then
		log_message INFO "  - No conda_prefix found."
		log_message INFO "  - Using virtual_env from: ${CYAN}${virtual_env}${RESET}"

		# Scenario 4: Both Conda and venv active
	elif [[ -n "${virtual_env}" && -n "${python_root}" ]]; then
		log_message INFO "  - Found both conda_prefix and virtual_env in environment."
		log_message INFO "  - Using conda from: ${GREEN}${python_root}${RESET}"
		log_message INFO "  - Using venv from: ${CYAN}${virtual_env}${RESET}"
	fi

	# Verify python3 is available and export path
	local python_exec
	if ! python_exec=$(which python3); then
		log_message ERROR "  - python3 command not found in PATH."
		return 1
	fi
	log_message INFO "  - Using python from: ${CYAN}$(which python3)${RESET}"
	export PYTHON_EXEC="${python_exec}"
}

ezpz_load_python_modules_nersc() {
	module load cudatoolkit gcc-native pytorch cudnn nccl
	module load PrgEnv-nvidia mpich gcc-native cudatoolkit pytorch cudnn nccl
}

ezpz_get_python_prefix_nersc() {
	local pythonuserbase
	local python_prefix
	pythonuserbase=$(basename "${PYTHONUSERBASE:-}")
	python_prefix="${CONDA_PREFIX:-${python_prefix:-${pythonuserbase}}}"
	echo "${python_prefix}"
}

ezpz_setup_python_nersc() {
	# log_message INFO "${CYAN}[ezpz_setup_python]${RESET} Setting up Python environment for NERSC..."
	ezpz_load_python_modules_nersc
	local virtual_env
	local pythonuserbase
	local python_prefix
	virtual_env="${VIRTUAL_ENV:-}"
	python_prefix="$(ezpz_get_python_prefix_nersc)"
	log_message INFO "[${CYAN}PYTHON${RESET}]"
	# Scenario 1: Neither PYTHONUSERBASE nor venv active -> Setup Conda then venv
	if [[ -z "${python_prefix}" && -z "${virtual_env}" ]]; then
		log_message INFO "  - No python_prefix OR virtual_env found in environment. Setting up python..."
		if ! ezpz_load_python_modules_nersc; then
			log_message ERROR "  - ezpz_load_python_modules_nersc failed."
			return 1
		fi
		# Re-check python_prefix after setup attempt
		python_prefix="$(ezpz_get_python_prefix_nersc)"
		if [[ -z "${python_prefix}" ]]; then
			log_message ERROR "  - python_prefix still not set after ezpz_load_python_modules_nersc."
			return 1
		fi
		# Now attempt to set up venv on top of the activated pythonuserbase
		if ! ezpz_setup_venv_from_pythonuserbase; then
			log_message ERROR "  - ezpz_setup_venv_from_pythonuserbase failed."
			return 1
		fi
		# Scenario 2: python_prefix active, venv not active -> Setup venv
	elif [[ -n "${python_prefix}" && -z "${virtual_env}" ]]; then
		log_message INFO "  - Python prefix found python_prefix=${GREEN}${python_prefix}${RESET}..."
		log_message INFO "  - No virtual_env found in environment"
		if ! ezpz_setup_venv_from_pythonuserbase; then
			log_message ERROR "  - ezpz_setup_venv_from_pythonuserbase failed."
			return 1
		fi
		# Scenario 3: Venv active, python_prefix not active (less common/intended)
	elif [[ -n "${virtual_env}" && -z "${python_prefix}" ]]; then
		log_message INFO "  - No python_prefix found."
		log_message INFO "  - Using virtual_env from: ${CYAN}${virtual_env}${RESET}"
		# Scenario 4: Both python_prefix and venv active
	elif [[ -n "${virtual_env}" && -n "${python_prefix}" ]]; then
		log_message INFO "  - Found both python_prefix and virtual_env in environment."
		log_message INFO "  - Using python_prefix from: ${GREEN}${python_prefix}${RESET}"
		log_message INFO "  - Using venv from: ${CYAN}${virtual_env}${RESET}"
	fi
	# Verify python3 is available and export path
	local python_exec
	if ! python_exec=$(which python3); then
		log_message ERROR "  - python3 command not found in PATH."
		return 1
	fi
	log_message INFO "  - Using python from: ${CYAN}$(which python3)${RESET}"
	export PYTHON_EXEC="${python_exec}"
}

ezpz_assert_python_env_active() {
	# Post-condition for python setup: SOMETHING must actually be active.
	#
	# Checking return codes is not enough on its own -- the bug in #216 was
	# a path that returned 0 having done nothing. This verifies the
	# OUTCOME instead of trusting the steps: if python3 is still the system
	# interpreter and neither a venv nor a conda prefix is active, the
	# setup did not happen, whatever it reported.
	#
	# Two ways to reach this state on ALCF, both silent:
	#
	#   1. `bash script.sh` (no -l) does not define the `module` function,
	#      so ezpz_setup_conda_{sunspot,aurora}'s `module load frameworks`
	#      is a no-op -- there is no shell function to run. Under `bash -l`
	#      the same call succeeds and setup works, which is why this
	#      reproduces from a script but not from an interactive shell.
	#   2. `module load frameworks` with NO version silently loads nothing
	#      and exits 0, so the version must be explicit.
	local py py_real
	py="$(command -v python3 2>/dev/null || true)"

	# Accept ANY python root ezpz itself recognizes, not just a venv or
	# conda: ezpz_get_python_root also honors PYTHON_ROOT and
	# PYTHONUSERBASE, and a PYTHONUSERBASE-only setup (no venv) is a
	# supported configuration. Rejecting it here would turn a working
	# setup into a hard failure -- worse than the bug this guards.
	if [[ -n "$(ezpz_get_python_root)" ]]; then
		return 0
	fi

	# Canonicalize before comparing: a shim or symlink such as
	# /usr/local/bin/python3 -> /usr/bin/python3 has a non-system-looking
	# path, and comparing the un-resolved name would accept it and
	# reinstate the very silent-success this exists to catch.
	if [[ -n "${py}" ]]; then
		py_real="$(readlink -f -- "${py}" 2>/dev/null || python3 -c 'import os,sys; print(os.path.realpath(sys.executable))' 2>/dev/null || echo "${py}")"
		case "${py_real}" in
		/usr/bin/python3* | /bin/python3* | /usr/local/bin/python3*) ;;
		*)
			# A genuinely non-system python3 (e.g. module-provided).
			return 0
			;;
		esac
	fi
	log_message ERROR "Python environment setup did NOT take effect."
	log_message ERROR "  - python3          : ${py:-<not found>}"
	log_message ERROR "  - VIRTUAL_ENV      : ${VIRTUAL_ENV:-<unset>}"
	log_message ERROR "  - CONDA_PREFIX     : ${CONDA_PREFIX:-<unset>}"
	log_message ERROR "  - frameworks module: ${LMOD_FAMILY_FRAMEWORKS:-<none loaded>}"
	log_message ERROR "Load a frameworks module FIRST, with an explicit version:"
	log_message ERROR "    module load frameworks/2026.1.0   # bare 'frameworks' loads nothing"
	if [[ "$(type -t module 2>/dev/null || true)" == "" ]]; then
		log_message ERROR "NOTE: \`module\` is not defined in this shell, so any"
		log_message ERROR "      'module load' inside ezpz was a silent no-op."
		log_message ERROR "      Run the script with \`bash -l\` (login shell), or"
		log_message ERROR "      source your lmod init before calling ezpz_setup_env."
	elif [[ -z "${MODULEPATH:-}" ]]; then
		# `module` exists but MODULEPATH does not. Sourcing lmod's init
		# defines the FUNCTION; the site MODULEPATH comes from the login
		# profile. So a script can pass a `command -v module` check and
		# still have every `module load` fail with
		#
		#     Lmod Warning: MODULEPATH is undefined.
		#     Lmod has detected the following error: The following
		#     module(s) are unknown: "frameworks/2026.1.0"
		#
		# Observed under PBS, which runs job scripts non-login: torch then
		# imported from the wrong prefix and died on a missing
		# libmkl_intel_lp64.so, naming neither lmod nor the module.
		log_message ERROR "NOTE: \`module\` is defined but MODULEPATH is EMPTY, so"
		log_message ERROR "      every 'module load' reported 'unknown module'."
		log_message ERROR "      Sourcing lmod's init is NOT enough -- it defines the"
		log_message ERROR "      function but not the site module path. Use a login"
		log_message ERROR "      shell. In a PBS/Slurm job script:"
		log_message ERROR "          #!/bin/bash -l"
		log_message ERROR "      or re-exec once at the top of the script:"
		log_message ERROR "          [ -z \"\${_RELOGIN:-}\" ] && export _RELOGIN=1 && exec bash -l \"\$0\" \"\$@\""
	fi
	log_message ERROR "Then re-run ezpz_setup_env."
	return 1
}

ezpz_setup_python() {
	local venv_override="${1:-}"
	local scheduler_type
	scheduler_type=$(ezpz_get_scheduler_type)
	if [[ "${scheduler_type}" == "pbs" ]]; then
		# Propagate the return code. This used to be an unconditional
		# `return 0`, which threw away every failure ezpz_setup_python_alcf
		# detects -- so ezpz_setup_env printed "[OK] Finished" while
		# nothing had been activated, and the job only failed later with
		# `ModuleNotFoundError: No module named torch` (#216).
		if ! ezpz_setup_python_alcf; then
			log_message ERROR "  - ezpz_setup_python_alcf failed."
			return 1
		fi
		ezpz_assert_python_env_active || return 1
		return 0
	elif [[ "${scheduler_type}" == "slurm" ]]; then
		if ! ezpz_setup_python_nersc; then
			log_message ERROR "  - ezpz_setup_python_nersc failed."
			return 1
		fi
		ezpz_assert_python_env_active || return 1
		return 0
	else
		# if [[ "${scheduler_type}" == "unknown" ]]; then
		log_message WARN "  - Unable to determine scheduler type."
		log_message INFO "  - Using uv to create a virtual environment with PYTHON_VERSION=${PYTHON_VERSION:-${DEFAULT_PYTHON_VERSION:-3.12}}"
		if [[ -n "${venv_override}" ]]; then
			log_message INFO "  - Using venv override: ${CYAN}${venv_override}${RESET}"
			if ! ezpz_setup_new_uv_venv "${PYTHON_VERSION:-${DEFAULT_PYTHON_VERSION:-3.12}}" "${venv_override}"; then
				log_message ERROR "  - ezpz_setup_new_uv_venv failed."
				return 1
			else
				return 0
			fi
		fi
		if ! ezpz_setup_new_uv_venv "${PYTHON_VERSION:-${DEFAULT_PYTHON_VERSION:-3.12}}"; then
			log_message ERROR "  - ezpz_setup_new_uv_venv failed."
			return 1
		else
			return 0
		fi
	fi
}

whereAmI() {
	python3 -c 'import os; print(os.getcwd())'
}

join_by() {
	local d=${1-} f=${2-}
	if shift 2; then
		printf %s "$f" "${@/#/$d}"
	fi
}

ezpz_parse_hostfile() {
	if [[ "$#" != 1 ]]; then
		echo "Expected exactly one argument: hostfile"
		echo "Received: $#"
	fi
	hf="$1"
	num_hosts=$(ezpz_get_num_hosts "${hf}")
	num_gpus_per_host=$(ezpz_get_num_gpus_per_host)
	num_gpus=$((num_hosts * num_gpus_per_host))
	echo "${num_hosts}" "${num_gpus_per_host}" "${num_gpus}"
}

# Succeed when PALS `mpiexec` should get `--no-transfer`.
#
# PALS copies the executable to each node by default. For `python3` the copy
# (/var/run/palsd/<id>/files/0/python3) has no pyvenv.cfg beside it, so every
# rank runs the BASE interpreter instead of the job's venv (Polaris job
# 7905981). Mirrors `ezpz.pbs._pals_no_transfer`: EZPZ_MPI_TRANSFER=1/true/yes
# keeps PALS' transfer, 0/false/no forces --no-transfer, otherwise detect PALS
# by the resolved mpiexec path.
ezpz_pals_no_transfer() {
	local v m
	v="$(printf '%s' "${EZPZ_MPI_TRANSFER:-}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
	case "${v}" in
	1 | true | yes) return 1 ;;
	0 | false | no) return 0 ;;
	esac
	m="$(command -v mpiexec 2>/dev/null)" || return 1
	[[ -n "${m}" ]] || return 1
	m="$(readlink -f "${m}" 2>/dev/null || printf '%s' "${m}")"
	[[ "${m}" == */pals/* ]]
}

ezpz_get_dist_launch_cmd() {
	if [[ "$#" != 1 ]]; then
		echo "Expected exactly one argument: hostfile"
		echo "Received: $#"
	fi
	hf="$1"
	mn=$(ezpz_get_machine_name)
	num_hosts=$(ezpz_get_num_hosts "${hf}")
	num_gpus_per_host=$(ezpz_get_num_gpus_per_host)
	num_gpus="$((num_hosts * num_gpus_per_host))"
	num_cores_per_host=$(getconf _NPROCESSORS_ONLN)
	num_cpus_per_host=$((num_cores_per_host / 2))
	if [[ "${num_gpus_per_host}" -ge 0 ]]; then
		depth="$((num_cpus_per_host / num_gpus_per_host))"
		# depth=$((num_cpus_per_host / num_gpus_per_host))
	else
		log_message WARN "  - num_gpus_per_host is zero or negative, setting depth=1"
		depth=1
	fi

	scheduler_type=$(ezpz_get_scheduler_type)
	if [[ "${scheduler_type}" == "pbs" ]]; then
		if [[ "${mn}" == "sophia" ]]; then
			dist_launch_cmd="mpirun -n ${num_gpus} -N ${num_gpus_per_host} --hostfile ${hostfile} -x PATH -x LD_LIBRARY_PATH"
		else
			dist_launch_cmd="mpiexec --verbose --envall -n ${num_gpus} -ppn ${num_gpus_per_host} --hostfile ${hostfile}"
			if ezpz_pals_no_transfer; then
				dist_launch_cmd="${dist_launch_cmd} --no-transfer"
			fi
		fi
		if [[ "${mn}" == "aurora" || "${mn}" == "sunspot" ]]; then
			CPU_BIND="verbose,list:2-4:10-12:18-20:26-28:34-36:42-44:54-56:62-64:70-72:78-80:86-88:94-96"
			# Note: --no-vni was auto-added here for a transient
			# network-interface workaround; dropped as of v0.18.x.
			dist_launch_cmd="${dist_launch_cmd} --cpu-bind=${CPU_BIND}"
		else
			dist_launch_cmd="${dist_launch_cmd} --cpu-bind=depth -d ${depth}"
		fi
		# dist_launch_cmd=$(ezpz_get_dist_launch_cmd "${hostfile}")
	elif [[ "${scheduler_type}" == "slurm" ]]; then
		# dist_launch_cmd="srun -N ${num_hosts} -n ${num_gpus} -l -u --verbose"
		dist_launch_cmd="srun -u --verbose -N${SLURM_NNODES} -n$((SLURM_NNODES * SLURM_GPUS_ON_NODE))"
	else
		printf "\n[!! %s]: Unable to determine scheduler type. Exiting.\n" "$(printRed "ERROR")"
		exit 1
	fi
	echo "${dist_launch_cmd}"

}

ezpz_save_pbs_env() {
	if [[ "$#" == 0 ]]; then
		hostfile="${HOSTFILE:-${PBS_NODEFILE}}"
		jobenv_file="${JOBENV_FILE:-${PBS_ENV_FILE}}"
	elif [[ "$#" == 1 ]]; then
		hostfile="$1"
	elif [[ "$#" == 2 ]]; then
		hostfile="$1"
		jobenv_file="$2"
	else
		hostfile="${HOSTFILE:-${PBS_NODEFILE}}"
		jobenv_file="${JOBENV_FILE:-${PBS_ENV_FILE}}"
	fi
	if [[ -n $(printenv | grep PBS_JOBID) ]]; then
		PBS_VARS=$(env | grep PBS)
		if [[ "$#" == 1 || "$#" == 2 ]]; then
			printf "\n[${BLUE}%s${RESET}]\n" "ezpz_save_pbs_env"
			printf "• Caught ${BLUE}%s${RESET} arguments\n" "$#"
			printf "• Using:\n"
			printf "  - hostfile: ${BLUE}%s${RESET}\n" "${hostfile}"
			printf "  - jobenv_file: ${BLUE}%s${RESET}\n" "${jobenv_file}"
			printf "• Setting:\n"
			printf "  - HOSTFILE: ${BLUE}%s${RESET}\n" "${HOSTFILE}"
			printf "  - JOBENV_FILE: ${BLUE}%s${RESET}\n\n" "${JOBENV_FILE}"
		fi
		echo "${PBS_VARS[*]}" >"${jobenv_file}"
		if [[ "${hostfile}" != "${PBS_NODEFILE:-}" ]]; then
			printf "\n"
			printf "  - Caught ${RED}%s${RESET} != ${RED}%s${RESET} \n" "hostfile" "PBS_NODEFILE"
			printf "      - hostfile: ${RED}%s${RESET}\n" "${hostfile}"
			printf "      - PBS_NODEFILE: ${RED}%s${RESET}\n" "${PBS_NODEFILE}"
			printf "\n"
		fi
		sed -i 's/^PBS/export\ PBS/g' "${jobenv_file}"
		sed -i 's/^HOSTFILE/export\ HOSTFILE/g' "${jobenv_file}"
		# dist_env=$(ezpz_parse_hostfile "${hostfile}")
		num_hosts=$(ezpz_get_num_hosts "${hostfile}")
		num_gpus_per_host=$(ezpz_get_num_gpus_per_host)
		num_gpus="$((num_hosts * num_gpus_per_host))"
		num_cores_per_host=$(getconf _NPROCESSORS_ONLN)
		num_cpus_per_host=$((num_cores_per_host / 2))
		depth=$((num_cpus_per_host / num_gpus_per_host))
		dist_launch_cmd=$(ezpz_get_dist_launch_cmd "${hostfile}")

		log_message INFO "    to calculate:"
		log_message INFO "      - num_hosts: ${BLUE}${num_hosts}${RESET}"
		log_message INFO "      - num_cores_per_host: ${BLUE}${num_cores_per_host}${RESET}"
		log_message INFO "      - num_cpus_per_host: ${BLUE}${num_cpus_per_host}${RESET}"
		log_message INFO "      - num_gpus_per_host: ${BLUE}${num_gpus_per_host}${RESET}"
		log_message INFO "      - depth: ${BLUE}${depth}${RESET}"
		log_message INFO "      - num_gpus: ${BLUE}${num_gpus}${RESET}"
		export DIST_LAUNCH="${dist_launch_cmd}"
		export ezlaunch="${DIST_LAUNCH}"
		# printf "      - DIST_LAUNCH: ${BLUE}%s${RESET}\n" "${DIST_LAUNCH}"
	fi
	export HOSTFILE="${hostfile}"
	export JOBENV_FILE="${jobenv_file}"
}

ezpz_save_slurm_env() {
	log_message INFO "[${BLUE}ezpz_save_slurm_env${RESET}]"
	if [[ "$#" == 0 ]]; then
		# hostfile="${HOSTFILE:-${PBS_NODEFILE}}"
		hostfile="${HOSTFILE:-$(ezpz_make_slurm_nodefile)}"
		jobenv_file="${JOBENV_FILE:-${SLURM_ENV_FILE}}"
	elif [[ "$#" == 1 ]]; then
		printf "  - Caught ${BLUE}%s${RESET} arguments\n" "$#"
		hostfile="$1"
		jobenv_file="${JOBENV_FILE:-${SLURM_ENV_FILE}}"
	elif [[ "$#" == 2 ]]; then
		printf "  - Caught ${BLUE}%s${RESET} arguments\n" "$#"
		hostfile="$1"
		jobenv_file="$2"
	else
		hostfile="${HOSTFILE:-$(ezpz_make_slurm_nodefile)}"
		jobenv_file="${JOBENV_FILE:-${SLURM_ENV_FILE}}"
	fi
	if [[ -n "${SLURM_JOB_ID:-}" ]]; then
		SLURM_VARS=$(env | grep SLU)
		echo "${SLURM_VARS[*]}" >"${jobenv_file}"
		# if [[ "${hostfile}" != "${SLURM_NODEFILE:-}" ]]; then
		#     printf "\n"
		#     printf "  - Caught ${RED}%s${RESET} != ${RED}%s${RESET} \n" "hostfile" "SLURM_NODEFILE"
		#     printf "      - hostfile: ${RED}%s${RESET}\n" "${hostfile}"
		#     printf "      - SLURM_NODEFILE: ${RED}%s${RESET}\n" "${SLURM_NODEFILE}"
		#     printf "\n"
		# fi
		log_message INFO "  - hostfile: ${BLUE}${hostfile}${RESET}"
		log_message INFO "  - jobenv_file: ${BLUE}${jobenv_file}${RESET}"
		sed -i 's/^SLURM/export\ SLURM/g' "${jobenv_file}"
		sed -i 's/^HOSTFILE/export\ HOSTFILE/g' "${jobenv_file}"
		num_hosts=$(ezpz_get_num_hosts "${hostfile}")
		num_gpus_per_host=$(ezpz_get_num_gpus_per_host)
		num_gpus="$((num_hosts * num_gpus_per_host))"
		# dist_env=$(ezpz_parse_hostfile "${hostfile}")
		# dist_env=()
		# dist_env+=("$(ezpz_parse_hostfile "$(ezpz_make_slurm_nodefile)")")
		# num_hosts="${dist_env[1]}"
		# num_gpus_per_host="${dist_env[2]}"
		# num_gpus="${dist_env[3]}"
		# dist_launch_cmd="srun -N ${num_hosts} -n ${num_gpus} -l -u --verbose"
		dist_launch_cmd="srun -l -u --verbose -N${SLURM_NNODES} -n$((SLURM_NNODES * SLURM_GPUS_ON_NODE))"
		log_message INFO "  to calculate:"
		log_message INFO "      - num_hosts: ${BLUE}${num_hosts}${RESET}"
		log_message INFO "      - num_gpus_per_host: ${BLUE}${num_gpus_per_host}${RESET}"
		log_message INFO "      - num_gpus: ${BLUE}${num_gpus}${RESET}"
		log_message INFO "  - Setting DIST_LAUNCH and ezlaunch..."
		# printf "    to calculate:\n"
		# printf "      - num_hosts: ${BLUE}%s${RESET}\n" "${num_hosts}"
		# printf "      - num_gpus_per_host: ${BLUE}%s${RESET}\n" "${num_gpus_per_host}"
		# printf "      - num_gpus: ${BLUE}%s${RESET}\n" "${num_gpus}"
		export DIST_LAUNCH="${dist_launch_cmd}"
		export ezlaunch="${DIST_LAUNCH}"
		# printf "      - DIST_LAUNCH: ${BLUE}%s${RESET}\n" "${DIST_LAUNCH}"
	fi
	export HOSTFILE="${hostfile}"
	export JOBENV_FILE="${jobenv_file}"
	log_message INFO "      - HOSTFILE: ${BLUE}${HOSTFILE}${RESET}"
	log_message INFO "      - JOBENV_FILE: ${BLUE}${JOBENV_FILE}${RESET}"
}

ezpz_setup_host_slurm() {
	log_message INFO "[${CYAN}ezpz_setup_host_slurm${RESET}]"
	mn=$(ezpz_get_machine_name)
	scheduler_type=$(ezpz_get_scheduler_type)
	if [[ "${scheduler_type}" == "slurm" ]]; then
		#########################################
		# If no arguments passed ("$#" == 0):
		#
		# - `hostfile` assigned to to the first non-zero variable from:
		#       1. `HOSTFILE`
		#       2. `PBS_NODEFILE`
		# - `jobenv_file` assigned to first non-zero variable from:
		#       1. `JOBENV_FILE`
		#       2. `PBS_ENV_FILE`
		if [[ "$#" == 0 ]]; then
			hostfile="${HOSTFILE:-${NODEFILE:-$(ezpz_make_slurm_nodefile)}}"
			jobenv_file="${JOBENV_FILE:-$(ezpz_get_jobenv_file)}"
			log_message INFO "  - Using hostfile: ${CYAN}${hostfile}${RESET}"
			log_message INFO "  - Found in environment:"
			if [[ -n "${HOSTFILE:-}" ]]; then
				log_message INFO "      - HOSTFILE: ${CYAN}${HOSTFILE}${RESET}"
			fi
			# if [[ "${hostfile}" != "${PBS_NODEFILE}" ]]; then
		elif [[ "$#" == 1 ]]; then
			log_message INFO "  - Caught ${CYAN}${#}${RESET} arguments"
			hostfile="$1"
			jobenv_file="${JOBENV_FILE:-$(ezpz_get_jobenv_file)}"
			log_message INFO "  - Caught ${CYAN}${#}${RESET} arguments"
			log_message INFO "  - hostfile=${CYAN}${hostfile}${RESET}"
		elif [[ "$#" == 2 ]]; then
			hostfile="$1"
			jobenv_file="$2"
			log_message INFO "  - Caught ${CYAN}${#}${RESET} arguments"
			log_message INFO "      - hostfile=${CYAN}${hostfile}${RESET}"
			log_message INFO "      - jobenv_file=${CYAN}${jobenv_file}${RESET}"
		else
			echo "Expected exactly 0, 1, or 2 arguments, received: $#"
			return 1
		fi
		log_message INFO "      - Writing SLURM vars to: ${CYAN}${jobenv_file}${RESET}"
		if [[ "${mn}" == "frontier" ]]; then
			export GPU_TYPE="AMD"
			_hostfile=$(ezpz_make_slurm_nodefile)
			export HOSTFILE="${_hostfile}"
			ezpz_save_slurm_env "$@"
		elif [[ $(hostname) == nid* || $(hostname) == login* ]]; then
			export GPU_TYPE="NVIDIA"
			_hostfile="$(ezpz_make_slurm_nodefile)"
			export HOSTFILE="${_hostfile}"
			ezpz_save_slurm_env "$@"
		fi
	fi
}

# -----------------------------------------------------------------------------
# @description Set up the host environment for PBS scheduler.
#
# @arg $1 hostfile
# @arg $2 jobenv_file
ezpz_setup_host_pbs() {
	mn=$(ezpz_get_machine_name)
	scheduler_type=$(ezpz_get_scheduler_type)
	if [[ "${scheduler_type}" == "pbs" ]]; then
		#########################################
		# If no arguments passed ("$#" == 0):
		#
		# - `hostfile` assigned to to the first non-zero variable from:
		#       1. `HOSTFILE`
		#       2. `PBS_NODEFILE`
		# - `jobenv_file` assigned to first non-zero variable from:
		#       1. `JOBENV_FILE`
		#       2. `PBS_ENV_FILE`
		# Scenario 1: No arguments passed
		# log_message INFO "[${BLUE}ezpz_setup_host_pbs${RESET}]"
		# log_message INFO "  - Caught ${BLUE}${#}${RESET} arguments"
		if [[ "$#" == 0 ]]; then
			hostfile="${HOSTFILE:-$(ezpz_get_pbs_nodefile_from_hostname)}"
			jobenv_file="${JOBENV_FILE:-$(ezpz_get_jobenv_file)}"
			# Scenario 2: One argument passed: hostfile
		elif [[ "$#" == 1 ]]; then
			hostfile="$1"
			jobenv_file="${JOBENV_FILE:-$(ezpz_get_jobenv_file)}"
			log_message INFO "  - hostfile=${BLUE}${hostfile}${RESET}"
			# Scenario 3: Two arguments passed: hostfile and jobenv_file
		elif [[ "$#" == 2 ]]; then
			hostfile="$1"
			jobenv_file="$2"
			log_message INFO "  - hostfile=${BLUE}${hostfile}${RESET}"
			log_message INFO "  - jobenv_file=${BLUE}${jobenv_file}${RESET}"
		else
			log_message ERROR "Expected exactly 0, 1, or 2 arguments, received: $#"
		fi
		hn=$(hostname)
		if [[ "${hn}" == x* || "${hn}" == "sophia*" ]]; then
			if [[ "${mn}" == "polaris" || "${mn}" == "sirius" || "${mn}" == "sophia*" ]]; then
				export GPU_TYPE="NVIDIA"
			elif [[ "${mn}" == "aurora" || "${mn}" == "sunspot" ]]; then
				# Each Aurora node has 12 Intel XPU devices
				export GPU_TYPE="INTEL"
				export NGPU_PER_TILE=6
				export NTILE_PER_HOST=2
				export NGPU_PER_HOST=$((NGPU_PER_TILE * NTILE_PER_HOST))
			fi
			ezpz_save_pbs_env "$@"
		fi
	fi
}

# -----------------------------------------------------------------------------
# @description ezpz_setup_host
#
# @example:
#  ezpz_setup_host
#
# @output:
#  - Sets up the host environment for the current machine.
ezpz_setup_host() {
	local mn scheduler_type
	mn=$(ezpz_get_machine_name)
	scheduler_type=$(ezpz_get_scheduler_type)
	if [[ "${scheduler_type}" == "pbs" ]]; then
		ezpz_setup_host_pbs "$@"
	elif [[ "${scheduler_type}" == "slurm" ]]; then
		ezpz_setup_host_slurm "$@"
	else
		log_message ERROR "Unknown scheduler: ${scheduler_type} on ${mn}"
	fi
}

ezpz_print_hosts() {
	local hostfile
	local scheduler_type
	scheduler_type=$(ezpz_get_scheduler_type)
	log_message INFO "[${MAGENTA}HOSTS${RESET}]"
	if [[ "${scheduler_type}" == "pbs" ]]; then
		log_message INFO "  - Detected PBS Scheduler"
		# log_message INFO "[${MAGENTA}HOSTS${RESET}] - PBS Scheduler"
	elif [[ "${scheduler_type}" == "slurm" ]]; then
		log_message INFO "  - Detected SLURM Scheduler"
		# log_message INFO "[${MAGENTA}HOSTS${RESET}] - SLURM Scheduler"
		HOSTFILE="$(ezpz_make_slurm_nodefile)"
	else
		log_message INFO "[${MAGENTA}HOSTS${RESET}] - Unknown Scheduler"
	fi

	if [[ "$#" == 0 ]]; then
		hostfile="${HOSTFILE:-${PBS_NODEFILE:-${NODEFILE:-$(ezpz_make_slurm_nodefile)}}}"
	elif [[ "$#" == 1 ]]; then
		hostfile="$1"
	else
		# hostfile="${HOSTFILE:-${PBS_NODEFILE:-${NODEFILE}}}"
		hostfile="${HOSTFILE:-${PBS_NODEFILE:-${NODEFILE:-$(ezpz_make_slurm_nodefile)}}}"
	fi
	log_message INFO "  - HOSTFILE=${MAGENTA}${hostfile}${RESET}"
	log_message INFO "  - NHOSTS=${MAGENTA}$(ezpz_get_num_hosts "${hostfile}")${RESET}"
	log_message INFO "  - HOSTS:"
	counter=0
	for f in $(/bin/cat "${hostfile}"); do
		log_message INFO "    - [host:${MAGENTA}${counter}${RESET}] - ${MAGENTA}${f}${RESET}"
		counter=$((counter + 1))
	done
}

ezpz_get_num_xpus() {
    python3 -c 'import torch; print(torch.xpu.device_count())'
}

ezpz_get_num_gpus_nvidia() {
	if [[ -n "$(command -v nvidia-smi)" ]]; then
		num_gpus=$(nvidia-smi -L | wc -l)
	else
		num_gpus=$(python3 -c 'import torch; print(torch.cuda.device_count())')
	fi
	export NGPU_PER_HOST="${num_gpus}"
	echo "${num_gpus}"
}

ezpz_get_num_gpus_per_host() {
	mn=$(ezpz_get_machine_name)
	# export NGPU_PER_HOST=12
	if [[ "${mn}" == "aurora" || "${mn}" == "sunspot" ]]; then
		ngpu_per_host=12
	elif [[ "${mn}" == "frontier" ]]; then
		ngpu_per_host=8
	else
		ngpu_per_host=$(ezpz_get_num_gpus_nvidia)
	fi
	export NGPU_PER_HOST="${ngpu_per_host}"
	echo "${ngpu_per_host}"
}

ezpz_get_num_hosts() {
	if [[ "$#" == 0 ]]; then
		hostfile="${HOSTFILE:-${PBS_NODEFILE:-${NODEFILE:-$(ezpz_make_slurm_nodefile)}}}"
	elif [[ "$#" == 1 ]]; then
		hostfile="$1"
	else
		hostfile="${HOSTFILE:-${PBS_NODEFILE:-${NODEFILE:-$(ezpz_make_slurm_nodefile)}}}"
	fi
	if [[ -n "${hostfile}" ]]; then
		nhosts=$(wc -l <"${hostfile}")
	elif [[ -n "${SLURM_NNODES:-}" ]]; then
		nhosts=${SLURM_NNODES:-1}
	else
		nhosts=1
	fi
	if [[ -n "${nhosts}" ]]; then
		export NHOSTS="${nhosts}"
	fi
	echo "${nhosts}"
}

ezpz_get_num_gpus_total() {
	num_hosts=$(ezpz_get_num_hosts "$@")
	num_gpus_per_host=$(ezpz_get_num_gpus_per_host)
	num_gpus=$((num_hosts * num_gpus_per_host))
	echo "${num_gpus}"
}

ezpz_get_jobenv_file() {
	mn=$(ezpz_get_machine_name)
	if [[ "${mn}" == "aurora" || "${mn}" == "polaris" || "${mn}" == "sunspot" || "${mn}" == "sirius" || "${mn}" == "sophia" ]]; then
		echo "${JOBENV_FILE:-${PBS_ENV_FILE}}"
	elif [[ "${mn}" == "frontier" || "${mn}" == "perlmutter" || -n "${SLURM_JOB_ID:-}" ]]; then
		echo "${JOBENV_FILE:-${SLURM_ENV_FILE}}"
	fi
}

ezpz_get_scheduler_type() {
	mn=$(ezpz_get_machine_name)
	case "${mn}" in
	aurora* | polaris* | sunspot* | sirius* | sophia*)
		echo "pbs"
		;;
	frontier* | perlmutter*)
		echo "slurm"
		;;
	*)
		if [[ -n "${PBS_JOBID:-}" ]]; then
			echo "pbs"
		elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
			echo "slurm"
		else
			echo "unknown"
		fi
		;;
	esac
}

ezpz_write_job_info_slurm() {
	local hostfile
	hostfile="$(ezpz_make_slurm_nodefile)"
	local num_hosts
	num_hosts=$(wc -l <"${hostfile}")
	local num_gpus_per_host
	num_gpus_per_host=$(ezpz_get_num_gpus_per_host)
	local num_gpus
	num_gpus=$((num_hosts * num_gpus_per_host))
	dist_launch_cmd="srun -N ${num_hosts} -n ${num_gpus} -u --verbose"
	HOSTS
}

ezpz_write_job_info() {
	if [[ "$#" == 0 ]]; then
		hostfile="${HOSTFILE:-${PBS_NODEFILE:-${NODEFILE:-$(ezpz_make_slurm_nodefile)}}}"
		jobenv_file="${JOBENV_FILE:-$(ezpz_get_jobenv_file)}"
	elif [[ "$#" == 1 ]]; then
		hostfile="$1"
		jobenv_file="${JOBENV_FILE:-$(ezpz_get_jobenv_file)}"
	elif [[ "$#" == 2 ]]; then
		hostfile="$1"
		jobenv_file="$2"
	else
		hostfile="${HOSTFILE:-${PBS_NODEFILE:-${NODEFILE:-$(ezpz_make_slurm_nodefile)}}}"
		# jobenv_file="${JOBENV_FILE:-${PBS_ENV_FILE}}"
		jobenv_file="${JOBENV_FILE:-$(ezpz_get_jobenv_file)}"
	fi
	# getNumGPUs
	# dist_env=$(ezpz_parse_hostfile "${hostfile}")
	# num_hosts=$(ezpz_get_num_hosts "${hostfile}")
	# num_gpus_per_host=$(ezpz_get_num_gpus_per_host)
	# num_gpus="$((num_hosts * num_gpus_per_host))"
	# num_hosts="${dist_env[1]}"
	# num_gpus_per_host="${dist_env[2]}"
	# num_gpus="${dist_env[3]}"
	# dist_launch_cmd=$(ezpz_get_dist_launch_cmd "${hostfile}")
	scheduler_type=$(ezpz_get_scheduler_type)
	num_hosts=$(ezpz_get_num_hosts "${hostfile}")
	num_gpus_per_host=$(ezpz_get_num_gpus_per_host)
	num_gpus="$((num_hosts * num_gpus_per_host))"
	num_cores_per_host=$(getconf _NPROCESSORS_ONLN)
	num_cpus_per_host=$((num_cores_per_host / 2))
	depth=$((num_cpus_per_host / num_gpus_per_host))
	if [[ "${scheduler_type}" == "pbs" ]]; then
		dist_launch_cmd=$(ezpz_get_dist_launch_cmd "${hostfile}")
	elif [[ "${scheduler_type}" == "slurm" ]]; then
		# dist_launch_cmd="srun -N ${num_hosts} -n ${num_gpus} -l -u --verbose"
		dist_launch_cmd="srun -u --verbose -N${num_hosts} -n${num_gpus}"
	else
		echo Unknown scheduler!
	fi
	if [[ -f "${hostfile:-}" ]]; then
		HOSTS=$(join_by ', ' "$(/bin/cat "${hostfile}")")
		export NHOSTS="${num_hosts}"
		export NGPU_PER_HOST="${num_gpus_per_host}"
		export NGPUS="${num_gpus}"
		{
			echo "export HOSTFILE=${hostfile}"
			echo "export NHOSTS=${NHOSTS}"
			echo "export NGPU_PER_HOST=${NGPU_PER_HOST}"
			echo "export NGPUS=${NGPUS}"
		} >>"${jobenv_file}"
		export LAUNCH="${dist_launch_cmd}"
		export DIST_LAUNCH="${dist_launch_cmd}"
		export ezlaunch="${DIST_LAUNCH}"
		export LAUNCH="${DIST_LAUNCH}"
		export ezlaunch="${DIST_LAUNCH}"
		alias launch="${LAUNCH}"
		ezpz_print_hosts "${hostfile}"
		log_message INFO "[${BRIGHT_BLUE}DIST_INFO${RESET}]"
		log_message INFO "  - HOSTFILE=${BRIGHT_BLUE}${hostfile}${RESET}"
		log_message INFO "  - NHOSTS=${BRIGHT_BLUE}${NHOSTS}${RESET}"
		log_message INFO "  - NGPU_PER_HOST=${BRIGHT_BLUE}${NGPU_PER_HOST}${RESET}"
		log_message INFO "  - NGPUS=${BRIGHT_BLUE}${NGPUS}${RESET}"
		if [[ -n "$(command -v launch)" ]]; then
			log_message INFO "[${GREEN}LAUNCH${RESET}]"
			log_message INFO "  - To launch across all available GPUs, use: '${GREEN}launch${RESET}'"
			log_message INFO "    ${GREEN}launch${RESET} = ${GREEN}${LAUNCH}${RESET}"
			log_message INFO "  - Run '${GREEN}which launch${RESET}' to ensure that the alias is set correctly"
		fi
	fi
}

ezpz_launch() {
	if [[ -n "${WORLD_SIZE:-}" ]]; then
		dlaunch="$(echo "${DIST_LAUNCH}" | sed "s/-n\ ${NGPUS}/-n\ ${WORLD_SIZE}/g")"
	else
		dlaunch="${DIST_LAUNCH}"
	fi
	_args=("${@}")
	log_message INFO "[yeet]:\n"
	log_message INFO "evaluating:\n${GREEN}${dlaunch}${RESET}"
	log_message INFO "with arguments:\n${BLUE}${_args[*]}${RESET}"
	eval "${dlaunch} ${*}"
}

ezpz_save_deepspeed_env() {
	echo "Saving to .deepspeed_env"
	echo "PATH=${PATH}" >.deepspeed_env
	[ "${LD_LIBRARY_PATH}" ] && echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}" >>.deepspeed_env
	[ "${CFLAGS}" ] && echo "CFLAGS=${CFLAGS}" >>.deepspeed_env
	[ "${PYTHONUSERBASE}" ] && echo "PYTHONUSERBASE=${PYTHONUSERBASE}" >>.deepspeed_env
	[ "${http_proxy}" ] && echo "http_proxy=${http_proxy}" >>.deepspeed_env
	[ "${https_proxy}" ] && echo "https_proxy=${https_proxy}" >>.deepspeed_env
}

ezpz_get_pbs_jobid() {
	local _pbs_nodefile
	_pbs_nodefile=$(ezpz_get_pbs_nodefile_from_hostname)
	local _pbs_jobid
	_pbs_jobid="$(basename "${_pbs_nodefile}")"
	echo "${_pbs_jobid}"
}

# -----------------------------------------------------------------------------
# @description Get the PBS environment variables.
#
# @example:
#   ezpz_get_pbs_env
#
# @arg $1 hostfile
# @arg $2 jobenv_file
#
#
# @set DIST_LAUNCH string Distributed launch command.
# @set ezplaunch string Distributed launch command.
ezpz_get_pbs_env() {
	if [[ "$#" == 1 ]]; then
		hostfile="$1"
		jobenv_file="${JOBENV_FILE:-$(ezpz_get_jobenv_file)}"
	elif [[ "$#" == 2 ]]; then
		hostfile="$1"
		jobenv_file="$2"
	else
		hostfile="${HOSTFILE:-$(ezpz_get_pbs_nodefile_from_hostname)}"
		jobenv_file="${JOBENV_FILE:-$(ezpz_get_jobenv_file)}"
	fi
	log_message INFO "[${BLUE}ezpz_get_pbs_env${RESET}]"
	log_message INFO "  - Caught ${BLUE}${#}${RESET} arguments"
	log_message INFO "  - hostfile=${BLUE}${hostfile}${RESET}"
	log_message INFO "  - jobenv_file=${BLUE}${jobenv_file}${RESET}"
	mn=$(ezpz_get_machine_name)
	scheduler_type=$(ezpz_get_scheduler_type)
	_pbs_jobid=$(ezpz_get_pbs_jobid)
	export PBS_JOBID="${_pbs_jobid}"
	if [[ "${scheduler_type}" == "pbs" ]]; then
		if grep -q "$(hostname)" "${hostfile:-}"; then
			log_message INFO "  - Host ${BLUE}$(hostname)${RESET} found in ${BLUE}${hostfile}${RESET}"
			num_hosts=$(ezpz_get_num_hosts "${hostfile}")
			num_gpus_per_host=$(ezpz_get_num_gpus_per_host)
			num_gpus="$((num_hosts * num_gpus_per_host))"
			dist_launch_cmd=$(ezpz_get_dist_launch_cmd "${hostfile}")
			# Was `export DIST_LAUNCH="${DIST_LAUNCH}"` -- exporting the
			# variable from ITSELF, so the launch command computed on the
			# line above was thrown away and DIST_LAUNCH kept whatever it
			# already held (empty, on a clean shell). The sibling path in
			# ezpz_setup_host_pbs does the correct thing; this is the same
			# code with the wrong variable name.
			#
			# It hid because the usual caller (ezpz_get_job_env) re-derives
			# everything from the hostfile immediately afterwards. Calling
			# ezpz_get_pbs_env directly -- which the docs present as a
			# supported entry point -- left DIST_LAUNCH empty and `launch`
			# silently expanding to nothing.
			export NHOSTS="${num_hosts}"
			export NGPU_PER_HOST="${num_gpus_per_host}"
			export NGPUS="${num_gpus}"
			export DIST_LAUNCH="${dist_launch_cmd}"
			export LAUNCH="${DIST_LAUNCH}"
			export ezlaunch="${DIST_LAUNCH}"
			return 0
		else
			log_message ERROR "Host $(hostname) not found in ${hostfile:-}"
			return 1
		fi
	else
		log_message ERROR "Skipping ezpz_get_pbs_env() on $(hostname)"
		return 1
	fi
}

ezpz_get_slurm_env() {
	local slurm_job_id
	local hostfile
	slurm_job_id="$(ezpz_get_slurm_running_jobid)"
	hostfile="$(ezpz_make_slurm_nodefile)"
	NHOSTS=$(wc -l <"${hostfile}")
	NGPU_PER_HOST=$(ezpz_get_num_gpus_per_host)
	# NGPUS must be set HERE, alongside its two factors. The PBS path
	# (ezpz_get_pbs_env) exports it; this one used to not, and
	# ezpz_setup_host_slurm later does `export NGPUS="${NGPUS}"` -- a
	# self-reference that is a silent no-op normally but aborts the whole
	# setup under `set -u`:
	#
	#   utils.sh: line 2741: NGPUS: unbound variable
	#
	# A job script using `set -u` (entirely reasonable) then dies mid-setup
	# with no NHOSTS/NGPUS and a misleading exit code. Measured on
	# Perlmutter compute node nid008349: rc=0 without `set -u`, rc=127
	# with it. It does NOT reproduce on a login node, which is what made
	# it look like a harness problem rather than a real asymmetry.
	NGPUS=$((NHOSTS * NGPU_PER_HOST))
	JOBENV_FILE="${SLURM_ENV_FILE:-${HOME}/.slurmenv}"
	DIST_LAUNCH="srun -l -u --verbose -N${NHOSTS} -n$((NHOSTS * NGPU_PER_HOST))"
	ezlaunch="${DIST_LAUNCH}"
	export NHOSTS
	export NGPU_PER_HOST
	export NGPUS
	export JOBENV_FILE
	export DIST_LAUNCH
	export ezlaunch
	# if [[ -n "${SLURM_JOB_ID}" ]]; then
	#   export JOBENV_FILE="${SLURM_ENV_FILE}"
	#   # shellcheck source="${HOME}/.slurmenv"
	#   # shellcheck disable=SC1091
	#   [ -f "${HOME}/.slurmenv" ] && source "${HOME}/.slurmenv"
	#   # [ -f "${JOBENV_FILE}" ] && source "${JOBENV_FILE}"
	#   export DIST_LAUNCH="srun -u --verbose -N${NHOSTS} -n${NGPUS}"
	#   # export DIST_LAUNCH="srun --gpus ${NGPUS} --gpus-per-node ${NGPU_PER_HOST} -N ${NHOSTS} -n ${NGPUS} -u --verbose"
	#   export ezlaunch="${DIST_LAUNCH}"
	# else
	#   echo "Skipping ezpz_get_slurm_env() on $(hostname)"
	# fi
}

ezpz_get_job_env() {
	if [[ "$#" == 1 ]]; then
		hostfile="$1"
	elif [[ "$#" == 2 ]]; then
		hostfile="$1"
		jobenv_file="$2"
	else
		# jobenv_file="${JOBENV_FILE:-${PBS_ENV_FILE}}"
		scheduler_type=$(ezpz_get_scheduler_type)
		if [[ "${scheduler_type}" == pbs ]]; then
			hostfile="${HOSTFILE:-${PBS_NODEFILE:-$(ezpz_get_pbs_nodefile_from_hostname)}}"
			jobenv_file="${JOBENV_FILE:-${PBS_ENV_FILE}}"
			ezpz_get_pbs_env "$@"
		elif [[ "${scheduler_type}" == "slurm" ]]; then
			hostfile="${HOSTFILE:-$(ezpz_make_slurm_nodefile)}"
			jobenv_file="${SLURM_ENV_FILE}"
			ezpz_get_slurm_env "$@"
		else
			echo "[ezpz_get_job_env] Unknown scheduler ${scheduler_type}"
		fi
	fi
	if [[ -f "${hostfile:-}" ]]; then
		nhosts=$(wc -l <"${hostfile}")
		local nhosts="${nhosts}"
		# Same `:-` hardening as the block below, and for the same
		# reason: reached through the explicit-argument path
		# (`ezpz_get_job_env <hostfile> <jobenv>`) no scheduler-specific
		# setup has run, so DIST_LAUNCH is unset and `set -u` aborts HERE
		# -- three lines upstream of the guards that were supposed to
		# prevent exactly this. Verified: "DIST_LAUNCH: unbound variable".
		export LAUNCH="${DIST_LAUNCH:-}"
		export ezlaunch="${DIST_LAUNCH:-}"
		alias launch="${DIST_LAUNCH:-}"
		export HOSTFILE="${hostfile}"
		export NHOSTS="${nhosts}"
		# Defensive `:-` on the self-references below. These re-export
		# values an earlier ezpz_get_*_env is expected to have set; if one
		# did not (the SLURM path historically skipped NGPUS), `set -u`
		# turns a cosmetic no-op into an abort that kills setup mid-way.
		# Belt and braces: the SLURM gap itself is fixed at its source in
		# ezpz_get_slurm_env, but a caller may reach here by another route.
		export NGPU_PER_HOST="${NGPU_PER_HOST:-}"
		export NGPUS="${NGPUS:-}"
		export WORLD_SIZE="${NGPUS:-}"
		hosts_arr=$(/bin/cat "${HOSTFILE}")
		export HOSTS_ARR="${hosts_arr}"
		HOSTS="$(join_by ', ' "$(/bin/cat "${HOSTFILE}")")"
		export HOSTS="${HOSTS}"
	fi
}

ezpz_print_job_env() {
	if [[ "$#" == 0 ]]; then
		hostfile="${HOSTFILE:-${PBS_NODEFILE}}"
		jobenv_file="${JOBENV_FILE:-${PBS_ENV_FILE}}"
	elif [[ "$#" == 1 ]]; then
		hostfile="$1"
	elif [[ "$#" == 2 ]]; then
		hostfile="$1"
		jobenv_file="$2"
	else
		hostfile="${HOSTFILE:-${PBS_NODEFILE}}"
		jobenv_file="${JOBENV_FILE:-${PBS_ENV_FILE}}"
	fi
	num_hosts=$(ezpz_get_num_hosts "${hostfile}")
	num_gpus_per_host=$(ezpz_get_num_gpus_per_host)
	num_gpus="$((num_hosts * num_gpus_per_host))"
	ezpz_print_hosts "${hostfile}"
	log_message INFO "\n[${BRIGHT_BLUE}DIST INFO${RESET}]:"
	log_message INFO "  - NGPUS=${BRIGHT_BLUE}${num_gpus}${RESET}"
	log_message INFO "  - NHOSTS=${BRIGHT_BLUE}${num_hosts}${RESET}"
	log_message INFO "  - NGPU_PER_HOST=${BRIGHT_BLUE}${num_gpus_per_host}${RESET}"
	log_message INFO "  - HOSTFILE=${BRIGHT_BLUE}${hostfile}${RESET}"
	log_message INFO "  - LAUNCH=${BRIGHT_BLUE}${LAUNCH}${RESET}"
	log_message INFO "  - DIST_LAUNCH=${BRIGHT_BLUE}${DIST_LAUNCH}${RESET}"
	log_message INFO "[${GREEN}LAUNCH${RESET}]:"
	log_message INFO "  - To launch across all available GPUs, use:"
	log_message INFO "  '${GREEN}launch${RESET}' ( = ${GREEN}${LAUNCH}${RESET} )"
	# •
}

# @description: ezpz_setup_alcf
###############################################
# Load Intel XPU software stack and set runtime
# environment variables for Intel GPU training.
#
# @example
#    ezpz_setup_xpu
#
# @stdout Prints loaded module names
###############################################
ezpz_setup_xpu() {
	# Unversioned + python-preserving -- see
	# _ezpz_load_xpu_modules_preserving_python.
	_ezpz_load_xpu_modules_preserving_python
	export ZE_FLAT_DEVICE_HIERARCHY=FLAT
	export CCL_PROCESS_LAUNCHER=pmix
	# Default CCL_OP_SYNC=1; an explicit caller value always wins.
	#
	# This is a CORRECTNESS default, not a performance one. On oneCCL
	# 2022.x (frameworks/2026.1.0) FSDP2 + TP>1 HANGS without it: measured
	# on Sunspot, 24 ranks / 2 nodes, arms alternating inside single
	# allocations, 20/20 completions with CCL_OP_SYNC=1 vs 2/20 without
	# (~90% hang with SequenceParallel, ~8% without). The hang has no
	# error, no traceback and no watchdog -- ranks sit in a collective
	# that never returns. See ezpz #252.
	#
	# The prior async-by-default position came from throughput: a 64-node
	# / 768-rank TorchTitan run was ~27x slower synchronous. That trade is
	# real and unresolved at scale, which is why an explicit
	# `export CCL_OP_SYNC=0` is still honoured -- but silently hanging 90%
	# of FSDP2+TP runs is the worse default for someone who has not chosen.
	# Cost here: ~11% (240 steps, async 83-88s vs sync 92s).
	# `${VAR+x}`, not `${VAR:-1}`: the latter treats an explicitly empty
	# CCL_OP_SYNC="" as unset and overwrites it, which the suite's
	# "empty string is preserved as empty" case catches.
	if [[ -z "${CCL_OP_SYNC+x}" ]]; then
		export CCL_OP_SYNC=1
	fi
	export ONEAPI_DEVICE_SELECTOR="opencl:gpu;level_zero:gpu"
	export TORCH_CPP_LOG_LEVEL=ERROR
}

# Setups the environment for ALCF systems
#
# @example
#    ezpz_setup_alcf
#
# @arg $1 string hostfile
# @stdout Output the job environment information
ezpz_setup_alcf() {
	mn=$(ezpz_get_machine_name)
	hn=$(hostname)
	local mn="${mn}"
	local hn="${hn}"
	log_message INFO "\n"
	log_message INFO "[🍋 ${YELLOW}ezpz/bin/utils.sh${RESET}]"
	log_message INFO "\n"
	log_message INFO "  - USER=${BLACK}${USER}${RESET}"
	log_message INFO "  - MACHINE=${BLACK}${mn}${RESET}"
	log_message INFO "  - HOST=${BLACK}${hn}${RESET}"
	log_message INFO "  - TSTAMP=${BLACK}$(ezpz_get_tstamp)${RESET}"
	if [[ -n "${PBS_NODEFILE:-}" ]]; then
		ezpz_savejobenv_main "$@"
	elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
		ezpz_savejobenv_main "$@"
	else
		scheduler_type=$(ezpz_get_scheduler_type)
		if [[ "${scheduler_type}" == "pbs" ]]; then
			_pbs_nodefile=$(ezpz_get_pbs_nodefile_from_hostname)
			export PBS_NODEFILE="${_pbs_nodefile}"
			ezpz_getjobenv_main "$@"
		elif [[ "${scheduler_type}" == "slurm" ]]; then
			running_nodes=$(ezpz_get_slurm_running_nodelist)
			if [[ -n "${running_nodes}" ]]; then
				snodelist=$(scontrol show hostname "${running_nodes}")
				_slurm_job_id=$(ezpz_get_slurm_running_jobid)
				export SLURM_JOB_ID="${_slurm_job_id}"
				export SLURM_NODELIST="${running_nodes}"
				ezpz_getjobenv_main "$@"
			fi
		fi
	fi
}

# --- Main Orchestration Functions ---
#
ezpz_getjobenv_main() {
	ezpz_get_job_env "$@"
	ezpz_setup_host "$@"
	ezpz_write_job_info "$@"
	# ezpz_print_job_env "$@"
}

ezpz_savejobenv_main() {
	# printf "${BLACK}[ezpz]${RESET}\n" "${LOGO_DOOM}"
	ezpz_setup_host "$@"
	ezpz_write_job_info "$@"
}

# -----------------------------------------------------------------------------
# Main entry point for SAVING job environment variables and info.
# Calls `ezpz_setup_host` (saves scheduler vars) and `ezpz_write_job_info`
# (saves calculated vars, defines launch func, prints summary).
#
# Args:
#   $@: Arguments passed to underlying functions (hostfile, jobenv_file).
#
# Outputs: Creates/appends jobenv file, exports vars, defines launch func, prints summary.
# -----------------------------------------------------------------------------
# ezpz_savejobenv_main1() {
#     printf "${MAGENTA}==== Running ezpz_savejobenv_main ====${RESET}\n"
#     # Setup host first (detects scheduler, saves SLURM/PBS vars, determines hostfile/jobenv)
#     if ! ezpz_setup_host "$@"; then
#          printf "${RED}Error during ezpz_setup_host. Aborting savejobenv.${RESET}\n" >&2
#          return 1
#     fi
#
#     # Write calculated info (NGPUS, launch cmd etc.) using determined hostfile/jobenv
#     # Pass HOSTFILE and JOBENV_FILE explicitly if they were set by ezpz_setup_host
#     # Ensure HOSTFILE is available before calling write_job_info
#     if [[ -z "${HOSTFILE:-}" || ! -f "${HOSTFILE:-}" ]]; then
#         printf "${RED}Error: HOSTFILE not valid after ezpz_setup_host. Cannot write job info.${RESET}\n" >&2
#         return 1
#     fi
#     if ! ezpz_write_job_info "${HOSTFILE:-}" "${JOBENV_FILE:-}"; then
#          printf "${RED}Error during ezpz_write_job_info.${RESET}\n" >&2
#          return 1 # Return failure status
#     fi
#
#     printf "${MAGENTA}==== Finished ezpz_savejobenv_main (Status: 0) ====${RESET}\n"
#     return 0
# }
#
ezpz_get_pbs_jobid_from_nodefile() {
	if [[ -z "${PBS_NODEFILE:-}" ]]; then
		echo "No PBS_NODEFILE found"
		return 1
	else
		_pbs_jobid="$(echo "${PBS_NODEFILE//#/}" | tr "\/" " " | awk '{print $NF}' | tr "." " " | awk '{print $1}')"
		export PBS_JOBID="${_pbs_jobid}"
	fi

}

ezpz_setup_job_alcf() {
	local mn
	mn="$(ezpz_get_machine_name)"
	local hn
	hn="$(hostname)"
	local scheduler_type
	scheduler_type=$(ezpz_get_scheduler_type)
	if [[ "${scheduler_type}" != "pbs" ]]; then
		log_message ERROR "Unknown scheduler: ${scheduler_type} on ${mn}"
		return 1
	fi
	local _pbs_jobid
	_pbs_jobid=$(ezpz_get_pbs_jobid)
	export PBS_JOBID="${_pbs_jobid}"
	if [[ -n "${PBS_JOBID:-}" ]]; then
		log_message INFO "  - PBS_JOBID=${YELLOW}${PBS_JOBID}${RESET}"
	elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
		log_message INFO "  - SLURM_JOB_ID=${YELLOW}${SLURM_JOB_ID}${RESET}"
	else
		ezpz_get_pbs_jobid
		export PBS_JOBID="${_pbs_jobid}"
		log_message INFO "  - PBS_JOBID=${YELLOW}${PBS_JOBID}${RESET}"
	fi
	if [[ -n "${PBS_NODEFILE:-}" ]]; then
		ezpz_savejobenv_main "$@"
	elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
		ezpz_savejobenv_main "$@"
	else
		scheduler_type=$(ezpz_get_scheduler_type)
		if [[ "${scheduler_type}" == "pbs" ]]; then
			_pbs_nodefile=$(ezpz_get_pbs_nodefile_from_hostname)
			_pbs_jobid="$(echo "${PBS_NODEFILE//#/}" | tr "\/" " " | awk '{print $NF}' | tr "." " " | awk '{print $1}')"
			export PBS_JOBID="${_pbs_jobid}"
			if [[ -f "${_pbs_nodefile}" ]]; then
				export PBS_NODEFILE="${_pbs_nodefile}"
				ezpz_getjobenv_main "$@"
			else
				echo "[${mn}] @ [${hn}] No compute node found !!"
			fi
		elif [[ "${scheduler_type}" == "slurm" ]]; then
			running_nodes=$(ezpz_get_slurm_running_nodelist)
			if [[ -n "${running_nodes}" ]]; then
				snodelist=$(scontrol show hostname "${running_nodes}")
				_slurm_job_id=$(ezpz_get_slurm_running_jobid)
				export SLURM_JOB_ID="${_slurm_job_id}"
				# HOSTFILE="$(ezpz_make_slurm_nodefile)"
				local _slurm_nodefile
				_slurm_nodefile=$(ezpz_make_slurm_nodefile)
				if [[ -f "${_slurm_nodefile}" ]]; then
					export HOSTFILE="${_slurm_nodefile}"
					ezpz_getjobenv_main "$@"
				else
					echo "[${mn}] @ [${hn}] No compute node found !!"
				fi
				# export HOSTFILE
				# export SLURM_NODELIST="${running_nodes}"
				# ezpz_getjobenv_main "$@"
			fi
		fi
	fi
	if [[ "${mn}" == "aurora" || "${mn}" == "sunspot" ]]; then
		# oneCCL (frameworks/2026.1.0 on both) spams one CCL_WARN per
		# collectives group per iteration (~50k lines per fsdp_tp run).
		# Aurora and Sunspot share the same stack, so gate the quiet
		# default the same way.
		export ITEX_VERBOSE="${ITEX_VERBOSE:-0}"
		export LOG_LEVEL_ALL="${LOG_LEVEL_ALL:-5}"
		export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-5}"
		export ITEX_CPP_MIN_LOG_LEVEL="${ITEX_CPP_MIN_LOG_LEVEL:-5}"
		export CCL_LOG_LEVEL="${CCL_LOG_LEVEL:-ERROR}"
	fi
}

ezpz_setup_job_slurm() {
	# if [[ -n "${SLURM_JOB_ID:-}" ]]; then
	#   ezpz_savejobenv_main "$@"
	# else
	local slurm_job_id
	slurm_job_id="$(ezpz_get_slurm_running_jobid)"
	# if [[ -z "${slurm_job_id}" ]]; then
	#   log_message ERROR "No running SLURM job ID found on $(hostname). Cannot setup job."
	#   return 1
	if [[ -n "${slurm_job_id}" ]]; then
		log_message INFO "  - SLURM_JOB_ID=${YELLOW}${SLURM_JOB_ID}${RESET}"
		local running_nodes
		running_nodes=$(ezpz_get_slurm_running_nodelist)
		local _hostfile
		_hostfile="$(ezpz_make_slurm_nodefile)"
		if [[ "$#" -ge 1 ]]; then
			ezpz_getjobenv_main "$@"
		else
			ezpz_getjobenv_main
		fi
	fi
}

ezpz_setup_job() {
	# local mn="$(ezpz_get_machine_name)"
	# local hn="$(hostname)"
	local scheduler_type
	scheduler_type=$(ezpz_get_scheduler_type)
	local mn
	mn="$(ezpz_get_machine_name)"
	local hn
	hn="$(hostname)"

	log_message INFO "[${YELLOW}JOB${RESET}]"
	log_message INFO "  - Parsing job env for ${YELLOW}${USER}${RESET}"
	log_message INFO "  - Detected ${YELLOW}${scheduler_type}${RESET} scheduler"
	log_message INFO "  - Machine: ${YELLOW}${mn}${RESET}"
	log_message INFO "  - Hostname: ${YELLOW}${hn}${RESET}"
    ezpz_check_working_dir || log_message ERROR "Failed to set WORKING_DIR. Please check your environment."

	if [[ "${scheduler_type}" == "pbs" ]]; then
		ezpz_setup_job_alcf "$@"
		return $?
	elif [[ "${scheduler_type}" == "slurm" ]]; then
		ezpz_setup_job_slurm "$@"
		return $?
	else
		# Was previously silent (function returned the exit of `log_message`
		# itself, almost always 0), which let callers like `ezpz_setup_env`
		# and the new `ezpz_setup` proceed past a real configuration error.
		# Now return 1 so the wrapper chain can short-circuit cleanly.
		log_message ERROR "Unknown scheduler: ${scheduler_type} on ${mn}"
		return 1
	fi
}

# Set up the necessary modules for the new PyTorch 2.{7,8} environments.
# It unloads existing modules, loads the required ones, and sets environment variables.
ezpz_load_new_pt_modules_aurora() {
	module restore
	module unload oneapi mpich
	module use /soft/compilers/oneapi/2025.1.3/modulefiles
	module use /soft/compilers/oneapi/nope/modulefiles
	module add mpich/nope/develop-git.6037a7a
	module load cmake
	unset CMAKE_ROOT
	export A21_SDK_PTIROOT_OVERRIDE=/home/cchannui/debug5/pti-gpu-test/tools/pti-gpu/d5c2e2e
	module add oneapi/public/2025.1.3
	export ZE_FLAT_DEVICE_HIERARCHY="FLAT"
}

# Set up the Python environment for new PyTorch 2.{7,8} on Aurora.
# It activates the specified conda environment and loads the necessary modules.
ezpz_setup_python_pt_new_aurora() {
	if [[ "$#" -ne 1 ]]; then
		log_message ERROR "${RED}Usage: ezpz_setup_python_pt_new <conda_env>${RESET}"
		return 1
	fi
	local conda_env="$1"
	log_message INFO "  - Running ${BRIGHT_GREEN}ezpz_setup_python_pt_new_aurora${RESET}..."
	log_message INFO "  - Using conda environment: ${BRIGHT_GREEN}${conda_env}${RESET}"
	ezpz_load_new_pt_modules_aurora
	micromamba activate "${conda_env}" || {
		log_message ERROR "Failed to micromamba activate ${RED}${conda_env}${RESET}. Returning 1"
		return 1
	}
	ezpz_setup_python || {
		log_message ERROR "Failed to call ${RED}ezpz_setup_python${RESET}. Returning 1"
		return 1
	}
	log_message INFO "  - ${GREEN}[✓]${RESET} Finished [${BRIGHT_GREEN}ezpz_setup_python_pt_new_aurora${RESET}]"
	return 0
}

ezpz_setup_python_pt29_aurora() {
	pt29env="${PT29_ENV:-/flare/datascience_collab/foremans/micromamba/envs/pt29-2025-07}"
	# log_message INFO "  - Running ${BRIGHT_GREEN}ezpz_setup_python_pt29${RESET}..."
	log_message INFO "[${BRIGHT_GREEN}ezpz_setup_python_pt29_aurora${RESET}]"
	log_message INFO "  - Using PT29_ENV=${BRIGHT_GREEN}${pt29env}${RESET}"
	ezpz_setup_python_pt_new_aurora "${pt29env}" || {
		log_message ERROR "Failed to call ${RED}ezpz_setup_python_pt_new${RESET} ${pt29env}. Returning 1"
		return 1
	}
	return 0
}

ezpz_setup_python_pt28_aurora() {
	pt28env="${PT28_ENV:-/flare/datascience_collab/foremans/micromamba/envs/pt28-2025-07}"
	# log_message INFO "  - Running ${BRIGHT_GREEN}ezpz_setup_python_pt28${RESET}..."
	log_message INFO "[${BRIGHT_GREEN}ezpz_setup_python_pt28_aurora${RESET}]"
	log_message INFO "  - Using PT28_ENV=${BRIGHT_GREEN}${pt28env}${RESET}"
	ezpz_setup_python_pt_new_aurora "${pt28env}" || {
		log_message ERROR "Failed to call ${RED}ezpz_setup_python_pt_new${RESET} ${pt28env}. Returning 1"
		return 1
	}
}

# Helper function
ezpz_setup_env_pt29_aurora() {
	ezpz_setup_python_pt29_aurora || {
		log_message ERROR "Python setup for pt29 failed. Aborting."
		return 1
	}
	ezpz_setup_job "$@" || {
		log_message ERROR "Job setup failed @ ${RED}ezpz_setup_job${RESET}. Aborting."
		return 1
	}
	return 0
}

ezpz_setup_env_pt28_aurora() {
	ezpz_setup_python_pt28_aurora || {
		log_message ERROR "Python setup for pt28 failed. Aborting."
		return 1
	}
	ezpz_setup_job "$@" || {
		log_message ERROR "Job setup failed @ ${RED}ezpz_setup_job${RESET}. Aborting."
		return 1
	}
	return 0
}

_ezpz_install_from_git() {
	# --upgrade: an existing (stale or 0.9.0 placeholder) ezpz-ai must not block a fresh install.
	python3 -m pip install --upgrade "ezpz-ai" --require-virtualenv
}

# Function to install ezpz into the currently active virtualenv.
# Checks if a virtualenv or conda env is active, and if PYTHON_EXEC is set.
# If checks fail, it logs an error and returns 1.
# If checks pass, it attempts to install ezpz from GitHub using pip.
ezpz_install() {
	if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
		log_message ERROR "No virtual environment or conda environment is active. Please activate one before installing ezpz."
		return 1
	fi
	if [[ -z "${PYTHON_EXEC:-}" ]]; then
		log_message ERROR "PYTHON_EXEC is not set. Please ensure Python is available in your environment."
		return 1
	fi
	log_message INFO "Installing ezpz into environment at ${VIRTUAL_ENV:-${CONDA_PREFIX}}"
	if ! _ezpz_install_from_git; then
		log_message ERROR "${RED}✘${RESET} Failed to install ezpz. Please check the error messages above."
		log_message ERROR "If you see a 'No module named pip' error, please ensure pip is installed in your environment."
		return 1
	fi
}

# Usage: setup_modules
# ezpz_setup_env_pt27() {
#     source /opt/aurora/24.347.0/spack/unified/0.9.2/install/linux-sles15-x86_64/gcc-13.3.0/miniforge3-24.3.0-0-gfganax/bin/activate
#     conda activate /lus/flare/projects/datascience/foremans/miniforge/2025-07-pt27
#     ezpz_load_new_pt_modules
# }

# -----------------------------------------------------------------------------
# Comprehensive setup: Python environment AND Job environment.
# Calls `ezpz_setup_python` then `ezpz_setup_job`. Recommended entry point.
#
# Usage:
#   source utils_modern.sh && ezpz_setup_env
#
# Args (optional):
#   $1: Path to virtual env (default: auto-chosen by ezpz_setup_python)
#   $2: Path to hostfile (default: auto-chosen by ezpz_setup_job)
# Outputs: Sets up Python & Job envs. Prints summaries. Returns 1 on failure.
# -----------------------------------------------------------------------------
ezpz_setup_env() {
	# Positional args:
	#   $1 (optional): venv path override (defaults to auto selection)
	#   $2 (optional): hostfile override (defaults to auto selection)
	local venv_override hostfile_override
	venv_override="${1:-}"
	hostfile_override="${2:-}"
	if [[ "$#" -gt 2 ]]; then
		log_message WARN "Ignoring extra arguments to ezpz_setup_env (expected at most 2)"
	fi

	if ! ezpz_check_working_dir; then
		log_message ERROR "Failed to set WORKING_DIR. Please check your environment."
	fi
	log_message INFO "[${BRIGHT_GREEN}ezpz_setup_env${RESET}]..."
	if [[ -n "${venv_override}" ]]; then
		if ! ezpz_setup_python "${venv_override}"; then
			log_message ERROR "Python setup failed. Aborting."
			return 1
		fi
	else
		if ! ezpz_setup_python; then
			log_message ERROR "Python setup failed. Aborting."
			return 1
		fi
	fi

	if [[ -n "${hostfile_override}" ]]; then
		if ! ezpz_setup_job "${hostfile_override}"; then
			log_message ERROR "Job setup failed. Aborting."
			return 1
		fi
	else
		if ! ezpz_setup_job; then
			log_message ERROR "Job setup failed. Aborting."
			return 1
		fi
	fi
	# Polaris's conda module sets NCCL_HOME but not the AWS OFI transport.
	# Run only after both the Python env and job env are set; the helper is
	# a no-op on other machines, and a missing plugin is a warning here for
	# ordinary jobs. Benchmark jobs call it again with --strict.
	ezpz_setup_polaris_nccl || {
		log_message WARN "Polaris NCCL setup failed; continuing without AWS OFI"
	}
	log_message INFO "${GREEN}[✓]${RESET} Finished [${BRIGHT_GREEN}ezpz_setup_env${RESET}]"
	return 0
}

# -----------------------------------------------------------------------------
# Top-level setup shortcut with two distinct flows depending on whether a
#
# Flow A — no argument:
#   Calls `ezpz_setup_env`, which does `ezpz_setup_python && ezpz_setup_job`.
#   This is the "do everything for me" path: it loads `frameworks` (Aurora/
#   Sunspot) or `conda` (Polaris), activates the prebuilt Python env, and
#   sets up the job.
#
# Flow B — venv path argument:
#   Calls `ezpz_setup_job && ezpz_load_modules`, then activates <venv>/bin/
#   activate. This is the "I have my own venv" path: it loads the BARE module
#   stack (no frameworks/conda) and activates the venv you point at. If the
#   venv does NOT exist, it is auto-created with
#   `uv venv --system-site-packages` on top of the just-loaded modules (so it
#   uses the correct module-provided python3 + inherits the framework build).
#   Set `EZPZ_NO_AUTO_VENV=1` to disable auto-create and fail loudly instead
#   (e.g. in CI). Auto-create requires `uv` on PATH.
#
# The two flows are mutually exclusive. Flow A's `ezpz_setup_python` would
# load `frameworks`/`conda` on top of Flow B's bare modules, which double-
# loads modules and risks version mismatches. Pick one based on intent.
#
# Args:
#   $1 (optional): path to a venv to activate (created if missing; see Flow B).
#                  Resolved to an absolute path via `ezpz_realpath` so the
#                  activated venv survives a later `cd` (the activate script
#                  exports VIRTUAL_ENV, and many tools key off that).
# Returns: 0 on success, 1 on failure (module load failed, uv missing or
#          venv absent under EZPZ_NO_AUTO_VENV=1, venv creation failed, etc).
# -----------------------------------------------------------------------------
ezpz_setup() {
	local venv_path="${1:-}"

	if [[ -z "${venv_path}" ]]; then
		# Flow A: no venv → defer entirely to the existing all-in-one
		# helper, which handles frameworks/conda + venv-on-top.
		log_message INFO "[${BRIGHT_GREEN}ezpz_setup${RESET}] No venv arg; using ${CYAN}ezpz_setup_env${RESET} flow (frameworks/conda + auto-venv)."
		ezpz_setup_env || return $?
		# frameworks/conda activate their own env; make sure the venv's
		# accelerator runtime wins over any system oneAPI pulled in as a
		# dependency (issue #308).
		ezpz_fix_accelerator_libpaths
		return 0
	fi

	# Flow B: venv path supplied → bare-modules + activate.
	log_message INFO "[${BRIGHT_GREEN}ezpz_setup${RESET}] Venv arg supplied; using bare-modules flow."

	# Resolve to absolute BEFORE checking existence: a relative path that
	# resolves to a non-existent file is the user's bug to fix, not ours
	# to silently rewrite.
	local venv_abs
	if ! venv_abs=$(ezpz_realpath "${venv_path}" 2>/dev/null); then
		# ezpz_realpath fails when the parent dir doesn't exist. Build the
		# absolute path WITHOUT requiring the parent to exist: a `cd` into a
		# missing parent yields an empty string, so the old
		# "$(cd $(dirname ...) && pwd)/$(basename ...)" form collapsed
		# `venvs/run` to `/run` — and since we now CREATE the venv, that would
		# mkdir at the filesystem root. Just prefix $PWD for relative paths.
		case "${venv_path}" in
		/*) venv_abs="${venv_path}" ;;
		*) venv_abs="${PWD}/${venv_path}" ;;
		esac
	fi
	local activate="${venv_abs}/bin/activate"

	# If the caller already has a torch-bearing python active (e.g. they ran
	# `module load frameworks/...` first), remember it NOW: ezpz_load_modules
	# below loads the bare stack, and on Aurora/Sunspot `module load oneapi/...`
	# swaps MODULEPATH and EVICTS a previously-loaded frameworks module —
	# leaving `python3` as the system 3.6 interpreter. Without this, telling a
	# user to "load a framework python and re-run" is impossible advice, since
	# this function would throw their python away before using it.
	local _preloaded_py=""
	if command -v python3 >/dev/null 2>&1 \
		&& python3 -c "import torch" >/dev/null 2>&1; then
		_preloaded_py="$(command -v python3)"
	fi

	# Load job env + modules BEFORE the venv existence check. Two reasons:
	#   1. auto-creation (below) needs `uv` and the correct module-provided
	#      python3 on PATH — creating against the bare login-node python would
	#      silently produce a venv without the framework (e.g. torch+xpu) build.
	#   2. even for an existing venv we want modules loaded first, unchanged.
	if ! ezpz_setup_job; then
		log_message ERROR "  - Job setup failed. Aborting."
		return 1
	fi
	if ! ezpz_load_modules; then
		log_message ERROR "  - Module load failed. Aborting."
		return 1
	fi

	# Auto-create the venv when missing (the function's job is to land you in a
	# working venv, and the modules loaded above provide `uv` + the right
	# python3). Opt out with EZPZ_NO_AUTO_VENV=1 to restore the strict "must
	# already exist" behavior (e.g. for CI that wants to fail loudly).
	if [[ ! -f "${activate}" ]]; then
		if [[ "${EZPZ_NO_AUTO_VENV:-0}" == "1" ]]; then
			log_message ERROR "  - venv not found at ${RED}${venv_abs}${RESET} (no ${activate})."
			log_message ERROR "  - EZPZ_NO_AUTO_VENV=1 set; not auto-creating. Create it with:"
			log_message ERROR "        uv venv --system-site-packages ${venv_abs}"
			return 1
		fi
		if ! command -v uv >/dev/null 2>&1; then
			log_message ERROR "  - venv not found at ${RED}${venv_abs}${RESET} and ${CYAN}uv${RESET} is not on PATH."
			log_message ERROR "  - Install uv (or create the venv manually) then re-run:"
			log_message ERROR "        uv venv --system-site-packages ${venv_abs}"
			return 1
		fi
		local _py
		# Prefer the torch-bearing python captured BEFORE ezpz_load_modules ran
		# (see _preloaded_py above): on Aurora/Sunspot the bare `oneapi` load
		# evicts a user's frameworks module, so the post-load `python3` is the
		# system 3.6 interpreter even when the user did the right thing.
		if [[ -n "${_preloaded_py}" ]]; then
			_py="${_preloaded_py}"
			log_message INFO "  - Using the framework python you had loaded: ${CYAN}${_py}${RESET}"
		else
			_py="$(command -v python3)"
		fi
		if [[ -z "${_py}" ]]; then
			log_message ERROR "  - No python3 on PATH; cannot create a venv."
			return 1
		fi
		# `ezpz_load_modules` deliberately loads only the BARE stack (oneAPI /
		# PrgEnv / CUDA deps) — NOT frameworks/conda — so on a clean login shell
		# `python3` may be the system interpreter with no accelerator torch
		# (observed on Sunspot: /usr/bin/python3 == 3.6.15, which is also below
		# this project's requires-python). Creating with --system-site-packages
		# against it would "succeed" while exposing nothing useful, leaving a
		# broken venv that fails later and confusingly. Refuse with actionable
		# guidance instead. EZPZ_ALLOW_BARE_VENV=1 proceeds anyway.
		if ! "${_py}" -c "import torch" >/dev/null 2>&1; then
			if [[ "${EZPZ_ALLOW_BARE_VENV:-0}" != "1" ]]; then
				log_message ERROR "  - venv not found at ${RED}${venv_abs}${RESET}, and the available python3"
				log_message ERROR "    (${CYAN}${_py}${RESET}) has no ${CYAN}torch${RESET} — the bare module stack does not"
				log_message ERROR "    provide a framework python, so auto-creating here would give you a"
				log_message ERROR "    venv WITHOUT the accelerator torch build. Do one of:"
				log_message ERROR "      1. use the all-in-one flow (loads frameworks/conda + makes a venv):"
				log_message ERROR "             ${CYAN}ezpz_setup${RESET}          # no venv argument"
				log_message ERROR "      2. load a framework python FIRST, then re-run — e.g."
				log_message ERROR "             ${CYAN}module load frameworks${RESET} && ${CYAN}ezpz_setup ${venv_path}${RESET}"
				log_message ERROR "         (it is picked up even though the bare module load evicts it)"
				log_message ERROR "      3. create it yourself, then re-run:"
				log_message ERROR "             ${CYAN}uv venv --system-site-packages ${venv_abs}${RESET}"
				log_message ERROR "      4. ${CYAN}EZPZ_ALLOW_BARE_VENV=1${RESET} to build against ${_py} anyway"
				log_message ERROR "         (NOT recommended on Aurora/Sunspot: yields a python 3.6 venv)"
				return 1
			fi
			log_message WARN "  - python3 (${_py}) has no torch; creating anyway (EZPZ_ALLOW_BARE_VENV=1)."
		fi
		log_message INFO "  - venv not found at ${CYAN}${venv_abs}${RESET}; creating with ${CYAN}uv${RESET} (python=${_py})..."
		mkdir -p "$(dirname "${venv_abs}")" 2>/dev/null || true
		if ! uv venv --python="${_py:-python3}" --system-site-packages "${venv_abs}"; then
			log_message ERROR "  - Failed to create venv at ${RED}${venv_abs}${RESET}."
			return 1
		fi
		if [[ ! -f "${activate}" ]]; then
			log_message ERROR "  - venv creation reported success but ${activate} is missing."
			return 1
		fi
		log_message INFO "  ${GREEN}[✓]${RESET} Created venv at: ${CYAN}${venv_abs}${RESET}"
	fi

	# shellcheck source=/dev/null
	if ! source "${activate}"; then
		log_message ERROR "  - Failed to activate venv at ${venv_abs}."
		return 1
	fi
	log_message INFO "  - Activated venv: ${CYAN}${VIRTUAL_ENV:-${venv_abs}}${RESET}"
	local python_exec
	python_exec="$(command -v python3)"
	if [[ -z "${python_exec}" ]]; then
		log_message ERROR "  - python3 not found on PATH after activating venv."
		return 1
	fi
	log_message INFO "  - Using python from: ${CYAN}${python_exec}${RESET}"
	export PYTHON_EXEC="${python_exec}"
	# Wheel-specific accelerator lib dirs + Cray MPICH path (issue #308).
	ezpz_fix_accelerator_libpaths
	log_message INFO "${GREEN}[✓]${RESET} Finished [${BRIGHT_GREEN}ezpz_setup${RESET}]"
	return 0
}

# -----------------------------------------------------------------------------
# Setup environment and install the `ezpz` package itself using pip.
# Calls `ezpz_setup_python`, `ezpz_setup_job`, then `pip install`.
#
# Usage:
#   source utils_modern.sh && ezpz_setup_install
#
# Args:
#   $@: Arguments passed to `ezpz_setup_job` (hostfile, jobenv_file).
# Outputs: Sets up envs, installs `ezpz`. Prints status. Exits(1) on failure.
# -----------------------------------------------------------------------------
ezpz_setup_install() {
	log_message INFO "[ezpz] Setting up Python environment\n"
	ezpz_setup_python || {
		log_message ERROR "Python setup failed. Aborting."
		return 1
	}

	log_message INFO "[ezpz] Setting up Job environment\n"
	ezpz_setup_job "$@" || {
		log_message ERROR "Job setup failed. Aborting."
		return 1
	}

	local target_env_path="${VIRTUAL_ENV:-${CONDA_PREFIX:-<unknown>}}"
	log_message INFO "[ezpz] Installing ezpz from GitHub into ${target_env_path}\n"

	if [[ -z "${PYTHON_EXEC:-}" ]]; then
		log_message WARN "PYTHON_EXEC not set. Attempting to set it now..."
		return 1
	fi

	# Install using pip, requiring virtualenv to avoid global installs if VIRTUAL_ENV is set
	local pip_cmd=("${PYTHON_EXEC}" -m pip install --upgrade "ezpz-ai")
	if [[ -n "${VIRTUAL_ENV:-}" ]]; then
		pip_cmd+=("--require-virtualenv")
	fi

	if ! "${pip_cmd[@]}"; then
		log_message ERROR "${RED}✘${RESET} Failed to install ezpz into ${target_env_path}"
		log_message ERROR "Please check the error messages above."
		return 1
	fi
	# printf "[ezpz] ${GREEN}:check: Done!${RESET}\n"
}

# Function to generate CPU ranges
ezpz_generate_cpu_ranges() {
	local cores_physical_start=$1
	local cores_logical_start=$2
	local ranks_per_socket=$3
	local cpu_ranges=""
	if [[ "${ranks_per_socket}" -le 0 ]]; then
		echo "Error: ranks_per_socket must be greater than 0"
		return 1
	fi
	local cores_per_rank=$((cores_per_socket_physical / ranks_per_socket))

	if [ "$ranks_per_socket" -gt "$cores_per_socket_physical" ]; then
		local remaining_ranks=$((ranks_per_socket - cores_per_socket_physical))

		# Assign ranks to physical cores
		for ((rank = 0; rank < cores_per_socket_physical; rank++)); do
			local physical_core=$((cores_physical_start + rank))
			cpu_ranges+="$physical_core:"
		done

		# Assign remaining ranks to logical cores
		for ((rank = 0; rank < remaining_ranks; rank++)); do
			local logical_core=$((cores_logical_start + rank))
			cpu_ranges+="$logical_core:"
		done
	else
		for ((rank = 0; rank < ranks_per_socket; rank++)); do
			local physical_start=$((cores_physical_start + rank * cores_per_rank + shift_amount))
			local logical_start=$((cores_logical_start + rank * cores_per_rank + shift_amount))

			if [[ $cores_per_rank -gt 1 ]]; then
				local physical_end=$((physical_start + cores_per_rank - 1))
				local logical_end=$((logical_start + cores_per_rank - 1))
				cpu_ranges+="$physical_start-$physical_end,$logical_start-$logical_end:"
			else
				cpu_ranges+="$physical_start,$logical_start:"
			fi
		done
	fi

	echo "${cpu_ranges%:}"
}

ezpz_get_cpu_bind_aurora() {
	# Constants
	local cores_per_socket_physical=52
	local cores_per_socket_logical=52
	local sockets=2
	local total_physical_cores=$((cores_per_socket_physical * sockets))

	# Check if number of ranks per node is provided
	if [[ "$#" == 1 ]]; then
		ranks_per_node=$1
	elif [ "$#" -lt 1 ]; then
		ranks_per_node="$(ezpz_get_num_gpus_per_host)"
		# echo "Usage: $0 <ranks_per_node> [shift_amount]"
		# return 1
	fi

	shift_amount=${2:-0} # Default shift amount is 0 if not provided

	if [ "$ranks_per_node" -eq 1 ]; then
		cpu_bind_list="0-$((cores_per_socket_physical * sockets + cores_per_socket_logical * sockets - 1))"
		echo "--cpu-bind=verbose,list:$cpu_bind_list"
		return 0
	fi

	# Round up ranks_per_node to the next even number if it's odd.
	# If adjustment is made, warn the user to prevent confusion about resource allocation.
	local was_odd=0
	if [ $((ranks_per_node % 2)) -ne 0 ]; then
		# log_message "Warning: ranks_per_node ($((ranks_per_node))) is odd. Rounding up to $((ranks_per_node + 1)) to ensure even allocation."
		ranks_per_node=$((ranks_per_node + 1))
		was_odd=1
	fi

	# Calculate the maximum allowable shift based on the remaining cores
	local ranks_per_socket
	local max_shift
	ranks_per_socket=$((ranks_per_node / sockets))
	max_shift=$((cores_per_socket_physical % ranks_per_socket))

	# Check if the shift amount is greater than the max allowable shift
	if [ "$shift_amount" -gt "$max_shift" ]; then
		# N.B. Uncomment to throw error, otherwise shift_amount is silently set to zero
		#echo "Error: Shift amount ($shift_amount) is greater than the maximum allowable shift ($max_shift)."
		#exit 1
		shift_amount=0
	fi
	local cpu_ranges_socket0
	local cpu_ranges_socket1
	cpu_ranges_socket0=$(ezpz_generate_cpu_ranges 0 104 $ranks_per_socket)
	cpu_ranges_socket1=$(ezpz_generate_cpu_ranges 52 156 $ranks_per_socket)

	# Combine the CPU ranges for both sockets in the correct order
	local cpu_bind_list
	cpu_bind_list="${cpu_ranges_socket0}:${cpu_ranges_socket1}"

	# Conditionally trim the last group if ranks_per_node was originally odd
	if [ "$was_odd" -eq 1 ]; then
		cpu_bind_list="${cpu_bind_list%:*}"
	fi
	echo "--cpu-bind=verbose,list:$cpu_bind_list"
}

printBlack() {
	printf "\e[1;30m%s\e[0m\n" "$@"
}
printRed() {
	printf "\e[1;31m%s\e[0m\n" "$@"
}
printGreen() {
	printf "\e[1;32m%s\e[0m\n" "$@"
}
printYellow() {
	printf "\e[1;33m%s\e[0m\n" "$@"
}
printBlue() {
	printf "\e[1;34m%s\e[0m\n" "$@"
}
printMagenta() {
	printf "\e[1;35m%s\e[0m\n" "$@"
}
printCyan() {
	printf "\e[1;36m%s\e[0m\n" "$@"
}

# A helper function to time the execution of a given command or function.
ezpz_timeit() {
	local start_time=${SECONDS}
	local cmd="$@"

	log_message INFO "Running: $cmd"
	# Execute the command passed as arguments
	"$@"

	# Check the exit status of the executed command
	# if [ $? -eq 0 ]; then
	if $? -eq 0; then
		local duration=$((SECONDS - start_time))
		log_message INFO "${GREEN}->${RESET} $(printf "['%s'] completed in %02d:%02d:%02d\n" "$cmd" $((duration / 3600)) $((duration % 3600 / 60)) $((duration % 60)))"
		# printf "-> '%s' completed in %02d:%02d:%02d\n" "$cmd" $(($duration/3600)) $(($duration%3600/60)) $(($duration%60))
	else
		echo "-> '%s' failed to execute." "$cmd"
		log_message "${RED}->${RESET} '${cmd}' failed to execute."
	fi
}

# ezpz_suite() {
#   ezpz-launch python3 -m ezpz.examples.vit --compile &&
#       ezpz-launch python3 -m ezpz.examples.fsdp &&
#       ezpz-launch python3 -m ezpz.examples.fsdp_tp --dataset=random --tp=2 --batch-size=2 --epochs=5 &&
#       ezpz-launch python3 -m ezpz.examples.diffusion --batch_size 1 --hf-dataset stanfordnlp/imdb &&
#       ezpz-launch python3 -m ezpz.examples.hf_trainer --streaming --dataset_name=eliplutchok/fineweb-small-sample --tokenizer_name meta-llama/Llama-3.2-1B --model_name_or_path meta-llama/Llama-3.2-1B --bf16=true --do_trai>
# }

# --- Main Execution Block (when sourced) ---
ezpz_check_working_dir_slurm() {
	# NOTE: [Scenario 1]
	# - If SLURM_SUBMIT_DIR is empty (not set) use $(pwd)
	local jobdir_name="SLURM_SUBMIT_DIR"
	if [[ -z "${SLURM_SUBMIT_DIR:-}" ]]; then
		# Set SLURM_SUBMIT_DIR as WORKING_DIR
		log_message WARN "${jobdir_name} is not set! Setting it to current working directory"
		log_message INFO "Exporting ${jobdir_name}=${GREEN}${WORKING_DIR}${RESET}"
		export SLURM_SUBMIT_DIR="${WORKING_DIR}"

		# NOTE: [Scenario 2]
		# - If SLURM_SUBMIT_DIR is set, check if it matches the current working directory
	elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
		if [[ "${WORKING_DIR}" != "${SLURM_SUBMIT_DIR:-}" ]]; then
			log_message WARN "Current working directory does not match SLURM_SUBMIT_DIR! This may cause issues with the job submission."
			log_message WARN "SLURM_SUBMIT_DIR" "$(printf "${RED}%s${RESET}" "${SLURM_SUBMIT_DIR}")"
			log_message WARN "WORKING_DIR" "$(printf "${GREEN}%s${RESET}" "${WORKING_DIR}")"
			log_message WARN "Exporting SLURM_SUBMIT_DIR=WORKING_DIR=$(printf "${BLUE}%s${RESET}" "${WORKING_DIR}") and continuing..."
			export SLURM_SUBMIT_DIR="${WORKING_DIR}"
		fi
	fi
}

ezpz_check_working_dir() {
	# The function's invariant: WORKING_DIR is set and non-empty on
	# success. ezpz_get_working_dir shells out to python3, which can
	# fail silently in a stripped environment (python3 not on PATH,
	# import error, etc.) — the command substitution returns empty
	# without raising. Catch that BEFORE we export so we never leak
	# WORKING_DIR="" into the parent shell's env: a downstream caller
	# that does `[[ -n "$WORKING_DIR" ]] && skip-recompute` would see
	# "the variable is set" and skip the real resolution, masking the
	# failure in a way that pre-fix behavior never did.
	local _resolved
	_resolved=$(ezpz_get_working_dir)
	if [[ -z "${_resolved}" ]]; then
		unset WORKING_DIR
		log_message ERROR "Unable to determine WORKING_DIR (ezpz_get_working_dir returned empty)."
		return 1
	fi
	WORKING_DIR="${_resolved}"
	export WORKING_DIR

	if [[ -d .git ]]; then
		GIT_COMMIT_HASH=$(git rev-parse HEAD) && export GIT_COMMIT_HASH
		GIT_BRANCH=$(git branch --show-current) && export GIT_BRANCH
	else
		log_message WARN "No .git directory found in WORKING_DIR (${GREEN}${WORKING_DIR}${RESET}). Skipping Git info export."
	fi

	local scheduler_rc=0
	scheduler_type=$(ezpz_get_scheduler_type)
	if [[ "${scheduler_type}" == "pbs" ]]; then
		log_message INFO "Detected PBS scheduler environment."
		ezpz_check_working_dir_pbs
		scheduler_rc=$?
	elif [[ "${scheduler_type}" == "slurm" ]]; then
		log_message INFO "Detected SLURM scheduler environment."
		ezpz_check_working_dir_slurm
		scheduler_rc=$?
	else
		log_message INFO "No PBS or SLURM scheduler environment detected."
		log_message INFO "Unable to detect PBS or SLURM working directory info..."
		log_message INFO "Using current working directory (${GREEN}${WORKING_DIR}${RESET}) as working directory..."
	fi

	return "${scheduler_rc}"
}

# -----------------------------------------------------------------------------
# Main logic executed when the script is sourced.
# Determines the working directory based on PBS_O_WORKDIR, SLURM_SUBMIT_DIR, or pwd.
# Exports WORKING_DIR.
# -----------------------------------------------------------------------------
ezpz_get_working_dir() {
	python3 -c 'import os; print(os.getcwd())'
}

ezpz_check_working_dir_pbs() {
	# NOTE: [Scenario 1]
	# - If PBS_O_WORKDIR is empty (not set) use $(pwd)
	local jobdir_name="PBS_O_WORKDIR"
	if [[ -z "${PBS_O_WORKDIR:-}" ]]; then
		# Set PBS_O_WORKDIR as WORKING_DIR
		log_message WARN "${jobdir_name} is not set! Setting it to current working directory"
		log_message INFO "Exporting ${jobdir_name}=${GREEN}${WORKING_DIR}${RESET}"
		export PBS_O_WORKDIR="${WORKING_DIR}"

		# NOTE: [Scenario 2]
		# - If PBS_O_WORKDIR is set, check if it matches the current working directory
	elif [[ -n "${PBS_O_WORKDIR:-}" ]]; then
		if [[ "${WORKING_DIR}" != "${PBS_O_WORKDIR:-}" ]]; then
			log_message WARN "Current working directory does not match PBS_O_WORKDIR! This may cause issues with the job submission."
			log_message WARN "PBS_O_WORKDIR" "$(printf "${RED}%s${RESET}" "${PBS_O_WORKDIR}")"
			log_message WARN "WORKING_DIR" "$(printf "${GREEN}%s${RESET}" "${WORKING_DIR}")"
			log_message WARN "Exporting PBS_O_WORKDIR=WORKING_DIR=$(printf "${BLUE}%s${RESET}" "${WORKING_DIR}") and continuing..."
			export PBS_O_WORKDIR="${WORKING_DIR}"
		fi
	fi
}

# Run ezpz without installing — always latest from main.
# Usage: ezpzx <ezpz-subcommand> [args...]  e.g. ezpzx launch python3 -m ezpz.examples.test
# Uses TMPDIR=$(pwd) so uvx caches next to your workdir, not in a shared tmp.
ezpzx() {
	TMPDIR="$(pwd)" uvx --from ezpz-ai ezpz "${@}"
}

# --- Script Entry Point ---
if [[ -n "${EZPZ_CHECK_WORKING_DIR:-}" ]]; then
	if ! ezpz_check_working_dir; then
		log_message ERROR "Failed to set WORKING_DIR. Please check your environment."
	fi
fi

# If DEBUG mode was enabled, turn off command tracing now that setup is done.
# if [[ -n "${DEBUG:-}" ]]; then
#   set -x
#   log_message WARN "DEBUG MODE IS ${RED}OFF${RESET}"
#   set +x
# fi
