# !/bin/bash

# Extract version from pyproject.toml (single source of truth)
get_version_from_pyproject() {
    local pyproject_path="$1/pyproject.toml"
    if [[ -f "$pyproject_path" ]]; then
        grep -E '^version\s*=' "$pyproject_path" | sed -E 's/version\s*=\s*"(.*)"/\1/' | head -1
    fi
}

# Get version from GitHub API for remote execution
get_version_from_github() {
    local github_url="https://raw.githubusercontent.com/aicell-lab/bioengine/main/pyproject.toml"
    if command -v curl >/dev/null 2>&1; then
        curl -s "$github_url" | grep -E '^version\s*=' | sed -E 's/version\s*=\s*"(.*)"/\1/' | head -1
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- "$github_url" | grep -E '^version\s*=' | sed -E 's/version\s*=\s*"(.*)"/\1/' | head -1
    fi
}

# Determine the script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Get version from pyproject.toml (local) or GitHub (remote)
VERSION=$(get_version_from_pyproject "$PROJECT_ROOT")

if [[ -z "$VERSION" ]]; then
    # If no local pyproject.toml, try to fetch from GitHub
    echo "Local pyproject.toml not found, fetching version from GitHub..."
    VERSION=$(get_version_from_github)
    
    if [[ -z "$VERSION" ]]; then
        echo "❌ Error: Could not determine version from local pyproject.toml or GitHub."
        echo "   This script requires either:"
        echo "   1. Running from a cloned bioengine repository, or"
        echo "   2. Internet access to fetch version from GitHub"
        exit 1
    else
        echo "✅ Found version $VERSION from GitHub"
    fi
else
    echo "✅ Found version $VERSION from local pyproject.toml"
fi

DEFAULT_IMAGE="ghcr.io/aicell-lab/bioengine-worker:$VERSION"
WORKING_DIR=$(pwd)

# Save all arguments
BIOENGINE_WORKER_ARGS=("$@")

# === Determine container command ===

if command -v apptainer &> /dev/null; then
    CONTAINER_CMD="apptainer"
elif command -v singularity &> /dev/null; then
    CONTAINER_CMD="singularity"
else
    echo "Neither Apptainer nor Singularity could be found. Please install one of them first."
    exit 1
fi

# === Define functions for argument handling ===

# Function to get argument value
get_arg_value() {
    local tag="$1"
    local default="$2"

    # Check if the tag is present in the arguments
    local value="$default"
    for ((i=0; i<${#BIOENGINE_WORKER_ARGS[@]}; i++)); do
        if [[ "${BIOENGINE_WORKER_ARGS[i]}" == "$tag" ]] && [ $((i+1)) -lt ${#BIOENGINE_WORKER_ARGS[@]} ]; then
            value="${BIOENGINE_WORKER_ARGS[i+1]}"
            break
        elif [[ "${BIOENGINE_WORKER_ARGS[i]}" == "$tag="* ]]; then
            value="${BIOENGINE_WORKER_ARGS[i]#*=}"
            break
        fi
    done

    echo "$value"
}

# Function to set/update an argument value
set_arg_value() {
    local tag="$1"
    local value="$2"
    local found=false
    
    # Look for existing argument
    for ((i=0; i<${#BIOENGINE_WORKER_ARGS[@]}; i++)); do
        if [[ "${BIOENGINE_WORKER_ARGS[i]}" == "$tag" ]] && [ $((i+1)) -lt ${#BIOENGINE_WORKER_ARGS[@]} ]; then
            # Update space-separated format
            BIOENGINE_WORKER_ARGS[i+1]="$value"
            found=true
            break
        elif [[ "${BIOENGINE_WORKER_ARGS[i]}" == "$tag="* ]]; then
            # Update equals format
            BIOENGINE_WORKER_ARGS[i]="$tag=$value"
            found=true
            break
        fi
    done
    
    # Add new argument if not found
    if [ "$found" = false ]; then
        BIOENGINE_WORKER_ARGS+=("$tag" "$value")
    fi
}

# Function: detect a boolean (presence-only) CLI flag and strip it from the
# arguments forwarded to the worker. Writes the result ("true"/"false") into
# the global TAKE_FLAG_RESULT and mutates BIOENGINE_WORKER_ARGS in place
# (must therefore be invoked without command substitution so the parent
# shell sees the change). The flag is removed so python never receives it.
take_flag() {
    local tag="$1"
    TAKE_FLAG_RESULT=false
    local cleaned=()
    for ((i=0; i<${#BIOENGINE_WORKER_ARGS[@]}; i++)); do
        local arg="${BIOENGINE_WORKER_ARGS[i]}"
        if [[ "$arg" == "$tag" || "$arg" == "$tag=true" || "$arg" == "$tag=1" ]]; then
            TAKE_FLAG_RESULT=true
        elif [[ "$arg" == "$tag=false" || "$arg" == "$tag=0" ]]; then
            : # explicit false; drop the arg but leave TAKE_FLAG_RESULT=false
        else
            cleaned+=("$arg")
        fi
    done
    BIOENGINE_WORKER_ARGS=("${cleaned[@]}")
}

# Function: read a boolean flag that BOTH this launcher and the worker need.
#
# take_flag is for flags only this script understands, so it strips them. This
# one is for a flag the worker ALSO declares, so it has to answer the question
# here AND still hand python something argparse accepts. It writes "true"/"false"
# into READ_SHARED_FLAG_RESULT and, like take_flag, mutates
# BIOENGINE_WORKER_ARGS in place -- so it must be called WITHOUT command
# substitution, or the parent shell never sees the rewrite.
#
# ⚠ WHY THIS EXISTS, MEASURED. `--debug` used to be read with
# `get_arg_value "--debug" "false"`, which returns the NEXT TOKEN and does not
# remove the flag. That made the flag's meaning depend on its POSITION, and it
# failed in opposite directions on either side:
#
#   --debug true          the launcher saw "true" and enabled the bind, then
#                         forwarded `--debug true` to a store_true argument, and
#                         the worker died at argument parsing with
#                         "unrecognized arguments: true" before constructing
#                         anything.
#   --debug (last arg)    get_arg_value's `i+1 < len` test failed, so the
#                         default "false" won: the bind SILENTLY did not happen
#                         while the worker started normally. That is the
#                         dangerous one -- `--debug` is how a checkout is bound
#                         over the image's own code, so a validation run that
#                         spells it this way measures the PUBLISHED image and
#                         reads as a pass for the branch. Measured on a real
#                         site: no bind line, no argparse complaint, worker up,
#                         and the file the branch's worker writes absent.
#   --debug --next-flag   worked, because the following token happened to be
#                         truthy.
#
# So every spelling below is accepted wherever it appears, and python is handed
# exactly the bare flag when it is on and nothing at all when it is off. An
# explicit `--debug false` is honoured as off rather than treated as presence.
#
# ⚠ THE THREE RULES THAT MATTER, each put here because the obvious version of
# this function broke one of them:
#
# 1. THE SAME WORDS ON BOTH SIDES OF THE SEPARATOR. `--debug True` and
#    `--debug=True` must agree. A first cut listed True|TRUE in the space
#    branch and only =true|=1 in the equals branch, so `--debug=True` matched
#    nothing, was forwarded verbatim, and the worker died with
#    "argument --debug: ignored explicit argument True". One function, one word,
#    two answers depending on punctuation. Both branches now fold case and share
#    one word list.
#
# 2. AN UNRECOGNISED VALUE IS AN ERROR, NOT A SHRUG. `--debug yes` used to take
#    the "bare flag" branch: the bind was enabled, `yes` was LEFT in the
#    forwarded arguments, and the worker died with "unrecognized arguments: yes"
#    -- a spelling this launcher had just accepted. The worker declares no
#    positionals, so a bare word after `--debug` can never be valid, and
#    guessing which side it belongs to is what produced that. It stops here,
#    loudly, before the container starts.
#
# 3. AN ABBREVIATION IS WORSE THAN A TYPO. The worker's argparse runs with
#    allow_abbrev, so `--deb` and `--debu` parse as debug=True there, while an
#    exact match here reads them as absent. Debug logging comes on, the /app
#    bind does NOT happen, and the published image runs while the operator
#    believes they are testing a checkout -- the same silent substitution this
#    whole function exists to remove, reached through a shorter spelling. A
#    prefix of the tag is therefore refused rather than ignored.
read_shared_flag() {
    local tag="$1"
    READ_SHARED_FLAG_RESULT=false
    local cleaned=()
    local i=0
    local n=${#BIOENGINE_WORKER_ARGS[@]}
    local accepted="true/1/yes/y/on or false/0/no/n/off (case-insensitive), or no value at all"

    # One word list, folded to lower case, used by BOTH separators. Rule 1.
    #
    # ⚠ IT ANSWERS WITH ITS EXIT STATUS, SO EVERY CALL MUST CATCH IT. A bare
    # `_shared_flag_word "$x"; w=$?` reads correctly and is one `set -e` away
    # from being the silent failure this whole function exists to remove: this
    # script sets no `-e` today, but under one, the "false" answer -- exit 1 --
    # aborts the launcher before anything starts, with no message and no result.
    # Measured on this function, driven with `--debug false`: under `set -e`,
    # rc=1 and empty stdout; under `set +e`, rc=0 and `RESULT=false`. So both
    # call sites below use `|| w=$?`, where the left-hand side of `||` is exempt
    # from `-e` and the status is captured instead of propagating.
    _shared_flag_word() {   # 0=true 1=false 2=not a boolean word
        case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')" in
            true|1|yes|y|on) return 0 ;;
            false|0|no|n|off) return 1 ;;
            *) return 2 ;;
        esac
    }

    while [ $i -lt $n ]; do
        local arg="${BIOENGINE_WORKER_ARGS[i]}"
        local head="${arg%%=*}"

        # Rule 3: a strict prefix of the tag. argparse would accept it; this
        # would not; so neither does, and the operator is told.
        if [[ "$head" == --?* && "$head" != "$tag" && "$tag" == "$head"* ]]; then
            echo "Error: '$arg' is an abbreviation of $tag." >&2
            echo "       The worker's argument parser accepts abbreviations and this script does" >&2
            echo "       not, so this would turn the worker's debug logging on while silently" >&2
            echo "       skipping the bind of the current checkout over the image -- the run would" >&2
            echo "       then measure the published image. Spell it $tag." >&2
            exit 1
        fi

        if [[ "$arg" == "$tag" ]]; then
            # ⚠ "ABSENT" AND "EMPTY" ARE DIFFERENT ANSWERS, AND `-z` CONFLATES
            # THEM. Asking `[ -z "$next" ]` read `--debug ""` as the trailing
            # form: it turned the bind on, did NOT consume the empty token, and
            # forwarded it, so the worker exited with `unrecognized arguments: `
            # -- the exact death rule 2 exists to prevent, reached from a
            # spelling this function had just accepted. A wrapper writing
            # `--debug "$VAR"` with VAR unset hits it. So ask about the
            # POSITION instead, and let an empty string fall through to the
            # word check, which refuses it just as `--debug=` is refused.
            local next="" has_next=0
            if [ $((i+1)) -lt $n ]; then
                has_next=1
                next="${BIOENGINE_WORKER_ARGS[i+1]}"
            fi
            if [ $has_next -eq 0 ] || [[ "$next" == -* ]]; then
                # Bare flag: nothing follows, or what follows is somebody
                # else's argument. This is the trailing form, and it is ON.
                READ_SHARED_FLAG_RESULT=true; i=$((i+1)); continue
            fi
            local w=0; _shared_flag_word "$next" || w=$?
            if [ "$w" -eq 0 ]; then
                READ_SHARED_FLAG_RESULT=true; i=$((i+2)); continue
            elif [ "$w" -eq 1 ]; then
                READ_SHARED_FLAG_RESULT=false; i=$((i+2)); continue
            fi
            # Rule 2.
            echo "Error: $tag was given the value '$next', which is not a boolean." >&2
            echo "       Accepted: $accepted." >&2
            echo "       Leaving it in place would forward '$next' to the worker, which declares" >&2
            echo "       no positional arguments and would exit with 'unrecognized arguments:" >&2
            echo "       $next'. Refusing here instead of starting a container that cannot run." >&2
            exit 1
        elif [[ "$head" == "$tag" && "$arg" == *=* ]]; then
            local val="${arg#*=}"
            local w=0; _shared_flag_word "$val" || w=$?
            if [ "$w" -eq 0 ]; then
                READ_SHARED_FLAG_RESULT=true; i=$((i+1)); continue
            elif [ "$w" -eq 1 ]; then
                READ_SHARED_FLAG_RESULT=false; i=$((i+1)); continue
            fi
            # Rule 1 + rule 2: the equals form refuses exactly what the space
            # form refuses, with the same word list.
            echo "Error: $tag was given the value '$val', which is not a boolean." >&2
            echo "       Accepted: $accepted." >&2
            echo "       Forwarding '$arg' verbatim would make the worker exit with" >&2
            echo "       'argument $tag: ignored explicit argument $val'." >&2
            exit 1
        fi
        cleaned+=("$arg")
        i=$((i+1))
    done
    BIOENGINE_WORKER_ARGS=("${cleaned[@]}")
    # Re-added in the one spelling the worker's argparse accepts. Position is
    # irrelevant to a store_true, and normalising here is what stops the
    # forwarded form depending on how the operator typed it.
    if [ "$READ_SHARED_FLAG_RESULT" = true ]; then
        BIOENGINE_WORKER_ARGS+=("$tag")
    fi
}

# Same pattern as take_flag but for value-bearing launcher-only flags
# ("--tag value" or "--tag=value"). Writes the value into TAKE_VALUE_RESULT
# (defaulting to $2) and strips the flag + its value from BIOENGINE_WORKER_ARGS
# so the Python worker never receives them.
take_value() {
    local tag="$1"
    local default="$2"
    TAKE_VALUE_RESULT="$default"
    local cleaned=()
    local i=0
    local n=${#BIOENGINE_WORKER_ARGS[@]}
    while [ $i -lt $n ]; do
        local arg="${BIOENGINE_WORKER_ARGS[i]}"
        if [[ "$arg" == "$tag" ]] && [ $((i+1)) -lt $n ]; then
            TAKE_VALUE_RESULT="${BIOENGINE_WORKER_ARGS[i+1]}"
            i=$((i+2))
            continue
        elif [[ "$arg" == "$tag="* ]]; then
            TAKE_VALUE_RESULT="${arg#*=}"
            i=$((i+1))
            continue
        fi
        cleaned+=("$arg")
        i=$((i+1))
    done
    BIOENGINE_WORKER_ARGS=("${cleaned[@]}")
}

# Function to define bind mounts
BIND_OPTS=()
add_bind() {
    if [[ ! -e "$1" ]]; then
        echo "Warning: $1 does not exist."
        exit 1
    fi
    if [[ $# -eq 1 ]]; then
        BIND_OPTS+=("--bind=$1")
    elif [[ $# -eq 2 ]]; then
        BIND_OPTS+=("--bind=$1:$2")
    elif [[ $# -eq 3 ]]; then
        BIND_OPTS+=("--bind=$1:$2:$3")
    else
        echo "Error: Invalid number of arguments for add_bind function."
        exit 1
    fi
}

# Function to define environment variables
ENV_VARS=()
add_env() {
    if [[ -n "$2" ]]; then
        ENV_VARS+=("--env=$1=$2")
    fi
}

# === Ensure mode is set to "slurm" ===

# Check if the mode is set to something else than "slurm"
MODE=$(get_arg_value "--mode" "slurm")
if [[ "$MODE" != "slurm" ]]; then
    echo "Error: Invalid mode '$MODE'. For modes other than 'slurm', please run the 'bioengine' container directly. Check out the configuration wizard at https://bioimage.io/#/bioengine."
    exit 1
fi

# Always pass --mode slurm to the worker (the bioengine CLI requires it)
set_arg_value "--mode" "$MODE"

# === Load BioEngine image ===

# Get the BioEngine workspace directory
WORKSPACE_DIR=$(get_arg_value "--workspace-dir" "${HOME}/.bioengine")
WORKSPACE_DIR=$(realpath $WORKSPACE_DIR)

# Launcher-only: --apptainer-cachedir / --singularity-cachedir control
# where the image is cached/built. They must be stripped before the args
# are forwarded to python -m bioengine.worker, which does not know them.
take_value "--apptainer-cachedir" ""
IMAGE_CACHEDIR="$TAKE_VALUE_RESULT"
if [[ -z "$IMAGE_CACHEDIR" ]]; then
    take_value "--singularity-cachedir" "$WORKSPACE_DIR/images"
    IMAGE_CACHEDIR="$TAKE_VALUE_RESULT"
else
    take_value "--singularity-cachedir" ""   # strip even if unused
fi
IMAGE_CACHEDIR=$(realpath $IMAGE_CACHEDIR)
mkdir -p $IMAGE_CACHEDIR
SINGULARITY_CACHEDIR=$IMAGE_CACHEDIR
APPTAINER_CACHEDIR=$IMAGE_CACHEDIR

# Get the path to the image
IMAGE="$(get_arg_value "--image" $DEFAULT_IMAGE)"

# Auto-sandbox flag: build (or reuse) an apptainer sandbox dir from the docker
# reference, then use that as the image. Useful on clusters where the SIF
# build path is broken (e.g. apptainer 1.5.x + yama.ptrace_scope=2 fails the
# proot/mksquashfs invocation; see PR #76 context). The flag is stripped from
# the arguments forwarded to the worker so python never sees it.
take_flag "--sandbox"
SANDBOX_MODE="$TAKE_FLAG_RESULT"

if [[ "$SANDBOX_MODE" == "true" ]]; then
    if [[ "$IMAGE" == *.sif || -d "$IMAGE" ]]; then
        echo "Error: --sandbox cannot be combined with a local .sif or sandbox-dir --image; pass a docker reference instead."
        exit 1
    fi
    # Strip an optional docker:// prefix to derive a safe directory name.
    SANDBOX_SRC="${IMAGE#docker://}"
    SANDBOX_NAME="$(echo "$SANDBOX_SRC" | tr '/:' '__')-sandbox"
    SANDBOX_DIR="$IMAGE_CACHEDIR/$SANDBOX_NAME"
    if [[ ! -d "$SANDBOX_DIR" ]]; then
        echo "Building apptainer sandbox from docker://${SANDBOX_SRC} → $SANDBOX_DIR (one-time, this can take several minutes) ..."
        APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$HOME/.apptainer-tmp}"
        mkdir -p "$APPTAINER_TMPDIR"
        if ! APPTAINER_TMPDIR="$APPTAINER_TMPDIR" \
             $CONTAINER_CMD build --sandbox "$SANDBOX_DIR" "docker://${SANDBOX_SRC}"; then
            echo "Error: sandbox build failed; aborting."
            rm -rf "$SANDBOX_DIR"
            exit 1
        fi
    else
        echo "Reusing cached apptainer sandbox at $SANDBOX_DIR"
    fi
    IMAGE="$SANDBOX_DIR"
fi

# Get the image name and version
if [[ "$IMAGE" == *.sif ]]; then
    # Check if local Singularity image file exists
    IMAGE=$(realpath $IMAGE)
    if [ ! -f "$IMAGE" ]; then
        echo "Error: Image file $IMAGE not found."
        exit 1
    fi
elif [[ -d "$IMAGE" ]]; then
    # Apptainer sandbox directory image. Required on hosts where
    # `apptainer pull` / `apptainer build sif` is broken (e.g. kernel
    # yama.ptrace_scope=2 blocks the proot/mksquashfs path). Built
    # automatically when --sandbox is passed, or supplied directly via
    # --image /path/to/sandbox-dir.
    IMAGE=$(realpath $IMAGE)
elif [[ "$IMAGE" != docker://* ]]; then
    # Add docker:// prefix if not present
    IMAGE="docker://${IMAGE}"
fi
set_arg_value "--image" $IMAGE

# === Set up bind mounts ===

# Add SLURM-specific bindings
if [[ "$MODE" == "slurm" ]]; then
    # Binaries
    add_bind $(which sinfo)
    add_bind $(which sbatch)
    add_bind $(which squeue)
    add_bind $(which scancel)

    # Configuration files
    add_bind "/etc/hosts"
    add_bind "/etc/localtime"
    add_bind "/etc/passwd"
    add_bind "/etc/group"
    add_bind "/etc/slurm"
    add_bind "/etc/munge"

    # SLURM and Munge libraries
    add_bind "/usr/lib64/slurm"
    for lib in /usr/lib64/libmunge.so*; do
        add_bind "$lib"
    done

    # Munge sockets
    add_bind "/var/run/munge"
    # Munge key
    add_bind "/var/lib/munge"
    # Munge logs
    add_bind "/var/log/munge"
fi


# Add BioEngine worker bindings

# WORKSPACE_DIR is needed by the BioEngine worker -> container path
mkdir -p $WORKSPACE_DIR
add_bind $WORKSPACE_DIR "${HOME}/.bioengine"
set_arg_value "--workspace-dir" "${HOME}/.bioengine"

# Pass the real workspace_dir to the SLURM worker node via --worker-workspace-dir
WORKER_WORKSPACE_DIR=$(get_arg_value "--worker-workspace-dir" $WORKSPACE_DIR)
WORKER_WORKSPACE_DIR=$(realpath $WORKER_WORKSPACE_DIR)
set_arg_value "--worker-workspace-dir" $WORKER_WORKSPACE_DIR

# The worker records the SLURM job name it submits under INSIDE this directory, and
# cleanup() below reads it back, so the head container has to be able to write here.
# Nothing else required that: until now this path was only ever used by sbatch and on
# the compute node, so a site whose apptainer config binds neither $HOME nor this path
# would have left the write failing and every GPU job orphaned to its time limit.
# Bound at the same path on both sides so the name the worker writes and the file this
# script reads are the same file.
mkdir -p $WORKER_WORKSPACE_DIR
add_bind $WORKER_WORKSPACE_DIR $WORKER_WORKSPACE_DIR

# Check if the flag `--debug` is set
#
# Called WITHOUT command substitution on purpose: read_shared_flag rewrites
# BIOENGINE_WORKER_ARGS, and a subshell would discard that rewrite while still
# returning the right answer -- so the bind would be decided correctly and the
# worker would still receive the un-normalised form.
read_shared_flag "--debug"
DEBUG_MODE=$READ_SHARED_FLAG_RESULT
if [[ "$DEBUG_MODE" == "true" ]]; then
    echo "Debug mode is enabled. Binding current working directory ($WORKING_DIR) to /app in the container."
    echo ""

    # Add debug bindings
    add_bind $WORKING_DIR "/app"

    echo "Starting BioEngine worker with the following arguments:"
    for arg in "${BIOENGINE_WORKER_ARGS[@]}"; do
        echo "  $arg"
    done
    echo ""

    echo "Starting BioEngine worker with the following environment variables:"
    for env in "${ENV_VARS[@]}"; do
        echo "  $env"
    done
    echo ""

    echo "Starting BioEngine worker with the following bind mounts:"
    for bind in "${BIND_OPTS[@]}"; do
        echo "  $bind"
    done
    echo ""
fi

# === Set up environment variables ===

# Export environment variables from .env file if it exists
if [ -f "$WORKING_DIR/.env" ]; then
    set -a
    source $WORKING_DIR/.env
    set +a
fi

# Add environment variables
add_env "USER" "$USER"

# The worker switches Ray's usage reports off unless this says otherwise
add_env "RAY_USAGE_STATS_ENABLED" "$RAY_USAGE_STATS_ENABLED"

# Add Hypha token if available
# Through the environment, not as an option: options show up in the process list.
if [ -n "$HYPHA_TOKEN" ]; then
    export APPTAINERENV_HYPHA_TOKEN="$HYPHA_TOKEN"
    export SINGULARITYENV_HYPHA_TOKEN="$HYPHA_TOKEN"
fi

# === Set up cleanup ===

cleanup() {
    # TODO: try to prevent SIGINT and SIGTERM from being sent to the container, then call service.cleanup() using http API
    echo "Making sure the Ray head node is stopped..."
    $CONTAINER_CMD exec "$IMAGE" ray stop --force

    # If running in SLURM mode, cancel any remaining SLURM jobs
    #
    # Cancel only THIS worker's jobs. The name is derived per worker and
    # recorded by the worker itself (see SLURM_JOB_NAME_FILE in
    # bioengine/cluster/slurm_workers.py); it is read back here rather than
    # recomputed, so the name a worker submits under and the name this cancels
    # by cannot drift apart.
    #
    # This used to cancel every job this unix account had named "ray_worker",
    # computed at exit time -- which on an account running two workers meant
    # taking down the other one's jobs too.
    if [[ "$MODE" == "slurm" ]]; then
        echo "Cleaning up any remaining Ray worker jobs..."
        JOB_NAME_FILE="$WORKER_WORKSPACE_DIR/.bioengine_slurm_job_name"
        WORKER_JOB_NAME=""
        if [[ -r "$JOB_NAME_FILE" ]]; then
            read -r WORKER_JOB_NAME < "$JOB_NAME_FILE"
        fi
        if [[ -z "$WORKER_JOB_NAME" ]]; then
            # Cancelling by a guessed name here is how a foreign worker's jobs
            # used to die, so cancel nothing.
            #
            # Say only what is known. "This worker submitted no jobs" would be
            # the common case and a dangerous thing to assert: if the worker did
            # submit jobs and then failed to record its name -- an unwritable or
            # unbound workspace directory -- that sentence is false precisely
            # when GPU jobs are being left to run to their time limit.
            echo "WARNING: no SLURM job name recorded at $JOB_NAME_FILE, so no jobs were cancelled."
            echo "         If this worker did submit jobs, they are STILL RUNNING and will"
            echo "         bill until their time limit. Check with:"
            echo "             squeue -u $USER -o '%i %j %T'"
            echo "         and cancel any ray_worker-* jobs of yours by hand."
        else
            WORKER_JOB_IDS=$(squeue -u $USER -n "$WORKER_JOB_NAME" -h -o "%i")
            if [[ -n "$WORKER_JOB_IDS" ]]; then
                while read -r jobid; do
                    scancel $jobid
                done <<< "$WORKER_JOB_IDS"
                echo "All Ray worker jobs named $WORKER_JOB_NAME have been successfully canceled."
            else
                echo "No Ray worker jobs named $WORKER_JOB_NAME found to cancel."
            fi
        fi
    fi
}

# Set trap to ensure cleanup runs on script exit (normal or abnormal)
trap cleanup EXIT

# === Run the BioEngine worker ===

# Run with clean environment
$CONTAINER_CMD exec \
    --cleanenv \
    --pwd /app \
    "${ENV_VARS[@]}" \
    "${BIND_OPTS[@]}" \
    "$IMAGE" \
    python -m bioengine.worker "${BIOENGINE_WORKER_ARGS[@]}"