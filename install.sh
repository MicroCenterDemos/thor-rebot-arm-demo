#!/usr/bin/env bash
# install.sh - one-shot machine setup for the reBot Arm hand-teleop app.
#
# This is a *technician* script, meant to be run once by whoever is
# preparing a machine before it goes out to a store - not something a
# store employee should ever need to run themselves. It does not touch
# the arm's own physical assembly/power (see the setup guide for that);
# it only prepares the Linux host: the Python environment, the vendored
# robot-control library (and its config, pointed at the RS arm on can_arm),
# the CAN adapter's auto-naming, and a one-click desktop launcher for
# day-to-day use.
#
# It does NOT build the PEAK PCAN-USB kernel driver - that's a separate,
# kernel-version-specific step (setup guide, Section 7). The CAN step below
# only renames/configures an interface once that driver creates it.
#
# Targets the platform this app was actually built/tested on: an NVIDIA
# Jetson (aarch64) running Ubuntu 24.04, with a PEAK PCAN-USB-compatible
# adapter wired to a reBot Arm B601-RS. It *may* work elsewhere (the
# Python side has no Jetson-specific code), but the CAN auto-naming step
# assumes systemd-networkd is present and active, which isn't guaranteed
# off Ubuntu.
#
# Safe to re-run: every step checks whether its outcome already exists
# before doing anything, so re-running after a partial/failed run (or to
# pick up an update) just fills in whatever's still missing.
#
# Usage:
#   ./install.sh
#
# Configuration (environment variables, all optional - defaults match
# this project's own layout):
#   REBOT_HAND_TELEOP_SRC   Where to get the hand-teleop app code from, if
#                           it's not already at REBOT_HAND_TELEOP_DIR. A
#                           git URL (https://... or git@...) or a local
#                           path (e.g. a mounted USB drive). REQUIRED the
#                           first time you run this on a new machine -
#                           e.g. https://github.com/MicroCenterDemos/thor-rebot-arm-demo.git
#                           See the setup guide's "Getting the app code
#                           onto a new machine" section for options.
#   REBOT_HAND_TELEOP_DIR   Where the app ends up. Default: ~/rebot_hand_teleop
#   REBOTARM_ROS2_DIR       Where the vendored control-library checkout
#                           goes. Default: ~/rebotarm_ros2
#   MINIFORGE_DIR           Where to install conda, if not already
#                           installed. Default: ~/miniforge3
#   SKIP_WILOR              Set to 1 to skip the GPU hand model (PyTorch,
#                           Ultralytics, ~2.6 GB WiLoR download); the app
#                           then uses MediaPipe on the CPU.
#   SKIP_KEEP_AWAKE         Set to 1 to leave Ubuntu's screen-blank/lock and
#                           auto-suspend settings alone (by default they're
#                           turned off so the demo never sleeps - see
#                           keep_awake.sh).
#   SKIP_CAN_SETUP          Set to 1 to skip the udev/systemd CAN steps
#                           (e.g. testing on a machine with no adapter
#                           plugged in yet, or a non-systemd-networkd host
#                           where you'll wire up CAN some other way -
#                           see CAN_SETUP.md's manual fallback).
set -euo pipefail

# ---------------------------------------------------------------------------
# 0. Preflight
# ---------------------------------------------------------------------------
log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$1"; }
ok()   { printf '  \033[1;32m✓\033[0m %s\n' "$1"; }
warn() { printf '  \033[1;33m!\033[0m %s\n' "$1"; }
die()  { printf '\n\033[1;31mERROR:\033[0m %s\n' "$1" >&2; exit 1; }

if [ "$(id -u)" -eq 0 ]; then
    die "Don't run this as root/sudo - it installs conda and clones repos into YOUR home directory, and will ask for sudo itself only for the two CAN system files that genuinely need it."
fi

log "Checking platform"
os_id="$(. /etc/os-release 2>/dev/null && echo "$ID" || echo unknown)"
arch="$(uname -m)"
if [ "$os_id" != "ubuntu" ]; then
    warn "This was built for Ubuntu; detected ID=$os_id. Continuing anyway, but the CAN auto-naming step (systemd-networkd) may not apply."
fi
if [ "$arch" != "aarch64" ]; then
    warn "This was built for a Jetson (aarch64); detected $arch. Continuing anyway - everything except pre-built package availability should still work."
fi
ok "OS=$os_id arch=$arch"

REBOT_HAND_TELEOP_DIR="${REBOT_HAND_TELEOP_DIR:-$HOME/rebot_hand_teleop}"
REBOTARM_ROS2_DIR="${REBOTARM_ROS2_DIR:-$HOME/rebotarm_ros2}"
MINIFORGE_DIR="${MINIFORGE_DIR:-$HOME/miniforge3}"
CONTROL_PY_DIR="$REBOTARM_ROS2_DIR/third_party/reBotArm_control_py"

# ---------------------------------------------------------------------------
# 1. Conda (miniforge) - only if not already present
# ---------------------------------------------------------------------------
log "Checking for conda"
if command -v conda >/dev/null 2>&1; then
    ok "conda already on PATH: $(command -v conda)"
elif [ -x "$MINIFORGE_DIR/bin/conda" ]; then
    ok "conda already installed at $MINIFORGE_DIR (not on PATH yet - that's fine, this script calls it by full path)"
else
    log "Installing Miniforge3 to $MINIFORGE_DIR"
    tmp_installer="$(mktemp -t miniforge-installer-XXXXXX.sh)"
    trap 'rm -f "$tmp_installer"' EXIT
    curl -fsSL -o "$tmp_installer" \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-${arch}.sh"
    bash "$tmp_installer" -b -p "$MINIFORGE_DIR"
    rm -f "$tmp_installer"
    trap - EXIT
    ok "Miniforge3 installed"
    warn "Run 'conda init bash' (or your shell) yourself afterward if you also want 'conda activate' to work in new terminals - this script doesn't touch your shell rc files."
fi
CONDA_BIN="$(command -v conda || echo "$MINIFORGE_DIR/bin/conda")"
[ -x "$CONDA_BIN" ] || die "conda still not found after install attempt - something went wrong above."

# ---------------------------------------------------------------------------
# 2. The `handteleop` conda env
# ---------------------------------------------------------------------------
log "Checking for the 'handteleop' conda environment"
ENV_PY="$("$CONDA_BIN" run -n handteleop python -c 'print(1)' 2>/dev/null || true)"
if [ "$ENV_PY" = "1" ]; then
    ok "handteleop env already exists"
else
    log "Creating handteleop env (python 3.12 + conda-forge pinocchio) - this downloads a fair amount, be patient"
    "$CONDA_BIN" create -n handteleop -c conda-forge python=3.12 pinocchio -y
    ok "handteleop env created"
fi

log "Installing/updating the pip-only packages into handteleop (mediapipe, onnxruntime, opencv, motorbridge, ...)"
# onnxruntime runs the monocular depth model (depth_estimation.py).
# These are the app's actual runtime deps beyond pinocchio - see
# README.md's Layout table and reBotArm_control_py/pyproject.toml.
# Deliberately NOT the full ROS2/rclpy/MoveIt stack: app.py talks to
# reBotArm_control_py directly and never imports rclpy or launches
# anything through ROS2 - that stack is only needed if you also want to
# run rebotarm_ros2's own ROS2 nodes/MoveIt demos, which this app doesn't.
"$CONDA_BIN" run -n handteleop python -m pip install --quiet \
    mediapipe \
    onnxruntime \
    opencv-contrib-python \
    motorbridge \
    pyyaml \
    matplotlib \
    meshcat
ok "pip packages installed"

# ---------------------------------------------------------------------------
# 2b. GPU hand model: PyTorch (CUDA) + Ultralytics, for WiLoR (wilor_hand/)
# ---------------------------------------------------------------------------
# The default hand tracker is WiLoR, a 3D hand model run on the GPU (stays
# accurate when the palm turns away from the camera; ~60-80 fps on a Jetson
# Thor). Non-fatal: if any of this fails the app falls back to MediaPipe on
# the CPU automatically and says so in its HUD. SKIP_WILOR=1 skips it.
#   - torch: NVIDIA/PyTorch's CUDA 13 wheels (aarch64 SBSA builds run on Thor).
#   - ultralytics: only its model code is used (the YOLO hand detector is
#     rebuilt from it). Installed with --no-deps because its requirements
#     pull in opencv-python, which would shadow opencv-contrib-python's cv2.
if [ "${SKIP_WILOR:-0}" = "1" ]; then
    log "Skipping the GPU hand model (SKIP_WILOR=1) - the app will use MediaPipe"
elif ! command -v nvidia-smi >/dev/null 2>&1; then
    warn "No NVIDIA GPU driver found (nvidia-smi) - skipping the GPU hand model; the app will use MediaPipe."
else
    log "Installing PyTorch (CUDA) + Ultralytics for the WiLoR hand model"
    if "$CONDA_BIN" run -n handteleop python -c "import numpy, torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
        ok "PyTorch with CUDA already installed"
    else
        "$CONDA_BIN" run -n handteleop python -m pip install --quiet torch torchvision \
            --index-url https://download.pytorch.org/whl/cu130 \
            || warn "PyTorch install failed - the app will use MediaPipe."
    fi
    "$CONDA_BIN" run -n handteleop python -m pip install --quiet --no-deps "ultralytics==8.4.218" \
        && "$CONDA_BIN" run -n handteleop python -m pip install --quiet \
            polars requests ultralytics-thop "ultralytics-platform==0.1.121" nvidia-ml-py \
        || warn "Ultralytics install failed - the app will use MediaPipe."
    # numpy first: on Jetson, torch's bundled BLAS breaks a numpy imported after it.
    if "$CONDA_BIN" run -n handteleop python -c "import numpy, torch, ultralytics.nn.tasks; assert torch.cuda.is_available()" >/dev/null 2>&1; then
        ok "PyTorch sees the GPU"
    else
        warn "PyTorch can't use the GPU here - the app will use MediaPipe."
    fi
fi

# ---------------------------------------------------------------------------
# 3. The vendored reBotArm_control_py checkout
# ---------------------------------------------------------------------------
log "Checking for the vendored robot-control library"
if [ -d "$REBOTARM_ROS2_DIR/.git" ]; then
    ok "$REBOTARM_ROS2_DIR already present"
else
    log "Cloning reBotArmController_ROS2 to $REBOTARM_ROS2_DIR"
    # Only third_party/reBotArm_control_py below is actually used by the
    # hand-teleop app - this outer checkout is cloned too (rather than
    # just the inner one) because that's the layout robot_control.py's
    # default path (and this repo's own docs) assume; the ROS2 packages
    # inside src/ are never built (no colcon build here) or needed.
    git clone https://github.com/Seeed-Projects/reBotArmController_ROS2.git "$REBOTARM_ROS2_DIR"
    ok "cloned"
fi

if [ -d "$CONTROL_PY_DIR/.git" ]; then
    ok "$CONTROL_PY_DIR already present"
else
    log "Cloning reBotArm_control_py to $CONTROL_PY_DIR"
    mkdir -p "$REBOTARM_ROS2_DIR/third_party"
    git clone https://github.com/vectorBH6/reBotArm_control_py.git "$CONTROL_PY_DIR"
    ok "cloned"
fi

# ---------------------------------------------------------------------------
# 3b. Point the control library at the RS (CAN) arm on can_arm
# ---------------------------------------------------------------------------
# A fresh clone of reBotArm_control_py is NOT configured for this arm out of
# the box - found on a fresh Thor bring-up, two separate settings both
# needed changing before ENABLE would work:
#   - config/rebotarm.yaml's `hardware_yaml:` selects which hardware config
#     RebotArm() loads (robot_control.py calls RebotArm() with no args, so
#     this is the only thing that decides it). Upstream points it at
#     rebotarm_dm.yaml - the Damiao/USB-serial B601-DM variant - which fails
#     on ENABLE with "new_dm_serial failed: open serial port /dev/ttyACM0".
#     This arm is the B601-RS (RobStride, CAN): rebotarm_rs.yaml.
#   - config/rebotarm_rs.yaml's `channel:` defaults to can0, which on a Thor
#     is usually the onboard (unwired) mttcan controller, not the PEAK
#     adapter - see CAN_SETUP.md. Step 5 below pins the adapter to can_arm.
# Both edits are idempotent (re-running just re-asserts the same values) and
# each is verified afterward, so a future upstream layout change fails loudly
# here instead of silently at ENABLE time.
log "Configuring the control library for the B601-RS on can_arm"
LIB_GLOBAL_CFG="$CONTROL_PY_DIR/config/rebotarm.yaml"
LIB_RS_CFG="$CONTROL_PY_DIR/config/rebotarm_rs.yaml"
[ -f "$LIB_GLOBAL_CFG" ] || die "$LIB_GLOBAL_CFG not found - reBotArm_control_py's config layout has changed upstream; fix this step by hand (see the setup guide, Section 7)."
[ -f "$LIB_RS_CFG" ] || die "$LIB_RS_CFG not found - reBotArm_control_py's config layout has changed upstream; fix this step by hand (see the setup guide, Section 7)."

[ "$(grep -cE '^[[:space:]]*hardware_yaml:' "$LIB_GLOBAL_CFG")" = "1" ] \
    || die "Expected exactly one 'hardware_yaml' line in $LIB_GLOBAL_CFG - edit it by hand to select rebotarm_rs.yaml."
sed -i -E '/^[[:space:]]*hardware_yaml:/s/rebotarm_dm\.yaml/rebotarm_rs.yaml/' "$LIB_GLOBAL_CFG"
grep -E '^[[:space:]]*hardware_yaml:' "$LIB_GLOBAL_CFG" | grep -q 'rebotarm_rs\.yaml' \
    || die "hardware_yaml in $LIB_GLOBAL_CFG still doesn't point at rebotarm_rs.yaml: $(grep 'hardware_yaml' "$LIB_GLOBAL_CFG")"
ok "hardware_yaml -> rebotarm_rs.yaml"

[ "$(grep -cE '^[[:space:]]*channel:' "$LIB_RS_CFG")" = "1" ] \
    || die "Expected exactly one 'channel:' line in $LIB_RS_CFG - edit it by hand to read 'channel: can_arm'."
sed -i -E 's/^([[:space:]]*channel:[[:space:]]*).*/\1can_arm/' "$LIB_RS_CFG"
grep -qE '^[[:space:]]*channel:[[:space:]]*can_arm[[:space:]]*$' "$LIB_RS_CFG" \
    || die "channel in $LIB_RS_CFG isn't can_arm after editing: $(grep 'channel:' "$LIB_RS_CFG")"
ok "channel -> can_arm"

# ---------------------------------------------------------------------------
# 4. The hand-teleop app itself
# ---------------------------------------------------------------------------
log "Checking for the hand-teleop app"
if [ -d "$REBOT_HAND_TELEOP_DIR/.git" ] || [ -f "$REBOT_HAND_TELEOP_DIR/app.py" ]; then
    ok "$REBOT_HAND_TELEOP_DIR already present"
else
    src="${REBOT_HAND_TELEOP_SRC:-}"
    [ -n "$src" ] || die "REBOT_HAND_TELEOP_DIR ($REBOT_HAND_TELEOP_DIR) doesn't exist yet, and REBOT_HAND_TELEOP_SRC isn't set, so there's nowhere to get the app code from. Set REBOT_HAND_TELEOP_SRC to either a git URL (e.g. https://github.com/MicroCenterDemos/thor-rebot-arm-demo.git) or a local path (e.g. a mounted USB drive with a copy of this repo) and re-run. See the setup guide's 'Getting the app code onto a new machine' section."
    if [ -d "$src" ]; then
        log "Copying app code from local path $src"
        cp -r "$src" "$REBOT_HAND_TELEOP_DIR"
    else
        log "Cloning app code from $src"
        git clone "$src" "$REBOT_HAND_TELEOP_DIR"
    fi
    ok "app code in place at $REBOT_HAND_TELEOP_DIR"
fi

# ---------------------------------------------------------------------------
# 4b. Monocular depth model (Depth Anything V2 Small, int8 ONNX, ~27 MB)
# ---------------------------------------------------------------------------
# Not committed to the repo (unlike the small MediaPipe hand model) - fetched
# here, once, so a machine going out to a store doesn't need internet at
# launch time. Non-fatal on purpose: the launcher and the app itself both
# re-try the download, and without the model the app just falls back to
# hand-size-only depth (the on-screen DEPTH box then says it's unavailable).
log "Fetching the monocular depth model"
if (cd "$REBOT_HAND_TELEOP_DIR" && "$CONDA_BIN" run -n handteleop --no-capture-output python depth_estimation.py --download); then
    ok "depth model present"
else
    warn "Couldn't download the depth model (no internet?). Not fatal - re-run this script online, or the app will try again on launch; until then it uses hand size alone for depth."
fi

# ---------------------------------------------------------------------------
# 4c. WiLoR hand model files (~2.6 GB download -> ~1.4 GB on disk)
# ---------------------------------------------------------------------------
# Downloads the WiLoR checkpoint, its YOLO hand detector and MANO hand model
# from Hugging Face and converts them (safely - no unrestricted unpickling)
# into models/wilor/. Not committed to the repo (size + licensing: WiLoR's
# weights are research/non-commercial, MANO has its own license). Non-fatal:
# without them the app uses MediaPipe.
if [ "${SKIP_WILOR:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
    log "Fetching + converting the WiLoR hand model (large download, be patient)"
    if (cd "$REBOT_HAND_TELEOP_DIR" && "$CONDA_BIN" run -n handteleop --no-capture-output python -m wilor_hand.setup_weights); then
        ok "WiLoR model files ready"
    else
        warn "Couldn't set up the WiLoR model files (no internet / no torch?). Not fatal - re-run this script online; until then the app uses MediaPipe."
    fi
fi

# ---------------------------------------------------------------------------
# 5. CAN adapter auto-naming (udev + systemd-networkd)
# ---------------------------------------------------------------------------
if [ "${SKIP_CAN_SETUP:-0}" = "1" ]; then
    log "Skipping CAN setup (SKIP_CAN_SETUP=1)"
else
    log "Installing CAN adapter auto-naming (needs sudo)"
    UDEV_RULE=/etc/udev/rules.d/71-can-arm.rules
    NET_FILE=/etc/systemd/network/70-can-arm.network

    sudo tee "$UDEV_RULE" >/dev/null <<'EOF'
# Pin the PEAK PCAN-USB adapter wired to the reBot arm to a fixed interface
# name, regardless of USB enumeration order or which other CAN controllers
# (onboard mttcan can0/can1/can3/can4) are present/renumbered this boot.
# See ~/rebot_hand_teleop/CAN_SETUP.md for the history of why this matters.
SUBSYSTEM=="net", ACTION=="add", SUBSYSTEMS=="usb", ATTRS{idVendor}=="0c72", ATTRS{idProduct}=="000c", NAME="can_arm"
EOF
    ok "wrote $UDEV_RULE"

    sudo tee "$NET_FILE" >/dev/null <<'EOF'
# Auto-configure and bring up the reBot arm's CAN adapter (renamed to
# can_arm by /etc/udev/rules.d/71-can-arm.rules) at the correct bitrate on
# every boot and every USB replug. Confirmed bitrate for this arm's
# RobStride motors: 1000000 bps (500000 from generic vendor docs is wrong
# for this arm - see CAN_SETUP.md).
[Match]
Name=can_arm

[CAN]
BitRate=1000000
EOF
    ok "wrote $NET_FILE"

    sudo udevadm control --reload-rules
    sudo systemctl restart systemd-networkd || warn "systemd-networkd restart failed/not present - if this machine doesn't use systemd-networkd, see CAN_SETUP.md's manual fallback instead."
    ok "udev rules reloaded, systemd-networkd restarted"
    warn "Unplug and replug the CAN adapter's USB cable (or reboot) now so udev picks it up under the new rule - a rename doesn't take effect on an already-up interface."
fi

# ---------------------------------------------------------------------------
# 5b. Never sleep: no screen blank/dim/lock, no suspend (keep_awake.sh)
# ---------------------------------------------------------------------------
# A store demo sits with nobody touching the keyboard or mouse - hand motion
# in front of the camera isn't input to the OS - so stock Ubuntu would blank
# and lock the screen after 5 min and suspend the Thor soon after. This turns
# that off for good (GNOME settings + masked systemd sleep targets + a logind
# drop-in). Undo with: ./keep_awake.sh --undo
if [ "${SKIP_KEEP_AWAKE:-0}" = "1" ]; then
    log "Skipping keep-awake setup (SKIP_KEEP_AWAKE=1)"
else
    log "Disabling screen blanking, screen lock and suspend (needs sudo)"
    bash "$REBOT_HAND_TELEOP_DIR/keep_awake.sh" \
        || warn "keep_awake.sh reported a problem - check with: $REBOT_HAND_TELEOP_DIR/keep_awake.sh --status"
fi

# ---------------------------------------------------------------------------
# 6. One-click launcher
# ---------------------------------------------------------------------------
log "Writing the launcher script and desktop icon"
LAUNCHER="$REBOT_HAND_TELEOP_DIR/run_hand_teleop.sh"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
# Double-click-friendly launcher: activates the conda env and starts the
# app. Generated by install.sh - safe to regenerate by re-running it.
set -e
cd "$REBOT_HAND_TELEOP_DIR"

# Best-effort pre-flight so a machine that got updated code by copying files
# (instead of re-running install.sh) still picks up the depth-assist
# dependencies. Never blocks launching: with no network, or if anything here
# fails, the app starts anyway and falls back to hand-size-only depth.
if ! "$CONDA_BIN" run -n handteleop python -c "import onnxruntime" >/dev/null 2>&1; then
    echo "[launcher] installing onnxruntime (for depth assist)..."
    "$CONDA_BIN" run -n handteleop python -m pip install --quiet onnxruntime \\
        || echo "[launcher] couldn't install onnxruntime - continuing without depth assist"
fi
if [ ! -s "$REBOT_HAND_TELEOP_DIR/models/depth_anything_v2_small_int8.onnx" ]; then
    "$CONDA_BIN" run -n handteleop --no-capture-output python depth_estimation.py --download \\
        || echo "[launcher] couldn't fetch the depth model - continuing without depth assist"
fi
# The GPU hand model (WiLoR) is a ~2.6 GB download, too big to fetch at
# launch: just say how to get it. The app uses MediaPipe until it's there.
if [ ! -s "$REBOT_HAND_TELEOP_DIR/models/wilor/wilor_fp16.pt" ] && command -v nvidia-smi >/dev/null 2>&1; then
    echo "[launcher] WiLoR hand model not installed - using MediaPipe. To install it, re-run install.sh (or: python -m wilor_hand.setup_weights)."
fi
# Re-assert "never blank/lock/sleep" for this desktop session (no sudo;
# install.sh did the system-wide part). Set KEEP_AWAKE=0 to skip.
if [ "\${KEEP_AWAKE:-1}" = "1" ] && [ -x "$REBOT_HAND_TELEOP_DIR/keep_awake.sh" ]; then
    "$REBOT_HAND_TELEOP_DIR/keep_awake.sh" --user >/dev/null 2>&1 || true
fi

source "$MINIFORGE_DIR/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate handteleop 2>/dev/null || exec "$CONDA_BIN" run -n handteleop --no-capture-output python "$REBOT_HAND_TELEOP_DIR/app.py" "\$@"
exec python app.py "\$@"
EOF
chmod +x "$LAUNCHER"
ok "wrote $LAUNCHER"

DESKTOP_FILE_CONTENT="[Desktop Entry]
Type=Application
Name=reBot Arm Teleop
Comment=Start the hand-tracking teleop app
Exec=$LAUNCHER
Terminal=true
Categories=Utility;"

mkdir -p "$HOME/.local/share/applications"
echo "$DESKTOP_FILE_CONTENT" > "$HOME/.local/share/applications/rebot-arm-teleop.desktop"
chmod +x "$HOME/.local/share/applications/rebot-arm-teleop.desktop"
ok "added to the application menu"

if [ -d "$HOME/Desktop" ]; then
    echo "$DESKTOP_FILE_CONTENT" > "$HOME/Desktop/rebot-arm-teleop.desktop"
    chmod +x "$HOME/Desktop/rebot-arm-teleop.desktop"
    ok "added a Desktop icon (you may need to right-click it once and choose 'Allow Launching' / 'Trust' the first time - normal Linux desktop behavior for a new .desktop file)"
fi

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
log "Software setup complete"
cat <<EOF

Next steps (see the full setup guide for details/pictures):
  0. If the PEAK PCAN-USB driver isn't built/installed yet ('lsmod | grep pcan'
     shows nothing), do that now - setup guide, Section 7.
     To use 'conda activate' in a normal terminal, run once and reopen it:
       $CONDA_BIN init bash
  1. Physically set up the arm and power supply, and plug the CAN-USB
     adapter and a webcam into this machine, if you haven't already.
  2. If you just installed the CAN rules for the first time (step 5
     above), unplug/replug the adapter's USB cable now.
  3. Verify the arm responds:
       $CONDA_BIN run -n handteleop motorbridge-cli scan --vendor robstride --transport socketcan --channel can_arm --start-id 1 --end-id 8
     Expect "scan done: 7 motor(s) found". If not, see CAN_SETUP.md.
  4. Launch the app: double-click the "reBot Arm Teleop" desktop icon, or run
       $LAUNCHER
     The depth-assist model loads in the background at startup; the DEPTH box
     (top right, left of the save icon) toggles the colorized depth map.
     The HUD's "model:" shows the hand tracker in use (wilor = GPU 3D hand
     model, mediapipe = CPU fallback); the app takes ~10 s to load WiLoR.
  5. The screen no longer blanks/locks and the machine never suspends (step 5b);
     check with  $REBOT_HAND_TELEOP_DIR/keep_awake.sh --status  (masked sleep
     targets fully apply after a reboot).
EOF
