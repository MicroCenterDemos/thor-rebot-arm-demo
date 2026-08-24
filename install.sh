#!/usr/bin/env bash
# install.sh - one-shot machine setup for the reBot Arm hand-teleop app.
#
# This is a *technician* script, meant to be run once by whoever is
# preparing a machine before it goes out to a store - not something a
# store employee should ever need to run themselves. It does not touch
# the arm's own physical assembly/power (see the setup guide for that);
# it only prepares the Linux host: the Python environment, the vendored
# robot-control library, the CAN adapter's auto-naming, and a one-click
# desktop launcher for day-to-day use.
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
#                           this repo has no public git remote as of this
#                           writing, so there's no safe default to guess.
#                           See the setup guide's "Getting the app code
#                           onto a new machine" section for options.
#   REBOT_HAND_TELEOP_DIR   Where the app ends up. Default: ~/rebot_hand_teleop
#   REBOTARM_ROS2_DIR       Where the vendored control-library checkout
#                           goes. Default: ~/rebotarm_ros2
#   MINIFORGE_DIR           Where to install conda, if not already
#                           installed. Default: ~/miniforge3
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

log "Installing/updating the pip-only packages into handteleop (mediapipe, opencv, motorbridge, ...)"
# These are the app's actual runtime deps beyond pinocchio - see
# README.md's Layout table and reBotArm_control_py/pyproject.toml.
# Deliberately NOT the full ROS2/rclpy/MoveIt stack: app.py talks to
# reBotArm_control_py directly and never imports rclpy or launches
# anything through ROS2 - that stack is only needed if you also want to
# run rebotarm_ros2's own ROS2 nodes/MoveIt demos, which this app doesn't.
"$CONDA_BIN" run -n handteleop python -m pip install --quiet \
    mediapipe \
    opencv-contrib-python \
    motorbridge \
    pyyaml \
    matplotlib \
    meshcat
ok "pip packages installed"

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
# 4. The hand-teleop app itself
# ---------------------------------------------------------------------------
log "Checking for the hand-teleop app"
if [ -d "$REBOT_HAND_TELEOP_DIR/.git" ] || [ -f "$REBOT_HAND_TELEOP_DIR/app.py" ]; then
    ok "$REBOT_HAND_TELEOP_DIR already present"
else
    src="${REBOT_HAND_TELEOP_SRC:-}"
    [ -n "$src" ] || die "REBOT_HAND_TELEOP_DIR ($REBOT_HAND_TELEOP_DIR) doesn't exist yet, and REBOT_HAND_TELEOP_SRC isn't set, so there's nowhere to get the app code from. Set REBOT_HAND_TELEOP_SRC to either a git URL (e.g. your team's private remote) or a local path (e.g. a mounted USB drive with a copy of this repo) and re-run. See the setup guide's 'Getting the app code onto a new machine' section."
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
# 6. One-click launcher
# ---------------------------------------------------------------------------
log "Writing the launcher script and desktop icon"
LAUNCHER="$REBOT_HAND_TELEOP_DIR/run_hand_teleop.sh"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
# Double-click-friendly launcher: activates the conda env and starts the
# app. Generated by install.sh - safe to regenerate by re-running it.
set -e
source "$MINIFORGE_DIR/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate handteleop 2>/dev/null || exec "$CONDA_BIN" run -n handteleop --no-capture-output python "$REBOT_HAND_TELEOP_DIR/app.py" "\$@"
cd "$REBOT_HAND_TELEOP_DIR"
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
  1. Physically set up the arm and power supply, and plug the CAN-USB
     adapter and a webcam into this machine, if you haven't already.
  2. If you just installed the CAN rules for the first time (step 5
     above), unplug/replug the adapter's USB cable now.
  3. Verify the arm responds:
       $CONDA_BIN run -n handteleop motorbridge-cli scan --vendor robstride --transport socketcan --channel can_arm --start-id 1 --end-id 8
     Expect "scan done: 7 motor(s) found". If not, see CAN_SETUP.md.
  4. Launch the app: double-click the "reBot Arm Teleop" desktop icon, or run
       $LAUNCHER
EOF
