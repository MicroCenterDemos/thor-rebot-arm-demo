#!/usr/bin/env bash
# keep_awake.sh - stop the demo machine from ever sleeping, locking or
# blanking its monitor when nobody touches the keyboard/mouse (a hand waving
# at the camera isn't "user input" to the OS, so by default Ubuntu would dim,
# blank and lock the screen after 5 min and suspend the Thor after ~15-20).
#
#   ./keep_awake.sh            apply everything (asks for sudo for part 2)
#   ./keep_awake.sh --user     only part 1 (no sudo; the launcher runs this)
#   ./keep_awake.sh --status   show the current settings, change nothing
#   ./keep_awake.sh --undo     restore Ubuntu's defaults
#
# install.sh runs this (skip with SKIP_KEEP_AWAKE=1). Safe to re-run.
#
# Part 1 (per user, no sudo, persistent): GNOME settings - screen never
#   blanks/dims/locks, no automatic suspend - plus X11 screensaver/DPMS off
#   for the current session.
# Part 2 (system-wide, sudo, persistent): systemd's sleep/suspend/hibernate
#   targets are masked so nothing (GNOME, the login screen, logind's
#   IdleAction, a stray power-button menu click) can suspend the machine,
#   and logind is told to ignore idleness.
set -uo pipefail

MODE="${1:-all}"
ok()   { printf '  \033[1;32m✓\033[0m %s\n' "$1"; }
warn() { printf '  \033[1;33m!\033[0m %s\n' "$1"; }

LOGIND_DROPIN=/etc/systemd/logind.conf.d/90-rebot-demo-keep-awake.conf
SLEEP_TARGETS="sleep.target suspend.target hibernate.target hybrid-sleep.target suspend-then-hibernate.target"

# key  awake-value  ubuntu-default
GSETTINGS=(
    "org.gnome.desktop.session idle-delay uint32:0 uint32:300"
    "org.gnome.desktop.screensaver lock-enabled false true"
    "org.gnome.desktop.screensaver idle-activation-enabled false true"
    "org.gnome.desktop.screensaver ubuntu-lock-on-suspend false true"
    "org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 'nothing' 'suspend'"
    "org.gnome.settings-daemon.plugins.power sleep-inactive-battery-type 'nothing' 'suspend'"
    "org.gnome.settings-daemon.plugins.power idle-dim false true"
)

have_gsettings() {
    command -v gsettings >/dev/null 2>&1 && [ -n "${DBUS_SESSION_BUS_ADDRESS:-}${DISPLAY:-}" ]
}

user_part() {   # $1 = awake|default
    if have_gsettings; then
        for line in "${GSETTINGS[@]}"; do
            read -r schema key awake dflt <<<"$line"
            val="$awake"; [ "$1" = default ] && val="$dflt"
            val="${val#uint32:}"
            # A schema/key missing on this desktop version is just skipped.
            gsettings writable "$schema" "$key" >/dev/null 2>&1 \
                && gsettings set "$schema" "$key" "$val" 2>/dev/null
        done
        ok "GNOME: screen blank/dim/lock and auto-suspend $([ "$1" = awake ] && echo disabled || echo restored to defaults)"
    else
        warn "No desktop session here (gsettings/DBus unavailable) - run this from a terminal on the Thor's own desktop to set the screen/lock settings."
    fi
    if command -v xset >/dev/null 2>&1 && [ -n "${DISPLAY:-}" ]; then
        if [ "$1" = awake ]; then
            xset s off s noblank -dpms 2>/dev/null && ok "X11: screensaver and monitor power-saving (DPMS) off"
        else
            xset s default +dpms 2>/dev/null && ok "X11: screensaver/DPMS restored"
        fi
    fi
}

system_part() {   # $1 = awake|default
    if [ "$1" = awake ]; then
        # shellcheck disable=SC2086
        sudo systemctl mask $SLEEP_TARGETS >/dev/null 2>&1 \
            && ok "systemd: sleep/suspend/hibernate disabled (targets masked)" \
            || warn "couldn't mask the systemd sleep targets"
        sudo mkdir -p "$(dirname "$LOGIND_DROPIN")"
        sudo tee "$LOGIND_DROPIN" >/dev/null <<'EOF'
# Written by rebot_hand_teleop/keep_awake.sh: the demo must never go idle,
# sleep or suspend. Remove this file (or run keep_awake.sh --undo) to revert.
[Login]
IdleAction=ignore
HandleSuspendKey=ignore
HandleHibernateKey=ignore
HandleLidSwitch=ignore
HandleLidSwitchExternalPower=ignore
EOF
        ok "logind: idle/suspend-key actions set to ignore ($LOGIND_DROPIN)"
    else
        # shellcheck disable=SC2086
        sudo systemctl unmask $SLEEP_TARGETS >/dev/null 2>&1 && ok "systemd: sleep targets unmasked"
        sudo rm -f "$LOGIND_DROPIN" && ok "logind: removed $LOGIND_DROPIN"
    fi
    # Picked up at the next boot/login; restarting logind now would end the
    # desktop session, so don't.
}

status() {
    echo "GNOME:"
    if have_gsettings; then
        for line in "${GSETTINGS[@]}"; do
            read -r schema key _ <<<"$line"
            printf '  %-55s %s\n' "$schema $key" "$(gsettings get "$schema" "$key" 2>/dev/null || echo n/a)"
        done
    else
        echo "  (no desktop session)"
    fi
    echo "X11:"
    if command -v xset >/dev/null 2>&1 && [ -n "${DISPLAY:-}" ]; then
        xset q 2>/dev/null | grep -E 'timeout:|DPMS is' | sed 's/^ */  /'
    else
        echo "  (no X display)"
    fi
    echo "systemd sleep targets:"
    for t in $SLEEP_TARGETS; do
        printf '  %-32s %s\n' "$t" "$(systemctl is-enabled "$t" 2>/dev/null || true)"
    done
    echo "logind drop-in: $([ -f "$LOGIND_DROPIN" ] && echo present || echo absent)"
}

case "$MODE" in
    all)      user_part awake;   system_part awake ;;
    --user)   user_part awake ;;
    --undo)   user_part default; system_part default ;;
    --status) status ;;
    *) echo "usage: $0 [--user|--status|--undo]" >&2; exit 2 ;;
esac
