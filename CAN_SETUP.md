# CAN Bus Setup

## Startup checklist (every boot, before `python app.py`)

As of 2026-08-19 this is automatic - see "Automatic setup" below. The
adapter is pinned by udev to the fixed name `can_arm` and brought up at
1,000,000 bps by systemd-networkd on every boot/replug, and
`rebotarm_rs.yaml` points at `can_arm`. You should just be able to run:

```bash
conda activate handteleop
cd ~/rebot_hand_teleop
python app.py
```

If that fails, fall back to the manual checklist to isolate the problem:

```bash
# 1. Confirm which interface is the real PCAN-USB adapter right now - it is
#    NOT guaranteed to be the same name every boot if the automatic setup
#    below isn't installed/working. See "USB CAN interface renumbering"
#    below for why.
ip -details link show type can
```
Look through the output for the interface whose details include
`parentbus usb` - that's the real PEAK PCAN-USB adapter, wired to the arm.
One reporting `parentbus platform ... mttcan` is the Thor's own onboard CAN
controller, which is NOT wired to anything - ignore it even if it's UP.
With the automatic setup installed, this interface should already be named
`can_arm` and already be UP at the right bitrate - if it's showing up as
`can0`/`can2`/etc instead, the udev rule isn't installed or didn't fire
(see "Automatic setup").

```bash
# 2. Bring the real adapter up at 1,000,000 bps - confirmed correct for this
#    arm's RobStride motors. (500000 looks plausible from generic vendor
#    docs, but is WRONG for this specific arm - see below.)
sudo ip link set can0 up type can bitrate 1000000   # substitute the name from step 1

# 3. Verify all 7 joints respond (6 arm joints + gripper).
conda activate handteleop
motorbridge-cli scan --vendor robstride --transport socketcan --channel can0 --start-id 1 --end-id 8
```
Expect `scan done: 7 motor(s) found`. If you get 0, work through
"What can go wrong" below before touching the app.

```bash
# 4. If the interface name from step 1 isn't can_arm, either fix the
#    automatic setup (preferred) or temporarily update
#    third_party/reBotArm_control_py/config/rebotarm_rs.yaml's `channel:`
#    line to match (see "Keeping the app in sync" below). Then:
cd ~/rebot_hand_teleop
python app.py
```

## What can go wrong: "no motors respond"

This is the hard case, because everything *looks* clean at the software
level: the interface shows `UP`, `ip -details link show` reports
`ERROR-ACTIVE` with zero bus errors, the bitrate is whatever you set it
to - and yet a scan finds nothing, and even a raw `cansend`/`candump` test
shows zero traffic on the wire, not even our own outgoing frames. On
2026-08-17, three distinct, unrelated causes produced exactly this
symptom on this setup, one after another. Check all three before assuming
it's hardware failure:

### 1. Wrong bitrate
The generic vendor docs' example table says RobStride motors run at
500000 bps. **This specific arm's motors are actually configured for
1000000 bps.** At the wrong bitrate you get clean-looking silence, not an
obvious error - neither side can decode the other's bit timing, so nothing
completes, but nothing reports a CAN protocol error either.

Fix: `sudo ip link set <if> down && sudo ip link set <if> up type can bitrate 1000000`

### 2. Adapter stuck in DFU/bootloader mode
This particular PCAN-USB-compatible adapter is built on an STM32 with a USB
DFU bootloader. It has a physical 3-way switch labeled **BOOT / 0R / 120R**.
With the switch on `BOOT`, the board boots straight into its firmware
bootloader instead of running as a CAN adapter - it won't create a `canX`
interface at all. It's easy to miss because the device still shows up in
`lsusb`, just as a generic `0483:df11 STMicroelectronics STM Device in DFU
Mode` instead of `0c72:000c PEAK System PCAN-USB`.

Diagnose: `lsusb | grep -i 'peak\|0483:df11'` - if you see the DFU/STM
line instead of the PEAK line, this is it.

Fix: move the switch to **120R** (see next section for why, not `0R`),
then unplug/replug the adapter's USB cable so it boots fresh.

### 3. Wrong interface entirely (USB CAN renumbering)
See "USB CAN interface renumbering" below - `can4` used to be correct and
silently became a different, unwired piece of hardware.

Diagnose: `ip -details link show <if>` and check `parentdev` - `mttcan`
means onboard/unwired, a USB path (e.g. `1-4.1:1.0`) means the real
adapter.

### The 0R/120R choice
CAN bus wiring needs exactly 120 ohm termination at *each* physical end of
the bus, and none in between. The arm's internal motor daisy-chain
terminates its own far end; the adapter sits at the *other* end (right at
the host), so it should normally be the one providing termination -
**120R**. If motors still don't respond with 120R selected and everything
else above checks out, try 0R as the one other real option.

### Full diagnostic sequence, if you're starting from scratch
```bash
lsusb                                            # is the adapter even present, and in which mode?
ip -details link show type can                   # onboard vs USB adapter, current bitrate, error state
motorbridge-cli scan --vendor robstride --transport socketcan --channel <if> --start-id 1 --end-id 8
cansend <if> 123#DEADBEEF                        # raw send, no app/library involved - isolates a driver/hw issue from an app bug
candump <if>                                     # passively listen; should at least see your own cansend above (interfaces are usually ECHO-enabled)
```

## USB CAN interface renumbering (why `can4` became wrong)

Linux assigns `canX` names to USB CAN adapters in enumeration order, which
is not guaranteed stable across reboots or replugs - especially with
*multiple* CAN-capable devices present (this Thor has its own onboard
`mttcan` controller in addition to the USB adapter). On 2026-08-11, `can4`
happened to be the real PCAN-USB adapter. By 2026-08-17, after several
reboots/replugs during unrelated debugging, `can4` had become the Thor's
own onboard (unwired) controller, and the real adapter had shifted to
`can0`. Nothing about the arm or the adapter changed - only the name Linux
assigned to it.

**Without the automatic setup below, always confirm with
`ip -details link show type can` (checking `parentdev`) rather than
assuming a name still refers to the same hardware, especially after any
reboot or USB replug.**

## Automatic setup (installed 2026-08-19)

This adapter has no USB serial string (`lsusb`/`udevadm` show
`idVendor=0c72 idProduct=000c`, product `XCAN-USB`, no serial), but it's
the only device with that vendor/product ID on this box, so matching on
those IDs is sufficient and reliable.

Two files make this automatic:

**`/etc/udev/rules.d/71-can-arm.rules`** - renames whichever `canX` the
kernel assigns the real adapter to a fixed name, `can_arm`, on every USB
add event:
```
SUBSYSTEM=="net", ACTION=="add", SUBSYSTEMS=="usb", ATTRS{idVendor}=="0c72", ATTRS{idProduct}=="000c", NAME="can_arm"
```

**`/etc/systemd/network/70-can-arm.network`** - systemd-networkd is
already active/enabled on this box (confirmed via `systemctl is-active
systemd-networkd`) and auto-manages any interface a `.network` file
matches, so this brings `can_arm` up at the correct bitrate on every boot
and every replug, no manual `ip link set` ever needed:
```
[Match]
Name=can_arm

[CAN]
BitRate=1000000
```

NetworkManager is also active on this box but leaves all `can*` devices
`unmanaged` by default (confirmed via `nmcli device status`), so there's
no conflict between the two.

After installing/changing either file: `sudo udevadm control
--reload-rules && sudo systemctl restart systemd-networkd`, then unplug
and replug the adapter's USB cable (or reboot) so udev reprocesses the add
event under the new rule - a live rename of an already-up interface
generally won't take effect without a fresh add event.

If `can_arm` isn't showing up after a replug/reboot, check
`udevadm control --reload-rules` actually ran, and check `journalctl -u
systemd-networkd` for `.network` parse errors.

## Keeping the app in sync

`robot_control.py` connects via whatever `channel:` is set in
`third_party/reBotArm_control_py/config/rebotarm_rs.yaml` (the vendored
control library's config, not this project's own files). With the
automatic setup above installed, this should always be `channel: can_arm`
and never need touching again. If you ever bypass the automatic setup
(e.g. temporarily pointing at a raw `can0`/`can2`/etc for debugging) and
forget to change it back, `app.py` will fail to connect with
`clear_error failed: control ack timeout` followed by a cascade of
`socketcan write failed: No buffer space available (os error 105)`, which
looks alarming but is just this same "pointed at the wrong/unwired
interface" problem surfacing through the app instead of a raw CAN test.
