#!/usr/bin/env bash
# One-time setup for the phone remote (demo/remote.py). Run ON THE PI, from the repo root:
#   bash demo/install_remote.sh              install + start it now + start it at every boot
#   bash demo/install_remote.sh --uninstall  remove all of it
# Asks for your Pi password once (sudo). Safe to run again after a git pull.
#
# What it adds:
#   /etc/systemd/system/picar-remote.service   runs remote.py as YOU (not root) at boot
#   /usr/local/sbin/picar-setclock             sets the clock from the phone (digits only)
#   /etc/sudoers.d/picar-remote                lets the remote run ONLY: picar-setclock, reboot,
#                                              poweroff, without a password. Nothing else.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ME="$(id -un)"
PY="$(command -v python3)"
UNIT=/etc/systemd/system/picar-remote.service
CLOCK=/usr/local/sbin/picar-setclock
RULES=/etc/sudoers.d/picar-remote

if [ "$ME" = "root" ]; then
  echo "Run this as your normal user (no sudo in front). It asks for sudo itself." >&2
  exit 1
fi

sudo -v

if [ "${1:-}" = "--uninstall" ]; then
  sudo systemctl disable --now picar-remote 2>/dev/null || true
  sudo rm -f "$UNIT" "$CLOCK" "$RULES"
  sudo systemctl daemon-reload
  echo "Removed the phone remote."
  exit 0
fi

for f in /usr/sbin/reboot /usr/sbin/poweroff /usr/bin/date; do
  [ -e "$f" ] || { echo "Missing $f: send Claude this message before going on." >&2; exit 1; }
done

# 1. Clock helper: only accepts a number of seconds, so sudo can't be used for anything else.
sudo tee "$CLOCK" > /dev/null <<'EOF'
#!/bin/sh
case "$1" in ''|*[!0-9]*) echo "usage: picar-setclock EPOCH_SECONDS" >&2; exit 2;; esac
exec /usr/bin/date -u -s "@$1"
EOF
sudo chown root:root "$CLOCK"
sudo chmod 755 "$CLOCK"

# 2. Narrow sudo rule (checked with visudo before it goes live; a broken file would lock sudo).
TMP="$(mktemp)"
cat > "$TMP" <<EOF
# picar-remote (demo/install_remote.sh): the phone remote may run these as root, nothing else.
$ME ALL=(root) NOPASSWD: $CLOCK, /usr/sbin/reboot "", /usr/sbin/poweroff ""
EOF
sudo visudo -cf "$TMP" > /dev/null
sudo install -o root -g root -m 440 "$TMP" "$RULES"
rm -f "$TMP"

# 3. Service: KillMode=mixed sends the stop signal to remote.py only, so it can Ctrl+C the
#    running script (motors off) before systemd kills anything.
sudo tee "$UNIT" > /dev/null <<EOF
[Unit]
Description=PiCar-X phone remote (demo/remote.py)
After=network.target

[Service]
User=$ME
WorkingDirectory=$REPO
ExecStart=$PY $REPO/demo/remote.py
Restart=on-failure
RestartSec=3
KillMode=mixed
TimeoutStopSec=15

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable picar-remote > /dev/null 2>&1
sudo systemctl restart picar-remote
sleep 2

if systemctl is-active --quiet picar-remote; then
  echo "Phone remote is running, and will start at every boot."
  echo "  car's Wi-Fi (picar-demo): http://10.42.0.1:8080"
  echo "  phone hotspot:            http://picarx.local:8080  or  http://$(hostname -I | awk '{print $1}'):8080"
else
  echo "Didn't start. Send Claude the output of:  journalctl -u picar-remote -n 30 --no-pager" >&2
  exit 1
fi
