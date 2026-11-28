#!/bin/bash
# 실제 한글 IME(ibus-hangul)를 켠 채로 실제 VSCode 하네스를 돌린다 — xvfb-run 안에서 부른다.
#   xvfb-run -a -s "-screen 0 1600x1000x24" bash tools/harness/run_ime.sh --playwright <dir> --code <path> --only V14 --keep <dir>
# 필요한 것(Ubuntu): ibus ibus-hangul dbus-x11 xdotool. 키 입력은 xdotool이 X 서버에 실제 키 이벤트로 넣는다 —
# Playwright의 키 입력은 OS 입력기를 거치지 않아 조합(composition)을 만들지 못한다.
set -e
export GTK_IM_MODULE=ibus XMODIFIERS=@im=ibus QT_IM_MODULE=ibus
cd "$(dirname "$0")/../.."
exec dbus-run-session -- bash -c '
  gsettings set org.freedesktop.ibus.engine.hangul initial-input-mode "hangul" 2>/dev/null || true
  ibus-daemon -drx >/dev/null 2>&1
  for i in $(seq 1 40); do ibus engine >/dev/null 2>&1 && break; sleep 0.5; done
  ibus engine hangul
  echo "IME: $(ibus engine)"
  python3 tools/harness/vscode_multi_tab_e2e.py "$@"
' bash "$@"
