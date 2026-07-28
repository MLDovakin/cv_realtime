#!/bin/bash
# Запуск стрима, переживающий закрытие ssh. Без setsid процесс умирает вместе
# с сессией, и в логе остаются строки от прошлого запуска - легко принять за живой.
cd "$HOME/cv_realtime"
pkill -f run_realtime.py 2>/dev/null; sleep 2
: > /tmp/cvrt.log
setsid python3 run_realtime.py --cams d435i >> /tmp/cvrt.log 2>&1 < /dev/null &
disown
