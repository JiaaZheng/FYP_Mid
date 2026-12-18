"""Maintain the USB transport to the paired PICO. No user interface on the headset."""
import os
import subprocess
import time

ADB = '/home/ROBOT_USER/FYP/tools/platform-tools/adb'


def main():
    serial = os.environ['PICO_SERIAL']
    command = [ADB, '-s', serial, 'reverse']
    last = None
    while True:
        try:
            result = subprocess.run(command+['--list'], check=True, capture_output=True, text=True, timeout=4)
            if not any(line.split()[-2:]==['tcp:63901','tcp:63901'] for line in result.stdout.splitlines()):
                subprocess.run(command+['tcp:63901','tcp:63901'], check=True, capture_output=True, timeout=4)
            state = 'PICO USB 转发已就绪'
        except (OSError, subprocess.SubprocessError):
            state = '等待 PICO USB 连接和调试授权'
        if state != last:
            print(state, flush=True)
            last = state
        time.sleep(1)


if __name__=='__main__':
    main()
