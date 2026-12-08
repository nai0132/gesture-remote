"""
노트북(발표용 PC)에서 실행: 라즈베리파이가 보낸 제스처 이벤트를 받아 키 입력으로 바꾼다.
→ 라즈베리파이는 인식만, 노트북은 PowerPoint 등 실제 조작 (Edge 기기 + PC 연동 구조)

    pip install pyautogui
    python pc_receiver.py --port 5005
    (라즈베리파이: gesture_remote.py --action udp --pc <노트북IP>:5005)

노트북 IP 확인: Windows 는 ipconfig, Mac 은 ipconfig getifaddr en0
Windows 방화벽이 묻으면 '허용'을 눌러야 한다.
"""
import argparse
import json
import socket
import time

import pyautogui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--dry-run", action="store_true", help="키 입력 없이 수신만 확인")
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.port))
    print(f"UDP {args.port} 대기 중... (Ctrl+C 종료)")

    while True:
        data, addr = sock.recvfrom(1024)
        event = json.loads(data.decode("utf-8"))
        print(f"[{time.strftime('%H:%M:%S')}] from {addr[0]}: {event}")
        if not args.dry_run:
            pyautogui.press(event["key"])


if __name__ == "__main__":
    main()
