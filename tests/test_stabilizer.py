"""
안정화 로직 단위 테스트 (카메라/모델 불필요).

    cd gesture-remote
    python tests/test_stabilizer.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from stabilizer import Stabilizer  # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def feed(stab, seq, clock=None, dt=1 / 15):
    """(label, conf) 시퀀스를 15FPS 로 넣고 확정된 결과 목록을 반환."""
    fired = []
    for label, conf in seq:
        if clock:
            clock.t += dt
        r = stab.update(label, conf)
        if r:
            fired.append(r)
    return fired


def test_needs_n_consecutive_frames():
    s = Stabilizer(n_frames=8, threshold=0.75, cooldown=1.5)
    assert feed(s, [("point", 0.9)] * 7) == []
    assert feed(s, [("point", 0.9)]) == ["point"]


def test_low_confidence_blocks():
    s = Stabilizer(n_frames=3, threshold=0.75, cooldown=1.5)
    assert feed(s, [("point", 0.9), ("point", 0.5), ("point", 0.9)]) == []


def test_flicker_blocks():
    s = Stabilizer(n_frames=3, threshold=0.75, cooldown=1.5)
    assert feed(s, [("point", 0.9), ("fist", 0.9), ("point", 0.9)]) == []


def test_cooldown():
    c = FakeClock()
    s = Stabilizer(n_frames=3, threshold=0.75, cooldown=1.5, clock=c)
    # 1초 동안 계속 point → 쿨다운 때문에 1번만
    assert feed(s, [("point", 0.9)] * 15, c) == ["point"]
    # 추가로 1초 더 → 쿨다운(1.5초) 지난 뒤 1번 더
    assert feed(s, [("point", 0.9)] * 15, c) == ["point"]


def test_ignore_labels_do_not_fire_or_consume_cooldown():
    c = FakeClock()
    s = Stabilizer(n_frames=3, threshold=0.75, cooldown=1.5, ignore=["palm", "none"], clock=c)
    assert feed(s, [("palm", 0.95)] * 10, c) == []
    assert feed(s, [("point", 0.9)] * 3, c) == ["point"]


def test_rearm_holding_fires_once_until_gesture_changes():
    c = FakeClock()
    s = Stabilizer(n_frames=3, threshold=0.75, cooldown=1.5, ignore=["palm", "none"], clock=c, rearm=True)
    # 3초 동안 계속 point → 쿨다운이 지나도 1번만 (PPT 한 장만 넘어감)
    assert feed(s, [("point", 0.9)] * 45, c) == ["point"]
    # 손을 내렸다가(none) 다시 point → 다시 1번
    assert feed(s, [("none", 0.9)] * 3 + [("point", 0.9)] * 30, c) == ["point"]


def test_no_stabilization_mode_fires_on_every_change():
    s = Stabilizer(n_frames=1, threshold=0.0, cooldown=0)
    seq = [("point", 0.4), ("point", 0.5), ("fist", 0.3), ("point", 0.6)]
    assert feed(s, seq) == ["point", "fist", "point"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)}개 테스트 통과")
