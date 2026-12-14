"""프레임 단위 예측을 '확정 판정'으로 바꾸는 후처리 (외부 라이브러리 없음 → 단독 테스트 가능)."""
import time
from collections import deque


class Stabilizer:
    """
    - n_frames 프레임 연속으로 같은 제스처
    - 각 프레임 confidence >= threshold
    - 마지막 동작 후 cooldown 초 경과
    세 조건을 모두 만족할 때만 동작을 확정한다.
    ignore 에 속한 대기 제스처(palm, none)는 확정되어도 동작/쿨다운을 만들지 않는다.
    cooldown <= 0 이면 '제스처가 바뀔 때마다' 확정한다 (안정화 끔 비교 실험용).
    rearm=True 이면 같은 제스처를 계속 들고 있어도 한 번만 동작한다.
    다시 동작시키려면 다른 제스처(손 없음/손바닥 포함)로 바뀌었다가 돌아와야 한다 (PPT 여러 장 넘어감 방지).
    """

    def __init__(self, n_frames=8, threshold=0.75, cooldown=1.5, ignore=(), clock=time.time, rearm=False):
        self.rearm = rearm
        self.ignore = set(ignore)
        self.hist = deque(maxlen=max(n_frames, 1))
        self.threshold = threshold
        self.cooldown = cooldown
        self.clock = clock          # 테스트에서 가짜 시계를 넣기 위함
        self.last_fire = float("-inf")
        self.last_label = None

    def update(self, label, conf):
        self.hist.append(label if conf >= self.threshold else None)
        full = len(self.hist) == self.hist.maxlen
        same = full and len(set(self.hist)) == 1 and self.hist[0] is not None
        if not same:
            return None
        if label in self.ignore:
            self.last_label = label
            return None
        if self.rearm and label == self.last_label:
            return None
        now = self.clock()
        if self.cooldown <= 0:
            if label == self.last_label:
                return None
        elif now - self.last_fire <= self.cooldown:
            return None
        self.last_fire, self.last_label = now, label
        if self.cooldown > 0:
            self.hist.clear()
        return label
