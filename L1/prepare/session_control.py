"""Explicit recovery of an abandoned hold, and supported release.

These operations never enable motors or change the held position target.
The controller's existing ramp, timeout and physical guards remain in force.
"""
import time

from driver import EFFORT


class SessionControl:
    def _reclaim_owner(self, data, client, seq):
        if not self.armed or not self.driver or not self.owner:
            raise ValueError('没有需要恢复的通电保持，请连接反馈后接管')
        if self.owner == client:
            raise ValueError('本页已经持有控制权')
        if time.monotonic() - self.last_client < 2.:
            raise ValueError('原控制页面仍在线，请先回到原页操作，或关闭原页后等待 2 秒')
        if data.get('workspace_clear') is not True:
            raise ValueError('请先确认工作区域与现场急停条件')
        self._fresh_stationary()
        self.pause()
        self.owner = client
        self.sequences[client] = seq
        self.last_client = time.monotonic()
        self.phase = 'fault_holding' if self.fault else 'holding'
        self.note = '已恢复本页控制；保持原目标，未使能或恢复动作。仍在支撑，尚未释放'

    def _release_supported(self, data):
        if self.phase == 'releasing':
            raise ValueError('正在撤力，请保持可靠支撑并等待完成')
        if data.get('support_confirmed') is not True:
            raise ValueError('请先确认整条手臂已可靠托住、失能后不会跌落，且有人可按急停')
        self._fresh_stationary()
        if max(abs(q) for q in self.feedback['q']) > .12:
            raise ValueError('当前仅支持接近自然下垂姿态的撤力；请保持支撑并检查姿态')
        if any(abs(t) > .9 * limit for t, limit in zip(self.feedback['torque'], EFFORT)):
            raise ValueError('力矩仍然异常，请保持支撑并检查')
        if max(abs(q - c) for q, c in zip(self.feedback['q'], self.command)) > .025:
            raise ValueError('当前目标跟踪偏差过大，请保持支撑并检查')
        # Keep fault_details as the historical first-fault evidence. A new fault
        # during the ramp will latch a new snapshot and retain motor support.
        self.pause()
        self.fault = None
        self.phase = 'releasing'
        self.release_started = time.monotonic()
        self.note = '已确认可靠托住；保持原目标，3 秒撤力后失能并释放控制权'
