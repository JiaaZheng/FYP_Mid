"""Joint and trigger inputs of the L1 factory ROS hardware node."""
import math

from hardware import TRAVEL
from paired_pose import SIDES

JOINTS = '/dual_xarm/joints'
GRIP = '/dual_xarm/gripperpos'


def factory_messages(targets):
    if set(targets) != set(SIDES):
        raise ValueError('厂商节点需要完整的左右臂目标')
    qpos, triggers = [], []
    for side in SIDES:
        row = targets[side]
        if len(row) != 8 or not all(map(math.isfinite, row)):
            raise ValueError(side+' 目标格式错误')
        finger = row[7]
        if not 0 <= finger <= TRAVEL:
            raise ValueError(side+' 夹爪目标超出行程')
        # The installed callback slices qpos[0:7] and qpos[9:16].
        # Factory MuJoCo coordinates count from open; the dataset uses opening.
        closure = TRAVEL - finger
        qpos.extend((*row[:7], closure, closure))
        triggers.append(1.-finger/TRAVEL)
    return qpos, triggers


class VendorTopics:
    def __init__(self, node, snapshot):
        from std_msgs.msg import Float64MultiArray
        self.node, self.snapshot = node, snapshot
        self.message_type = Float64MultiArray
        if any(node.count_publishers(topic) for topic in (JOINTS, GRIP)):
            raise RuntimeError('已有厂商遥操节点发布目标')
        self.joints = node.create_publisher(Float64MultiArray, JOINTS, 1)
        try:
            self.grip = node.create_publisher(Float64MultiArray, GRIP, 1)
        except Exception:
            node.destroy_publisher(self.joints)
            raise

    def check_publisher(self, topic, pub):
        sinks = self.node.get_subscriptions_info_by_topic(topic)
        if (self.node.count_publishers(topic) != 1 or not pub.get_subscription_count()
                or not any(s.node_name == 'dual_arm_controller' for s in sinks)):
            raise RuntimeError('厂商控制话题的发布者或订阅者状态异常 '+topic)

    def publish_grip(self, targets):
        self.check_publisher(GRIP, self.grip)
        _, triggers = factory_messages(targets)
        self.grip.publish(self.message_type(data=triggers))

    def publish_joints(self, targets):
        self.check_publisher(JOINTS, self.joints)
        qpos, _ = factory_messages(targets)
        self.joints.publish(self.message_type(data=qpos))

    def publish_arms(self, commands):
        # Factory joint callback consumes only the seven arm slots on each side.
        # Use the same constant padding as the factory boot packet.
        self.check_publisher(GRIP, self.grip)
        self.publish_joints({s: (*q, TRAVEL) for s,q in commands.items()})

    def publish(self, targets):
        self.check_publisher(JOINTS, self.joints)
        self.check_publisher(GRIP, self.grip)
        qpos, triggers = factory_messages(targets)
        joints_msg = self.message_type(data=qpos)
        grip_msg = self.message_type(data=triggers)
        self.joints.publish(joints_msg)
        self.grip.publish(grip_msg)
