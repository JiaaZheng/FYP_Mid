"""Build a service-private copy of the verified vendor collect command."""
import ast
import hashlib
from pathlib import Path
import sys


def hardware_only(source):
    if hashlib.sha256(source).hexdigest() != '70f71a1125d936446285969c2af4867d1f7080fab78a6b066fc3514eab617ab4':
        raise ValueError('厂商 CLI 版本已变化，需要重新核对启动顺序')
    text = source.decode()
    begin = text.index('    print("⏳ Waiting for /dual_xarm/joints topic')
    end = text.index('# ---------- main ----------',begin)
    # Keep the factory CAN setup, hardware subprocess and signal cleanup.
    text = text[:begin] + '    sys.exit(procs[0].wait())\n\n\n' + text[end:]
    ast.parse(text)
    return text


def retain_factory_target(source):
    if hashlib.sha256(source).hexdigest() != '97ada146ce72d1361212a3eebfe742d0834d4316744b07d21ee6d6a51a51b7ba':
        raise ValueError('厂商硬件节点版本已变化，需要核对保持目标接口')
    # The factory teleop normally sends this exact qpos after initialization.
    # Seed its installed callback once before spinning the unchanged servo loop.
    seed = '''        from std_msgs.msg import Float64MultiArray
        qpos = kwargs["init_left_pose"] + [0., 0.] + kwargs["init_right_pose"] + [0., 0.]
        node.xarm_joints_callback(Float64MultiArray(data=qpos))
        if node.arm_ctrl_received:
            try:
                with open("/run/l1-vendor-boot/ready", "w") as marker:
                    marker.write(str(os.getpid()))
            except OSError as exc:
                node.get_logger().error(str(exc))
        rclpy.spin(node)'''
    text = source.decode().replace('        rclpy.spin(node)', seed, 1)
    ast.parse(text)
    return text


if __name__ == '__main__':
    sdk, dest = map(Path, sys.argv[1:])
    (dest/'factory_cli.py').write_text(hardware_only((sdk/'cli.py').read_bytes()))
    (dest/'hardware_node.py').write_text(retain_factory_target((sdk/'ros2_nodes/hardware_node.py').read_bytes()))
