import signal
signal.alarm(8)
from unittest.mock import MagicMock,patch
from xarm._hardware import interface as m
from std_msgs.msg import Float64MultiArray
C=m.DualArmController
with patch.object(m,'oa',MagicMock()),patch.object(m.Node,'__init__',lambda *a,**k:None),patch.object(m.Node,'get_logger',return_value=MagicMock()),patch.object(m.Node,'create_subscription'),patch.object(m.Node,'create_publisher'),patch.object(m.Node,'create_timer'),patch.object(C,'go_to_init_pose'),patch.object(m.time,'sleep'):
    obj=C(left_can='unused0',right_can='unused1')
    cmd=[]
    for side in ('left','right'):
        arm=MagicMock()
        target=list(getattr(obj,'INIT_'+side.upper()+'_POSE'))[:7]
        motors=[]
        for q in [*target,-1.1]:
            motor=MagicMock()
            motor.get_position.return_value=float(q)
            motor.get_velocity.return_value=0.
            motor.get_torque.return_value=0.
            motors.append(motor)
        arm.get_arm.return_value.get_motors.return_value=motors[:7]
        arm.get_gripper.return_value.get_motors.return_value=motors[7:]
        setattr(obj,side+'_arm',arm)
        cmd.extend([*map(float,target),0.,0.])
    msg=Float64MultiArray(data=cmd)
    obj.xarm_joints_callback(msg)
    obj.servo_loop()
    grip=obj.left_arm.get_gripper.return_value
    assert not grip.mit_control_all.called
    obj.gripper_position_callback(Float64MultiArray(data=[.012,.015]))
    for i in range(3):obj.servo_loop()
    print("mock gripper output", [str(c)[:100] for c in grip.mock_calls if 'mit' in str(c)])
    print("mock controller output",[str(c)[:120] for c in obj.left_arm.mock_calls if "gripper" in str(c) and "mit" in str(c)][:6])
