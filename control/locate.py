from locator_lh import Locator
from locator_rh import Locator_rh
from Robotic_Arm.rm_robot_interface import *
from poses import LH_POS, RH_POS

if __name__ == '__main__':
    robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    handle = robot.rm_create_robot_arm("192.168.1.20", 8080)
    robot_rh = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    handle_rh = robot_rh.rm_create_robot_arm("192.168.1.18", 8080)
    pos = LH_POS
    pos_rh = RH_POS
    init_mm_pos = pos[:3] 
    rad_pos = pos[3:]
    init_mm_pos_rh = pos_rh[:3] 
    rad_pos_rh = pos_rh[3:]

    locator = Locator(robot, "COM6", init_mm_pos, rad_pos)
    locator_rh = Locator_rh(robot_rh, "COM9", init_mm_pos_rh, rad_pos_rh)

    locator.move_lh(0, 0, 0, 0)
    locator_rh.move_rh(0, 0, 0, 0)

    locator.move_to_key_with_finger(16, 3)
    locator_rh.move_to_key_with_rh_finger(30, 0)
