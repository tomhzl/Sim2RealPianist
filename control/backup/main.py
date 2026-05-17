from locator_base import Locator
from locator_rh import Locator_rh
from Robotic_Arm.rm_robot_interface import *

if __name__ == '__main__':
    robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    handle = robot.rm_create_robot_arm("192.168.1.20", 8080)
    robot_rh = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    handle_rh = robot_rh.rm_create_robot_arm("192.168.1.18", 8080)
    pos = [220.66,-346.1,105.553,1.89,0.922,0.395]
    pos_rh = [176.454,334.292,-6.74,1.622,-1.137,2.947]
    init_mm_pos = pos[:3] 
    rad_pos = pos[3:]
    init_mm_pos_rh = pos_rh[:3] 
    rad_pos_rh = pos_rh[3:]

    locator = Locator(robot, "COM6", init_mm_pos, rad_pos)
    locator_rh = Locator_rh(robot_rh, "COM9", init_mm_pos_rh, rad_pos_rh)

    locator.start()
    locator_rh.start()