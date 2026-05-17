from Robotic_Arm.rm_robot_interface import *
import math
from time import sleep
# 320.978,-208.537,295.276,-1.874,1.234,2.606
class Arm:
    def __init__(self, robot, init_mm_pos, rad_pos, is_left = True):
        self.robot = robot
        self.init_mm_pos = init_mm_pos
        self.init_m_pos = [self.init_mm_pos[i] / 1000 for i in range(3)]
        self.rad_pos = rad_pos
        # self.mm_pos = [425.537,-276.467,186.88]
        # self.m_pos = [self.mm_pos[i] / 1000 for i in range(3)]
        # self.x_m_pos = [self.mm_pos[i] - self.init_m_pos[i] for i in range(3)]
        if is_left:
            self.x_m_pos = [-1,0,-math.sqrt(3)]
        else:
            self.x_m_pos = [1,0,math.sqrt(3)]
        len = 0
        for i in range(3):
            len += self.x_m_pos[i] ** 2
        len = math.sqrt(len)
        self.norm_x_m_pos = [self.x_m_pos[i] / len for i in range(3)]
        
    def move_to_init_pos(self):
        # print(self.init_m_pos)
        self.robot.rm_movel(self.init_m_pos + self.rad_pos, 20, 0, 0, 1)   

    def move_x_pos(self, len, v = 100):
        # print([self.init_m_pos[i] + self.norm_x_m_pos[i] * len for i in range(3)])
        self.robot.rm_movel([self.init_m_pos[i] + self.norm_x_m_pos[i] * len for i in range(3)] + self.rad_pos, v, 0, 0, 1)
if __name__ == "__main__":
    robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    handle = robot.rm_create_robot_arm("192.168.1.18", 8080)

    arm = Arm(robot)
    arm.move_to_init_pos()
    sleep(1)
    for i in range(10):
        arm.move_x_pos(0.01 * (i + 1))
        sleep(1)
