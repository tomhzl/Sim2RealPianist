from arm import Arm
from hand import Hand_com
from Robotic_Arm.rm_robot_interface import *
import math
from time import sleep
import numpy as np

PIANO_WIDTH = 1.195
KEY_WIDTH = 0.023

import cv2

def show_frame_at_time(video_path, time_ms):
    # 1. 加载视频文件
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("无法打开视频文件")
        return

    # 2. 设置跳转位置 (CV_CAP_PROP_POS_MSEC)
    # 参数 0 是属性 ID，1 是具体的毫秒值
    cap.set(cv2.CAP_PROP_POS_MSEC, time_ms)

    # 3. 读取该位置的一帧
    ret, frame = cap.read()

    if ret:
        # 4. 显示画面
        window_name = f"Frame at {time_ms}ms"
        cv2.imshow(window_name, frame)
        
        print(f"成功显示 {time_ms}ms 处的画面。按任意键退出...")
        cv2.waitKey(0) # 等待按键后关闭
    else:
        print("未能读取到该时间的画面（可能超出了视频时长）")

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()


class Mirror:
    def __init__(self, lh_robot, lh_com, init_mm_pos, rad_pos, joint_qpos_path, timestep=0.05, arm_range=[-0.4605, 0.7605]):
        self.lh_arm = Arm(lh_robot, init_mm_pos, rad_pos)
        self.lh = Hand_com(lh_com)
        self.joint_qpos_list = np.load(joint_qpos_path)
        self.timestep = timestep
        self.arm_range = arm_range

    def get_joint_qpos_lh_x(self, qpos):
        return qpos[115].item()

    def qpos_to_hand_angle(self, qpos):
        a = int(qpos /3.1415 * 90)
        return a

    def get_joint_qpos_lh_ff(self, qpos):
        return self.qpos_to_hand_angle(qpos[122].item())

    def get_joint_qpos_lh_mf(self, qpos):
        return self.qpos_to_hand_angle(qpos[126].item())


    def get_joint_qpos_lh_rf(self, qpos):
        return self.qpos_to_hand_angle(qpos[130].item())

    def get_joint_qpos_lh_lf(self, qpos):
        if time > 5:
            new = qpos[135].item() / 1.2
            return self.qpos_to_hand_angle(new)
        else:
            return self.qpos_to_hand_angle(qpos[135].item())

    def get_max_knuckle(self, qpos):
        knuckle = np.array([qpos[120].item(), qpos[124].item(), qpos[128].item(), qpos[133].item()])
        print("knuckle:", knuckle)
        return knuckle

    def move_to_init_pos(self):
        self.lh_arm.move_to_init_pos()

    def move_to_lh_x(self, x):
        len = PIANO_WIDTH / (self.arm_range[1] - self.arm_range[0]) * (x - self.arm_range[0]) - PIANO_WIDTH / 2 # x in arm_range to [-PIANO_WIDTH/2, PIANO_WIDTH/2]
        # print(len)
        self.lh_arm.move_x_pos(len) 

    def move_lh(self, ff, mf, rf, lf):
        self.lh.HandSetAngle(0, 0, ff, mf, rf, lf)

    def run(self):
        self.move_lh(0, 0, 0, 0)
        # self.move_to_init_pos()

        # _ = input()
        time = 0
        for qpos in self.joint_qpos_list:
            knuckle = self.get_max_knuckle(qpos)
            knuckle_offset = 0
            print("knuckle_offset:", knuckle_offset)
            finger = [self.get_joint_qpos_lh_ff(qpos), self.get_joint_qpos_lh_mf(qpos), self.get_joint_qpos_lh_rf(qpos), self.get_joint_qpos_lh_lf(qpos)]
            which_finger_press = np.argmax(knuckle)
            if abs(knuckle[which_finger_press]) > 0.02:
                knuckle_offset = knuckle[which_finger_press] * 0.2
            x = self.get_joint_qpos_lh_x(qpos) + knuckle_offset
            print("time:", time)
            print("x:", x, "finger:", finger)
            self.move_lh(*finger)
            self.move_to_lh_x(x)
            show_frame_at_time("00001.mp4", time * 1000)
            time += self.timestep
            # sleep(self.timestep)
            # _ = input()


if __name__ == "__main__":
    robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    handle = robot.rm_create_robot_arm("192.168.1.18", 8080)
    pos = [176.305,-350.934,80.948,1.708,0.965,0.14]
    init_mm_pos = pos[:3] 
    rad_pos = pos[3:]

    mirror = Mirror(robot, "COM5", init_mm_pos, rad_pos, "joint_qpos_0.npy", timestep=0.05)
    mirror.move_to_lh_x(-0.037570406371566674)
    # mirror.run()
