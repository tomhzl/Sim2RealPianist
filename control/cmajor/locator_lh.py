from re import S
from arm import Arm
from hand import Hand_com
from Robotic_Arm.rm_robot_interface import *
import math
from time import sleep, time
import numpy as np
import threading
from poses import LH_POS, RH_POS

PIANO_WIDTH = 1.195
KEY_WIDTH = 0.0235
FINGER_OFFSET = [0, 0.023, 0.044, 0.065]
FF_TO_MID_OFFSET = 0.041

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

class Locator(threading.Thread):
    def __init__(self, lh_robot, lh_com, init_mm_pos, rad_pos, arm_qpos_range = [-0.4605, 0.7605], joint_qpos_path = "joint_qpos_1.npy", timestep = 0.05, pressed_threshold = [20, 20, 21, 20], released_threshold = [18, 20, 18, 18], stretch_time = 3, clock_event=None, ready_barrier=None):
        self.lh_arm = Arm(lh_robot, init_mm_pos, rad_pos)
        super().__init__()
        if lh_com != "":
            self.lh = Hand_com(lh_com)
        else:
            self.lh = None
        self.arm_qpos_range = arm_qpos_range
        self.joint_qpos_list = np.load(joint_qpos_path)
        self.joint_qpos_list[0] = self.joint_qpos_list[1].copy()
        self.timestep = timestep
        self.pressed_threshold = pressed_threshold
        self.released_threshold = released_threshold
        self.stretch_time = stretch_time
        self.clock_event = clock_event
        self.ready_barrier = ready_barrier

    def get_joint_qpos_lh_x(self, qpos):
        return qpos[115].item()

    def qpos_to_hand_angle(self, qpos):
        a = int(qpos /3.1415 * 90)
        return a

    def get_joint_qpos_lh_ff(self, qpos):
        return self.qpos_to_hand_angle(qpos[122].item())

    def get_joint_qpos_lh_mf(self, qpos, time):
        if time > 5 and time <= 9:
            new = qpos[126].item() / 1.1
            return self.qpos_to_hand_angle(new)
        elif time > 9:
            new = qpos[126].item() / 1.3
            return self.qpos_to_hand_angle(new)
        else:
            return self.qpos_to_hand_angle(qpos[126].item())

    def get_joint_qpos_lh_rf(self, qpos, time):
        if time > 5:
            new = qpos[130].item() / 1.2
            return self.qpos_to_hand_angle(new)
        else:
            return self.qpos_to_hand_angle(qpos[130].item())

    def get_joint_qpos_lh_lf(self, qpos, time):
        if time > 5 and time <= 9:
            new = qpos[135].item() / 1.2
            return self.qpos_to_hand_angle(new)
        elif time > 9:
            new = qpos[135].item() / 1.4
            return self.qpos_to_hand_angle(new)
        else:
            return self.qpos_to_hand_angle(qpos[135].item())

    def get_knuckle(self, qpos):
        knuckle = np.array([qpos[120].item(), qpos[124].item(), qpos[128].item(), qpos[133].item()])
        # print("knuckle:", knuckle)
        return knuckle

    def move_to_init_pos(self):
        self.lh_arm.move_to_init_pos()

    def move_to_key_with_finger(self, key, finger):
        self.lh_arm.move_x_pos((key - 19) * KEY_WIDTH + FINGER_OFFSET[finger])

    def move_to_lh_x(self, x):
        len = PIANO_WIDTH / (self.arm_qpos_range[1] - self.arm_qpos_range[0]) * (x - self.arm_qpos_range[0]) - PIANO_WIDTH / 2 # x in arm_range to [-PIANO_WIDTH/2, PIANO_WIDTH/2]
        # print(len)
        self.lh_arm.move_x_pos(len + 8 * KEY_WIDTH) 

    def move_lh(self, ff, mf, rf, lf):
        self.lh.HandSetAngle(0, 0, ff, mf, rf, lf)    

    def predict_key(self, arm_qpos, finger_qpos: np.array, knuckle: np.array):
        finger_x_to_left_most = (arm_qpos - self.arm_qpos_range[0]) / (self.arm_qpos_range[1] - self.arm_qpos_range[0]) * PIANO_WIDTH + FF_TO_MID_OFFSET - FINGER_OFFSET[np.argmax(finger_qpos)] - knuckle[np.argmax(finger_qpos)] * 0.2
        # print("finger_x_to_left_most:", finger_x_to_left_most)
        key = int(finger_x_to_left_most / KEY_WIDTH)
        key = max(16, min(23, key))
        return key

    def press(self, finger, finger_qpos):
        qpos_copy = finger_qpos.copy()
        press_angle = [25, 25, 25, 25]
        qpos_copy[finger] = press_angle[finger]
        self.move_lh(*qpos_copy)

    def init(self):
        self.move_lh(0, 0, 0, 0)
        sleep(0.5)
        self.move_to_lh_x(self.get_joint_qpos_lh_x(self.joint_qpos_list[1]))
    
    def run(self):
        # self.move_to_init_pos()

        # _ = input()
        real_start_time = time()
        sim_time = 0
        pressed = False
        pressed_finger = -1
        predicted_key = 0
        lift = False
        for qpos in self.joint_qpos_list[0:]: 
            if self.clock_event:
                self.clock_event.wait()
            
            if self.ready_barrier:
                self.ready_barrier.wait()
            
            real_time = time()
            print("lh wakeup real_time:", real_time - real_start_time, "sim_time:", sim_time)
            # if real_time - real_start_time < sim_time*self.stretch_time:
            #     sleep(sim_time*self.stretch_time - real_time + real_start_time)
            # knuckle = self.get_max_knuckle(qpos)
            # knuckle_offset = 0
            # print("knuckle_offset:", knuckle_offset)
            finger = np.array([self.get_joint_qpos_lh_ff(qpos), self.get_joint_qpos_lh_mf(qpos, sim_time), self.get_joint_qpos_lh_rf(qpos, sim_time), self.get_joint_qpos_lh_lf(qpos, sim_time)])
            x = self.get_joint_qpos_lh_x(qpos)
            # print("x:", x, "finger:", finger, "max finger:", np.max(finger))
            if not pressed and np.max(finger) >= self.pressed_threshold[np.argmax(finger)]:
                pressed = True
                predicted_key = self.predict_key(x, finger, self.get_knuckle(qpos))
                # print("predicted key:", predicted_key)
                pressed_finger = np.argmax(finger)
                # print("pressed finger:", pressed_finger)
            if pressed and finger[pressed_finger] < self.released_threshold[pressed_finger]:
                pressed = False

            if pressed:
                # key = self.predict_key(x, finger, self.get_knuckle(qpos))
                # print("predicted key:", key)
                finger = [int(finger[i]/3) for i in range(4)]
                # self.move_lh(*finger)
                self.move_to_key_with_finger(predicted_key, pressed_finger)
                print("press", predicted_key, sim_time, time() - real_start_time)
                self.press(pressed_finger, finger)
                # sleep(0.5)
                # _ = input()
                pressed = True
                lift = False
            elif predicted_key != 0:
                finger = [int(finger[i]/3) for i in range(4)]
                self.move_lh(*finger)
                if not lift:
                    lift = True
                    sleep(0.1)
                    print("lift", predicted_key, sim_time, time() - real_start_time)
                self.move_to_lh_x(x)
            # show_frame_at_time("00001.mp4", time * 1000)
            sim_time += self.timestep
            # sleep(self.timestep)
            # _ = input()

if __name__ == "__main__":
    robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    handle = robot.rm_create_robot_arm("192.168.1.20", 8080)
    pos = LH_POS
    # pos = [220.66,-346.1,105.553,1.89,0.922,0.395]
    init_mm_pos = pos[:3] 
    rad_pos = pos[3:]

    locator = Locator(robot, "COM6", init_mm_pos, rad_pos)
    # locator.move_to_init_pos()
    # locator.init()
    # # sleep(0.5)
    # locator.move_to_key_with_finger(16, 3)
    # locator.move_to_lh_x(-0.056)
    # locator.press(3, np.array([0, 0, 0, 1]))
    
    locator.run()
    # locator.init()
    # locator.move_to_init_pos()

