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
KEY_WIDTH = 0.02284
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

class Locator_rh(threading.Thread):
    def __init__(self, rh_robot, rh_com, init_mm_pos, rad_pos, arm_qpos_range = [-0.7605, 0.4605], joint_qpos_path = "joint_qpos_1.npy", timestep = 0.05, pressed_threshold = [20, 21, 20, 20], released_threshold = [18, 20, 19, 18], stretch_time = 3, clock_event=None, ready_barrier=None):
        super().__init__()
        self.rh_arm = Arm(rh_robot, init_mm_pos, rad_pos, is_left = False)
        if rh_com != "":
            self.rh = Hand_com(rh_com)
        else:
            self.rh = None
        self.arm_qpos_range = arm_qpos_range
        self.joint_qpos_list = np.load(joint_qpos_path)
        self.joint_qpos_list[0] = self.joint_qpos_list[1].copy()
        self.timestep = timestep
        self.pressed_threshold = pressed_threshold
        self.released_threshold = released_threshold
        self.stretch_time = stretch_time
        self.clock_event = clock_event
        self.ready_barrier = ready_barrier

    def get_joint_qpos_rh_x(self, qpos):
        return qpos[88].item()

    def qpos_to_hand_angle(self, qpos):
        a = int(qpos /3.1415 * 90)
        return a

    def get_joint_qpos_rh_ff(self, qpos, time):
        if time > 5 and time <= 9:
            new = qpos[95].item() / 1.2
            return self.qpos_to_hand_angle(new)
        elif time > 9:
            new = qpos[95].item() / 1.5
            return self.qpos_to_hand_angle(new)
        else:
            return self.qpos_to_hand_angle(qpos[95].item())
        # return self.qpos_to_hand_angle(qpos[95].item())

    def get_joint_qpos_rh_mf(self, qpos, time):
        if time > 5 and time <= 9:
            new = qpos[99].item() * 1.3
            return self.qpos_to_hand_angle(new)
        # elif time > 9:
        #     new = qpos[99].item() / 1.3
        #     return self.qpos_to_hand_angle(new)
        else:
            return self.qpos_to_hand_angle(qpos[99].item())
        # return self.qpos_to_hand_angle(qpos[99].item())

    def get_joint_qpos_rh_rf(self, qpos, time):
        if time < 4 and time >= 3:
            new = qpos[103].item() * 1.03
            return self.qpos_to_hand_angle(new)
        elif time > 4 and time <= 9:
            new = qpos[103].item() / 1.2
            return self.qpos_to_hand_angle(new)
        elif time > 9:
            new = qpos[103].item() / 1.4
            return self.qpos_to_hand_angle(new)
        # elif time > 9.5:
        #     new = qpos[103].item() / 1.25
        #     return self.qpos_to_hand_angle(new)
        else:
            return self.qpos_to_hand_angle(qpos[103].item())
        # return self.qpos_to_hand_angle(qpos[103].item())

    def get_joint_qpos_rh_lf(self, qpos, time):
        # if time > 5 and time <= 9:
        #     new = qpos[108].item() / 1.2
        #     return self.qpos_to_hand_angle(new)
        # elif time > 9:
        #     new = qpos[108].item() / 1.4
        #     return self.qpos_to_hand_angle(new)
        # else:
        #     return self.qpos_to_hand_angle(qpos[108].item())
        return self.qpos_to_hand_angle(qpos[108].item())

    def get_knuckle(self, qpos):
        knuckle = np.array([qpos[93].item(), qpos[97].item(), qpos[101].item(), qpos[106].item()])
        # print("knuckle:", knuckle)
        return knuckle

    def move_to_init_pos(self):
        self.rh_arm.move_to_init_pos()

    def move_to_key_with_rh_finger(self, key, finger):
        self.rh_arm.move_x_pos((key - 30) * KEY_WIDTH - FINGER_OFFSET[finger])

    def move_to_rh_x(self, x):
        len = PIANO_WIDTH / (self.arm_qpos_range[1] - self.arm_qpos_range[0]) * (x - self.arm_qpos_range[0]) - PIANO_WIDTH / 2 # x in arm_range to [-PIANO_WIDTH/2, PIANO_WIDTH/2]
        # print(len)
        self.rh_arm.move_x_pos(len - 6 * KEY_WIDTH) 

    def move_rh(self, ff, mf, rf, lf):
        self.rh.HandSetAngle(0, 0, ff, mf, rf, lf)    

    def predict_rh_key(self, arm_qpos, finger_qpos: np.array, knuckle: np.array):
        print("finger:", np.argmax(finger_qpos))
        finger_x_to_left_most = (arm_qpos - self.arm_qpos_range[0]) / (self.arm_qpos_range[1] - self.arm_qpos_range[0]) * PIANO_WIDTH - FF_TO_MID_OFFSET + FINGER_OFFSET[np.argmax(finger_qpos)]# - knuckle[np.argmax(finger_qpos)] * 0.2
        print("finger_x_to_left_most:", finger_x_to_left_most)
        key = int(finger_x_to_left_most / KEY_WIDTH)
        key = max(30, min(37, key))
        return key

    def press(self, finger, finger_qpos):
        qpos_copy = finger_qpos.copy()
        press_angle = [25, 25, 25, 25]
        qpos_copy[finger] = press_angle[finger]
        self.move_rh(*qpos_copy)

    def init(self):
        self.move_rh(0, 0, 0, 0)
        sleep(0.5)
        # self.move_to_key_with_rh_finger(30, 0)
        self.move_to_rh_x(self.get_joint_qpos_rh_x(self.joint_qpos_list[1]))
    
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
            print("rh wakeup real_time:", real_time - real_start_time, "sim_time:", sim_time)
            # if real_time - real_start_time < sim_time*self.stretch_time:
            #     sleep(sim_time*self.stretch_time - real_time + real_start_time)
            # knuckle = self.get_max_knuckle(qpos)
            # knuckle_offset = 0
            # print("knuckle_offset:", knuckle_offset)
            finger = np.array([self.get_joint_qpos_rh_ff(qpos, sim_time), self.get_joint_qpos_rh_mf(qpos, sim_time), self.get_joint_qpos_rh_rf(qpos, sim_time), self.get_joint_qpos_rh_lf(qpos, sim_time)])
            print("finger:", finger)
            x = self.get_joint_qpos_rh_x(qpos)
            # print("x:", x, "finger:", finger, "max finger:", np.max(finger))
            if not pressed and np.max(finger) >= self.pressed_threshold[np.argmax(finger)]:
                pressed = True
                predicted_key = self.predict_rh_key(x, finger, self.get_knuckle(qpos))
                # print("predicted key:", predicted_key)
                pressed_finger = np.argmax(finger)
                # print("pressed finger:", pressed_finger)
            if pressed and finger[pressed_finger] < self.released_threshold[pressed_finger]:
                pressed = False

            if pressed:
                # key = self.predict_key(x, finger, self.get_knuckle(qpos))
                # print("predicted key:", key)
                finger = [int(finger[i]/3) for i in range(4)]
                # self.move_rh(*finger)
                self.move_to_key_with_rh_finger(predicted_key, pressed_finger)
                print("press", predicted_key, sim_time, time() - real_start_time)
                self.press(pressed_finger, finger)
                # sleep(0.5)
                # _ = input()
                pressed = True
                lift = False
            elif predicted_key != 0:
                finger = [int(finger[i]/3) for i in range(4)]
                self.move_rh(*finger)
                if not lift:
                    lift = True
                    sleep(0.1)
                    print("lift", predicted_key, sim_time, time() - real_start_time)
                self.move_to_rh_x(x)
            # show_frame_at_time("00001.mp4", sim_time * 1000)
            sim_time += self.timestep
            # sleep(self.timestep)
            # _ = input()

if __name__ == "__main__":
    robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    handle = robot.rm_create_robot_arm("192.168.1.18", 8080)
    pos = RH_POS
    # pos = [176.454,334.292,-6.74,1.622,-1.137,2.947]
    init_mm_pos = pos[:3] 
    rad_pos = pos[3:]

    locator = Locator_rh(robot, "COM9", init_mm_pos, rad_pos)
    # locator.move_to_init_pos()
    # locator.move_to_rh_x(0.02)
    locator.init()
    # locator.move_to_key_with_finger(16, 3)
    # locator.move_to_rh_x(-0.035)
    # locator.press(1, np.array([0, 0, 0, 1]))
    
    locator.run()
    # locator.init()
    # locator.move_to_rh_x(0)
    # locator.move_to_init_pos()
    # locator.move_to_key_with_rh_finger(30, 0)
    # locator.press(1, np.array([0, 0, 0, 0]))
    # sleep(0.5)
    # locator.move_rh(0, 0, 0, 0)
