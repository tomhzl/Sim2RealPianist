import numpy as np
from locator_rh import show_frame_at_time

qpos_list = np.load("joint_qpos_0.npy")
time = 0
# show_frame_at_time("00001.mp4", 9800)

print(qpos_list[195][101])
# new_list = qpos_list.copy()
# for qpos in new_list[206:211]:
#     qpos[115] -=0.02

# for i in range(len(new_list)):
#     time += 0.05
#     print(time, qpos_list[i][115], new_list[i][115].item())

# np.save("joint_qpos_1.npy", new_list)
# print(len(qpos_list))