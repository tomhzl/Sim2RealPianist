import numpy as np
import matplotlib.pyplot as plt

rewards = np.load("./eval_results/SAC-RoboPianist-debug-CMajorScaleTwoHands-v0-42-1773996368.3496547/rewards_0.npy")
time = np.zeros(len(rewards))
# acumulated_rewards = np.cumsum(rewards)
for i in range(len(rewards)):
    time[i] = i * 0.05

plt.plot(time, rewards)
plt.show()
plt.savefig("rewards.png")
