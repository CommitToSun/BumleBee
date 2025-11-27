from flybody.fly_envs import walk_imitation  # 如果要飞行改 flight_imitation
import numpy as np

env = walk_imitation()
timestep = env.reset()

# 打印观测信息
print("初始观测包含字段：")
for key, value in timestep.observation.items():
    print(f" - {key}: shape={np.shape(value)}")

# 获取动作维度
action_spec = env.action_spec()
action_shape = action_spec.shape

for _ in range(10):
    action = np.zeros(action_shape, dtype=np.float32)
    timestep = env.step(action)
    print("奖励：", timestep.reward, "| 是否结束：", timestep.last())
