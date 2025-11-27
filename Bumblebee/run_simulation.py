import numpy as np
from dm_control import composer
from dm_control import viewer
from flybody.fruitfly import fruitfly
from flybody.tasks.template_task import TemplateTask

# 导入我们刚刚写的场景类
from bumblebee_arena import BumblebeeExperimentArena

def custom_bumblebee_env(random_state=None):
    # 1. 创建果蝇
    walker = fruitfly.FruitFly
    
    arena = BumblebeeExperimentArena()

    task = TemplateTask(walker=walker, arena=arena, time_limit=10.0, joint_filter=0.01)

    mjcf_root = task.root_entity.mjcf_model
    mjcf_root.size.njmax = None
    mjcf_root.size.nconmax = None
    
    # 确保 memory 设置依然存在 (双重保险)
    mjcf_root.size.memory = "100M"

    # 4. 生成环境
    return composer.Environment(task=task, random_state=random_state)

# 启动查看器
if __name__ == '__main__':
    # 加载环境
    env = custom_bumblebee_env()
    
    print("------------------------------------------------")
    print("环境加载成功！")
    print("按 'Backspace' (退格键) 可以重置环境。")
    print("请观察：")
    print("1. 飞行箱、通道、巢箱是否严丝合缝连接。")
    print("2. 花朵组件（瓶子、板子、积木）是否完美堆叠。")
    print("3. 重置时，花朵颜色和盖子状态是否发生变化。")
    print("------------------------------------------------")
    
    # 定义一个简单的随机策略
    def random_policy(time_step):
        return np.random.uniform(-0.1, 0.1, size=env.action_spec().shape)

    # 启动 MuJoCo 查看器
    viewer.launch(env, policy=random_policy)