import os
import numpy as np
from dm_control import composer
from dm_control import mjcf

class BumblebeeExperimentArena(composer.Arena):
    def _build(self):
        super()._build(name='bumblebee_arena')
        
        # 1. 内存设置
        self._mjcf_root.size.memory = "100M"
        self._mjcf_root.size.njmax = None
        self._mjcf_root.size.nconmax = None
        
        # 2. 全局缩放
        self.GLOBAL_SCALE = 10.0 

        # --- A. 环境结构高度 (米) ---
        self.FLIGHT_BASE_Z = 1.25
        self.NEST_BASE_Z   = 1.25
        
        # 罩子高度
        self.FLIGHT_COVER_Z = 0.125 * self.GLOBAL_SCALE
        self.NEST_COVER_Z   = 0.125* self.GLOBAL_SCALE
        
        # 通道高度：
        self.TUNNEL_Z = 0.05 * self.GLOBAL_SCALE

        # --- B. 花朵组件高度 (米) ---
        
        # 1. 瓶子 (站在底板上)
        self.BOTTLE_Z = 0.0022 * self.GLOBAL_SCALE
        
        # 2. 平台 (瓶子顶端)
        self.PLATFORM_Z = (0.0022 + 0.079) * self.GLOBAL_SCALE
        
        # 3. 积木 (平台顶端) - 
        self.BLOCK_Z = self.PLATFORM_Z + (0.002 * self.GLOBAL_SCALE) + (0.005 * self.GLOBAL_SCALE)
        
        # 4. 盖子 (积木顶端)
        self.LID_Z_ON = self.BLOCK_Z + (0.0114 * self.GLOBAL_SCALE)

        # 水平位置 (X轴) - 保持你之前的设置
        self.FLIGHT_POS = [0, 0, 0]
        self.TUNNEL_POS = [-0.003 * self.GLOBAL_SCALE, 0, 3] 
        self.NEST_POS   = [0 * self.GLOBAL_SCALE, 0, 0]

        # 3. 光照
        self._mjcf_root.visual.headlight.set_attributes(
            ambient=[0.4, 0.4, 0.4], diffuse=[0.8, 0.8, 0.8], specular=[0.1, 0.1, 0.1]
        )

        # 4. 资源加载
        assets_dir = os.path.join(os.path.dirname(__file__), 'assets')
        self._mjcf_root.compiler.meshdir = assets_dir
        self._mjcf_root.compiler.texturedir = assets_dir

        s = [self.GLOBAL_SCALE] * 3
        self._mjcf_root.asset.add('mesh', name='nest_base', file='nest_base.stl', scale=s)
        self._mjcf_root.asset.add('mesh', name='flight_base', file='flight_box_base.stl', scale=s)
        self._mjcf_root.asset.add('mesh', name='nest_cover', file='nest_cover.stl', scale=s)
        self._mjcf_root.asset.add('mesh', name='flight_cover', file='flight_box_cover.stl', scale=s)
        self._mjcf_root.asset.add('mesh', name='tunnel', file='tunnel.stl', scale=s)
        
        self._mjcf_root.asset.add('mesh', name='f_bottle', file='flower_bottle.stl', scale=s)
        self._mjcf_root.asset.add('mesh', name='f_platform', file='flower_platform.stl', scale=s)
        self._mjcf_root.asset.add('mesh', name='f_block', file='flower_block.stl', scale=s)
        self._mjcf_root.asset.add('mesh', name='f_lid', file='flower_lid.stl', scale=s)

        # 5. 搭建环境 (直接应用上面的 Z 变量)
        
        # A. 飞行箱
        flight_group = self._mjcf_root.worldbody.add('body', name='flight_group', pos=self.FLIGHT_POS)
        flight_group.add('geom', type='mesh', mesh='flight_base', 
                         rgba=[0.76, 0.6, 0.42, 1], pos=[0, 0, self.FLIGHT_BASE_Z])
        flight_group.add('geom', type='mesh', mesh='flight_cover', 
                         rgba=[0.9, 0.9, 1.0, 0.3], pos=[0, 0, self.FLIGHT_COVER_Z])
        
        # B. 通道
        self.TUNNEL_POS[2] = self.TUNNEL_Z
        self._mjcf_root.worldbody.add('geom', type='mesh', mesh='tunnel', 
                                      rgba=[0.9, 0.9, 1.0, 0.3], pos=self.TUNNEL_POS)
        
        # C. 巢箱
        nest_group = self._mjcf_root.worldbody.add('body', name='nest_group', pos=self.NEST_POS)
        nest_group.add('geom', type='mesh', mesh='nest_base', 
                       rgba=[0.76, 0.6, 0.42, 1], pos=[0, 0, self.NEST_BASE_Z])
        nest_group.add('geom', type='mesh', mesh='nest_cover', 
                       rgba=[0.9, 0.9, 1.0, 0.3], pos=[0, 0, self.NEST_COVER_Z])

        # D. 地面 (稍微放在 0 下面一点点)
        self._ground_geom = self._mjcf_root.worldbody.add('geom', type='plane', size=[10, 10, 0.1], 
                                                          rgba=[0.2, 0.2, 0.2, 1], pos=[0, 0, -0.001])

        # 6. 初始化花朵
        self._flowers = []
        for i in range(4): 
            self._flowers.append(self._create_flower_body(i))

    def _create_flower_body(self, index):
        """创建单朵花 (直接使用预设高度)"""
        flower_body = self._mjcf_root.worldbody.add('body', name=f'flower_{index}', pos=[0,0,0])
        
        # 1. 瓶子
        flower_body.add('geom', type='mesh', mesh='f_bottle', 
                        rgba=[0.4, 0.2, 0.1, 1], pos=[0, 0, self.BOTTLE_Z])
        
        # 2. 平台
        flower_body.add('geom', type='mesh', mesh='f_platform', 
                        rgba=[1, 1, 1, 1], pos=[0, 0, self.PLATFORM_Z]) 
        
        # 3. 积木
        mat_name = f'block_mat_{index}'
        self._mjcf_root.asset.add('material', name=mat_name, rgba=[0.5, 0.5, 0.5, 1])
        flower_body.add('geom', type='mesh', mesh='f_block', 
                        material=mat_name, pos=[0, 0, self.BLOCK_Z])
        
        # 4. 盖子
        lid_body = flower_body.add('body', name=f'lid_{index}', pos=[0,0,0])
        lid_body.add('geom', type='mesh', mesh='f_lid', 
                     rgba=[0.8, 0.8, 1.0, 0.3], pos=[0,0,0])
        
        return {'body': flower_body, 'lid': lid_body, 'mat_name': mat_name, 'z_lid_on': self.LID_Z_ON}

    def regenerate(self, random_state):
        colors = {'blue': [0, 0, 1, 1], 'green': [0, 1, 0, 1], 'yellow': [1, 1, 0, 1], 'grey': [0.5, 0.5, 0.5, 1]}
        is_covered = random_state.choice([True, False])
        
        fx, fy, _ = self.FLIGHT_POS
        d = 0.15 * self.GLOBAL_SCALE
        positions = [
            [fx + d, fy + d, 0], [fx - d, fy + d, 0],
            [fx + d, fy - d, 0], [fx - d, fy - d, 0]
        ]
        
        for i, flower in enumerate(self._flowers):
            flower['body'].pos = positions[i]
            col = colors['blue'] if i == 0 else colors['green']
            self._mjcf_root.find('material', flower['mat_name']).rgba = col
            
            if is_covered:
                flower['lid'].pos = [0, 0, flower['z_lid_on']]
                flower['lid'].quat = [1, 0, 0, 0]
            else:
                shift = 0.04 * self.GLOBAL_SCALE
                flower['lid'].pos = [shift, 0, flower['z_lid_on']] 
                flower['lid'].quat = [0.92, 0.38, 0, 0]

    def initialize_episode(self, physics, random_state):
        super().initialize_episode(physics, random_state)
        # 强制出生在巢箱地板上
        spawn_z = self.NEST_BASE_Z + 0.05 * self.GLOBAL_SCALE
        start_pos = [self.NEST_POS[0], self.NEST_POS[1], spawn_z]
        try:
            physics.named.data.qpos['walker/root'][:3] = start_pos
        except Exception as e:
            print(f"警告: 无法设置果蝇初始位置: {e}")

    @property
    def ground_geoms(self):
        return (self._ground_geom,)