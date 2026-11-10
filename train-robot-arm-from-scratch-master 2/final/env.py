import numpy as np
import pyglet


class ArmEnv(object): # arm数据
    viewer = None
    dt = .1    # refresh rate # 每一步的时间为0.1s
    action_bound = [-1, 1] # 转动角在-1到1的区间
    goal = {'x': 100., 'y': 100., 'l': 40} # goal的位置和长度
    state_dim = 9
    action_dim = 2 # 两个关节可以动

    def __init__(self): 
        self.arm_info = np.zeros(
            2, dtype=[('l', np.float32), ('r', np.float32)]) # 产生2X2的表全0的表
        self.arm_info['l'] = 100        # 2 arms length # 每个arm的长度
        self.arm_info['r'] = np.pi/6    # 2 angles information # 每个转动角的度数
        self.on_goal = 0

    def step(self, action): # 把初始化的随机转角输入step
        done = False
        action = np.clip(action, *self.action_bound) # 确保收集到的action是在可以用的范围之内
        self.arm_info['r'] += action * self.dt # 计算单位时间内转角转到哪个地方
        self.arm_info['r'] %= np.pi * 2    # normalize 超过360度会正则化

        (a1l, a2l) = self.arm_info['l']  # radius, arm length
        (a1r, a2r) = self.arm_info['r']  # radian, angle
        a1xy = np.array([200., 200.])    # a1 start (x0, y0)
        a1xy_ = np.array([np.cos(a1r), np.sin(a1r)]) * a1l + a1xy  # a1 end and a2 start (x1, y1)
        finger = np.array([np.cos(a1r + a2r), np.sin(a1r + a2r)]) * a2l + a1xy_  # a2 end (x2, y2)
        # normalize features
        dist1 = [(self.goal['x'] - a1xy_[0]) / 400, (self.goal['y'] - a1xy_[1]) / 400]
        dist2 = [(self.goal['x'] - finger[0]) / 400, (self.goal['y'] - finger[1]) / 400] # finger到goal的距离
        r = -np.sqrt(dist2[0]**2+dist2[1]**2) # reward engineering解决reward离散，finger到goal距离越长，reward越小。finger到goal距离越短，reward越大

        # done and reward 
        if self.goal['x'] - self.goal['l']/2 < finger[0] < self.goal['x'] + self.goal['l']/2:
            if self.goal['y'] - self.goal['l']/2 < finger[1] < self.goal['y'] + self.goal['l']/2: # 检测finger两个坐标有没有在goal内
                r += 1.
                self.on_goal += 1
                if self.on_goal > 50: # 在goal上连续停留五十步才能结束回合，以解决甩手问题
                    done = True
        else:
            self.on_goal = 0

        # state # feature engineering概括两个关节到goal和中心点的距离，feature接触到goal时变为1
        s = np.concatenate((a1xy_/200, finger/200, dist1 + dist2, [1. if self.on_goal else 0.])) 
        return s, r, done

    def reset(self): # arm初始化的条件
        self.goal['x'] = np.random.rand()*400.
        self.goal['y'] = np.random.rand()*400.
        self.arm_info['r'] = 2 * np.pi * np.random.rand(2) # 初始化arm转角信息为随机数
        self.on_goal = 0
        (a1l, a2l) = self.arm_info['l']  # radius, arm length
        (a1r, a2r) = self.arm_info['r']  # radian, angle
        a1xy = np.array([200., 200.])  # a1 start (x0, y0)
        a1xy_ = np.array([np.cos(a1r), np.sin(a1r)]) * a1l + a1xy  # a1 end and a2 start (x1, y1)
        finger = np.array([np.cos(a1r + a2r), np.sin(a1r + a2r)]) * a2l + a1xy_  # a2 end (x2, y2)
        # normalize features
        dist1 = [(self.goal['x'] - a1xy_[0])/400, (self.goal['y'] - a1xy_[1])/400]
        dist2 = [(self.goal['x'] - finger[0])/400, (self.goal['y'] - finger[1])/400]
        # state
        s = np.concatenate((a1xy_/200, finger/200, dist1 + dist2, [1. if self.on_goal else 0.]))
        return s

    def render(self): # 调用viewer中rander功能
        if self.viewer is None: # 如果第一次调用viewer则创建可视化的class
            self.viewer = Viewer(self.arm_info, self.goal)
        self.viewer.render()

    def sample_action(self): # 生成一些随机的转角
        return np.random.rand(2)-0.5    # two radians

# 分开可视化的class和environment的class
class Viewer(pyglet.window.Window): # arm可视化
    bar_thc = 5 # arm的宽度

    def __init__(self, arm_info, goal):
        # vsync=False to not use the monitor FPS, we can speed up training
        super(Viewer, self).__init__(width=400, height=400, resizable=False, caption='Arm', vsync=False) # 窗口大小，刷新频率是否等于显示器
        pyglet.gl.glClearColor(1, 1, 1, 1) # 背景颜色
        self.arm_info = arm_info # 把arm和goal的信息传进来
        self.goal_info = goal
        self.center_coord = np.array([200, 200]) # arm最中心的位置

        self.batch = pyglet.graphics.Batch()    # display whole batch at once # 构件放入batch，显示整个batch中的构件
        self.goal = self.batch.add( 
            4, pyglet.gl.GL_QUADS, None,    # 4 corners
            ('v2f', [goal['x'] - goal['l'] / 2, goal['y'] - goal['l'] / 2,                # location
                     goal['x'] - goal['l'] / 2, goal['y'] + goal['l'] / 2,
                     goal['x'] + goal['l'] / 2, goal['y'] + goal['l'] / 2,
                     goal['x'] + goal['l'] / 2, goal['y'] - goal['l'] / 2]),
            ('c3B', (86, 109, 249) * 4))    # color
        self.arm1 = self.batch.add(
            4, pyglet.gl.GL_QUADS, None,
            ('v2f', [250, 250,                # location
                     250, 300,
                     260, 300,
                     260, 250]),
            ('c3B', (249, 86, 86) * 4,))    # color
        self.arm2 = self.batch.add(
            4, pyglet.gl.GL_QUADS, None,
            ('v2f', [100, 150,              # location
                     100, 160,
                     200, 160,
                     200, 150]), ('c3B', (249, 86, 86) * 4,))

    def render(self): # 每次显示就调用render和on_draw，相当于刷新显示屏幕信息
        self._update_arm()
        self.switch_to()
        self.dispatch_events()
        self.dispatch_event('on_draw')
        self.flip()

    def on_draw(self):
        self.clear()
        self.batch.draw()

    def _update_arm(self):
        # update goal
        self.goal.vertices = (
            self.goal_info['x'] - self.goal_info['l']/2, self.goal_info['y'] - self.goal_info['l']/2,
            self.goal_info['x'] + self.goal_info['l']/2, self.goal_info['y'] - self.goal_info['l']/2,
            self.goal_info['x'] + self.goal_info['l']/2, self.goal_info['y'] + self.goal_info['l']/2,
            self.goal_info['x'] - self.goal_info['l']/2, self.goal_info['y'] + self.goal_info['l']/2)

        # update arm
        (a1l, a2l) = self.arm_info['l']     # radius, arm length
        (a1r, a2r) = self.arm_info['r']     # radian, angle
        a1xy = self.center_coord            # a1 start (x0, y0)
        a1xy_ = np.array([np.cos(a1r), np.sin(a1r)]) * a1l + a1xy   # a1 end and a2 start (x1, y1)
        a2xy_ = np.array([np.cos(a1r+a2r), np.sin(a1r+a2r)]) * a2l + a1xy_  # a2 end (x2, y2)

        a1tr, a2tr = np.pi / 2 - self.arm_info['r'][0], np.pi / 2 - self.arm_info['r'].sum()
        xy01 = a1xy + np.array([-np.cos(a1tr), np.sin(a1tr)]) * self.bar_thc
        xy02 = a1xy + np.array([np.cos(a1tr), -np.sin(a1tr)]) * self.bar_thc
        xy11 = a1xy_ + np.array([np.cos(a1tr), -np.sin(a1tr)]) * self.bar_thc
        xy12 = a1xy_ + np.array([-np.cos(a1tr), np.sin(a1tr)]) * self.bar_thc

        xy11_ = a1xy_ + np.array([np.cos(a2tr), -np.sin(a2tr)]) * self.bar_thc
        xy12_ = a1xy_ + np.array([-np.cos(a2tr), np.sin(a2tr)]) * self.bar_thc
        xy21 = a2xy_ + np.array([-np.cos(a2tr), np.sin(a2tr)]) * self.bar_thc
        xy22 = a2xy_ + np.array([np.cos(a2tr), -np.sin(a2tr)]) * self.bar_thc

        self.arm1.vertices = np.concatenate((xy01, xy02, xy11, xy12))
        self.arm2.vertices = np.concatenate((xy11_, xy12_, xy21, xy22))

    # convert the mouse coordinate to goal's coordinate
    def on_mouse_motion(self, x, y, dx, dy):
        self.goal_info['x'] = x
        self.goal_info['y'] = y


if __name__ == '__main__':
    env = ArmEnv()
    while True: # 最终可视化的主循环
        env.render()
        env.step(env.sample_action())