"""
Make it more robust.
Stop episode once the finger stop at the final position for 50 steps.
Feature & reward engineering.
"""
from final.env import ArmEnv
from final.rl import DDPG
import matplotlib.pyplot as plt
import time

MAX_EPISODES = 1000
MAX_EP_STEPS = 200
ON_TRAIN = True

# set env
env = ArmEnv()
s_dim = env.state_dim # arm能监测到几个state的信息，放到cnn中的输入有几个
a_dim = env.action_dim # arm有几个动作
a_bound = env.action_bound # action输出的范围有多大

# set RL method (continuous)
rl = DDPG(a_dim, s_dim, a_bound) # 引用RL的方法

steps = []
def train():
    # start training
    # 记录整个训练开始的时间
    episode_durations = []
    start_time = time.time()
    for i in range(MAX_EPISODES): # 主循环有多少个回合
        episode_start_time = time.time()  # 记录每一轮训练开始的时间
        s = env.reset() # 初始化回合设置，s是观测到的state
        ep_r = 0.
        for j in range(MAX_EP_STEPS): # 每个回合最大的步数
            # env.render() # 渲染环境

            a = rl.choose_action(s) # 输入state，输出action

            s_, r, done = env.step(a) # 得出下一个state，reward，和回合是不是已经结束

            rl.store_transition(s, a, r, s_) # 把这些东西放到记忆库，进行离线学习

            ep_r += r
            if rl.memory_full: # 如果记忆库存满了就开始RL学习
                # start to learn once has fulfilled the memory
                rl.learn()

            s = s_ # 进入下一个state

            if done or j == MAX_EP_STEPS-1:
                episode_end_time = time.time()  # 记录每一轮训练结束的时间
                episode_duration = episode_end_time - episode_start_time # 计算训练时间
                print('Ep: %i | %s | ep_r: %.1f | step: %i' % (i, '---' if not done else 'done', ep_r, j))
                print(f'episode training time: {episode_duration:.2f} seconds')
                episode_durations.append(episode_duration)
                break
    

    total_duration = time.time() - start_time  # 计算整个训练的总时间
    print(f'Total training time: {total_duration:.2f} seconds')
    rl.save() # 保存
    plt.plot(range(1, len(episode_durations) + 1), episode_durations)
    plt.xlabel('Episode')
    plt.ylabel('Training Time (seconds)')
    plt.title('Training Time per Episode')
    plt.show()

def eval(): 
    rl.restore() # 提取
    env.render()
    env.viewer.set_vsync(True) # 会受到屏幕刷新率影响
    s = env.reset()
    while True:
        env.render()
        a = rl.choose_action(s)
        s, r, done = env.step(a)

def test_model(rl, env, num_tests=100, max_steps=600):
    success_count = 0
    total_time = 0

    for i in range(num_tests):
        # Reset the environment and randomly generate a target point
        env.reset()
        s = env.reset()
        done = False
        start_time = time.time()
        step_count = 0  # Track the current test step count

        while not done and step_count < max_steps:
            # Choose action
            a = rl.choose_action(s)
            s, r, done = env.step(a)
            step_count += 1

        end_time = time.time()

        # Record whether the target point was successfully reached
        if done:
            success_count += 1

        # Calculate the time taken to reach the target point each time
        total_time += end_time - start_time

    # Calculate success rate and average time to reach the goal
    success_rate = success_count / num_tests
    avg_time_per_goal = total_time / num_tests

    print(f"Test completed: Success rate: {success_rate * 100:.2f}%, Average time per goal: {avg_time_per_goal:.2f} seconds")


# 检测是在training还是testing
if ON_TRAIN:
    train()
    test_model(rl, env, num_tests=100, max_steps=600)
else:
    eval()



