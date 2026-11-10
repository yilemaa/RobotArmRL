import time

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
