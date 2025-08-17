import numpy as np
import matplotlib.pyplot as plt

number_of_actions=10
number_of_steps=10000
number_of_runs=2000
alpha=0.1
epsilon=0.1
stdevofq_t=0.01
stdevofR=1

rng = np.random.default_rng(42)

def epsilon_greedy(action_values,rng,epsilon) :
    runs,actions=action_values.shape
    noisy_values=action_values+rng.normal(0,1e-8,action_values.shape)
    random_numbers=rng.random(runs)
    result=np.zeros(runs,dtype=int)
    for i in range(runs) :
        if random_numbers[i]<epsilon :
            result[i]=rng.integers(0,actions)
        else :
            result[i]=np.argmax(noisy_values[i])
    return result
            
def simulate() :
    avg_reward_sample = np.zeros(number_of_steps)
    avg_reward_const = np.zeros(number_of_steps)
    opt_action_rate_sample = np.zeros(number_of_steps)
    opt_action_rate_const = np.zeros(number_of_steps)
    q_true = np.zeros((number_of_runs, number_of_actions))
    Q_sample = np.zeros_like(q_true)
    Q_const = np.zeros_like(q_true)
    N_actionS = np.zeros_like(q_true, dtype=int)
    

    for i in range(number_of_steps):
        q_true+=rng.normal(0,stdevofq_t,q_true.shape)
        optimal_actions=np.argmax(q_true,axis=1)
        # for average case #
        a_s=epsilon_greedy(Q_sample,rng,epsilon)
        r_a=rng.normal(q_true[np.arange(number_of_runs), a_s],stdevofR)
        N_actionS[np.arange(number_of_runs), a_s] += 1
        Q_sample[np.arange(number_of_runs),a_s]=Q_sample[np.arange(number_of_runs),a_s]+(r_a - Q_sample[np.arange(number_of_runs),a_s])/N_actionS[np.arange(number_of_runs),a_s]
        avg_reward_sample[i] = np.mean(r_a)
        opt_action_rate_sample[i] = np.mean(a_s == optimal_actions)

        # for constant case#

        a_c=epsilon_greedy(Q_const,rng,epsilon)
        r_c=rng.normal(q_true[np.arange(number_of_runs),a_c],stdevofR)
        Q_const[np.arange(number_of_runs),a_c]=Q_const[np.arange(number_of_runs),a_c]+alpha*(r_c-Q_const[np.arange(number_of_runs),a_c])
        avg_reward_const[i] = np.mean(r_c)
        opt_action_rate_const[i] = np.mean(a_c == optimal_actions)
    return avg_reward_const,avg_reward_sample,opt_action_rate_const,opt_action_rate_sample




def plot_results(avg_reward_sample, avg_reward_const,
                 opt_action_rate_sample, opt_action_rate_const):
    steps = np.arange(len(avg_reward_sample))

    # --- Rewards ---
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(steps, avg_reward_sample, label="Sample-Average")
    plt.plot(steps, avg_reward_const, label="Constant Step-Size")
    plt.xlabel("Steps")
    plt.ylabel("Average Reward")
    plt.title("Average Reward over Time")
    plt.legend()

    # --- Optimal action percentage ---
    plt.subplot(1, 2, 2)
    plt.plot(steps, opt_action_rate_sample * 100, label="Sample-Average")
    plt.plot(steps, opt_action_rate_const * 100, label="Constant Step-Size")
    plt.xlabel("Steps")
    plt.ylabel("% Optimal Action")
    plt.title("Optimal Action Percentage")
    plt.legend()

    plt.tight_layout()
    plt.show()

avg_reward_const,avg_reward_sample,opt_action_rate_const,opt_action_rate_sample=simulate()
plot_results(avg_reward_sample, avg_reward_const,opt_action_rate_sample, opt_action_rate_const)




