# Markov Decision Process (MDP) Design for Cluster Scheduler
## 1. State (S_t)
* Machine Status: Is the processor available or busy? If busy, what is the estimated time to completion?
* Job Queue: Information about the first 10 jobs in the queue (Estimated execution time, Job type i.e., CPU/GPU heavy, and Waiting time).
## 2. Action (A_t)
* Allocate a specific job from the queue to a specific processor, or choose to "Wait" (do nothing).
## 3. Reward (R_t)
* Delay penalty for each job waiting in the queue per time step.
* Positive reward upon successful job completion.
* Misallocation penalty (e.g., assigning a GPU-heavy job to a CPU).
* Small invalid-action penalty (choosing a missing job or a busy machine); `action_masks()` lists the valid actions.
