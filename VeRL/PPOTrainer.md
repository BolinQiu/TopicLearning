# PPOTrainer

## I. 主要成员变量

| 成员变量                             | Notes                                              |
| ------------------------------------ | -------------------------------------------------- |
| `self.config`                        | 配置                                               |
| `self.role_worker_mapping`           | role -> worker映射                                 |
| `self.resource_pool_manager`         | `ResourcePoolManager`                              |
| `self.replay_buffer`                 | `ReplayBuffer`                                     |
| `self.critic_wg`                     | critic worker group (if `self.use_critic`)         |
| `self.actor_rollout_wg`              | actor rollout worker group                         |
| `self.ref_policy_wg`                 | reference worker group                             |
| `self.reward_loop_manager`           | `RewardLoopManager`                                |
| `self.llm_server_manager`            | `LLMServerManager`                                 |
| `self.async_rollout_manager`         | `AgentLoopManagerTQ`                               |
| `self.checkpoint_manager`            | `CheckpointEngineManager`                          |
| `self.tokenizer`                     | `AutoTokenizer`                                    |
| `self.processor`                     | `AutoProcessor`, used for multimodal LLM           |
| `self.train_dataset`                 | `RLHFDataset`                                      |
| `self.val_dataset`                   | `RLHFDataset`                                      |
| `self.train_dataloader`              | `torchdata.StatefulDataLoader`                     |
| `self.val_dataloader`                | `torchdata.StatefulDataLoader`                     |
| `self.total_training_steps`          | total training steps, `int`                        |
| `self._dump_executor`                | `concurrent.futures.ThreadPoolExecutor`            |
| `self._dump_futures`                 | `concurrent.futures.Future`                        |
| `self.logger`                        | `verl.utils.tracking::Tracking`                    |
| `self.validation_generations_logger` | `verl.utils.tracking::ValidationGenerationsLogger` |

## II. 关键成员函数

### `init_workers()`

Initialize distributed training workers using ray backend.

### `fit()`



### `step()`



### `_validate()`

