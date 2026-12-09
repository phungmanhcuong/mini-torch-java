# How much of PyTorch's CPU core is here

An inventory, area by area: what PyTorch has, what mini-torch-java had at version 0.3.1, and what it has now.
"Checked" means a test compares the Java result with what real PyTorch gave for the same case. Each area keeps its
own section.

<!-- optim:start -->
## torch.optim, lr_scheduler, utils.data, saving and loading, training helpers

Status words: **yes** (there, checked against PyTorch), **partly** (there, with the gap named), **no** (not there).
Priority: 1 = most training programs need it, 2 = common, 3 = rare.

How it is checked: `tools/record_optim_parity.py` trains one small problem (least squares, 8 examples) in PyTorch
for 12 steps with each optimizer and writes the weights after every step, and the optimizer's state at the end,
to `src/test/resources/parity/optim/`. The Java tests start from the same numbers, find their own gradients, and
must have PyTorch's weights after every step (within 1 part in 100,000) and PyTorch's state at the end.

### Optimizer base (`torch.optim.Optimizer`)

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| `step()`, `zero_grad()` | yes | yes | 1 |
| `zero_grad(set_to_none=False)`: zeros in place of no gradient | no (always none) | yes: `zeroGrad(false)` | 3 |
| `param_groups` with options per group (`lr`, `weight_decay`, ...) | no: one list, one `lr` | yes: `paramGroups()`, `ParamGroup` (`betas` is `beta1`, `beta2`) | 1 |
| `add_param_group` | no | yes: `addParamGroup(parameters, Map.of("lr", 0.1))` | 2 |
| `state_dict()`, `load_state_dict()` (to stop and resume training) | no | yes: PyTorch's names; a resumed run gives the same weights bit for bit | 1 |
| `maximize` | no | yes: a group's switch `"maximize"` | 3 |
| `step(closure)` (needed only by LBFGS) | no | no | 3 |
| `foreach`, `fused`, `capturable`, `differentiable` (speed and GPU switches) | not needed on the CPU | not needed | - |

### Optimizers

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| `SGD`: momentum, weight decay | yes | yes | 1 |
| `SGD`: dampening, Nesterov momentum | no | yes | 1 |
| `Adam`, `AdamW` (32-bit vector loop) | yes | yes | 1 |
| `Adam`, `AdamW`: amsgrad | no | yes (plain loop, not the vector one) | 2 |
| `RMSprop` (momentum, centered) | no | yes | 1 |
| `Adagrad` | no | yes | 2 |
| `Adadelta` | no | yes | 2 |
| `Adamax` | no | yes | 2 |
| `NAdam` (also with decoupled weight decay) | no | yes | 2 |
| `RAdam` (also with decoupled weight decay) | no | yes | 2 |
| `ASGD`, `Rprop`, `LBFGS`, `SparseAdam`, `Adafactor` | no | no | 3 |

### Learning-rate schedules (`torch.optim.lr_scheduler`)

Checked on an optimizer with two groups: every group's rate, `get_last_lr()` and momentum when the schedule is
made and after each of 14 steps (30 cases, within 1 part in a million million), four training runs with a schedule
weight by weight, and a stopped and resumed schedule against an unbroken one.

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| `StepLR` | yes (no `get_last_lr`, no state) | yes | 1 |
| `get_last_lr()`, `state_dict()`, `load_state_dict()`, `last_epoch` | no | yes: `getLastLr()`, `stateDict()`, `loadStateDict()`, `lastEpoch()`; the state holds counters and rates, not the schedule's own settings | 1 |
| `MultiStepLR` | no | yes | 1 |
| `ExponentialLR` | no | yes | 1 |
| `CosineAnnealingLR` | no | yes | 1 |
| `CosineAnnealingWarmRestarts` | no | yes (whole epochs only) | 2 |
| `LinearLR` (warm-up) | no | yes | 1 |
| `ConstantLR` | no | yes | 2 |
| `LambdaLR` | no | yes (one function, or one per group) | 1 |
| `OneCycleLR` (also moves the momentum) | no | yes: cos and linear, three phases, momentum or beta1, a highest rate per group | 1 |
| `ReduceLROnPlateau` | no | yes: `step(value)`; one lowest rate for all groups | 1 |
| `SequentialLR`, `ChainedScheduler` | no | yes | 1 |
| `MultiplicativeLR`, `PolynomialLR` | no | yes | 3 |
| `step(epoch)` (deprecated in PyTorch), the constructor argument `last_epoch` | no | no: resume with `loadStateDict` | 3 |
| `CyclicLR` | no | no | 3 |

### Data (`torch.utils.data`)

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| `Dataset`, `TensorDataset` | yes | yes | 1 |
| `DataLoader`: `batch_size`, `shuffle` | yes (Java's random order, not PyTorch's) | yes, PyTorch's order | 1 |
| `DataLoader`: `drop_last` | no | yes | 1 |
| `DataLoader`: `collate_fn` | no (always stacks) | yes (`Tensor[]` in and out; default stacks) | 2 |
| `DataLoader`: `sampler`, `batch_sampler`, `generator` | no | yes (`DataLoader.builder`) | 2 |
| `DataLoader`: the same order as PyTorch for the same seed | no | yes: every epoch, and the generator ends where PyTorch's does (`tools/record_data_parity.py`); a sampler draws a whole pass at its start, PyTorch draws as it goes | 2 |
| `Subset`, `ConcatDataset`, `random_split` (sizes or shares) | no | yes, PyTorch's parts for a seed | 1 |
| `SequentialSampler`, `RandomSampler` (`replacement`, `num_samples`), `BatchSampler` | no | yes, PyTorch's orders | 2 |
| `SubsetRandomSampler`, `WeightedRandomSampler` | no | yes, PyTorch's picks | 2 |
| `IterableDataset`, `num_workers`, `pin_memory`, `DistributedSampler` | no | no | 3 |

### Saving and loading

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| A model's `state_dict` in a file (safetensors, 32-bit floats out; F16, BF16, F32, F64, I32, I64 in) | yes | yes | 1 |
| Reading a file written by Python's `safetensors` | yes (one file in the tests) | yes | 1 |
| Notes in the file (`__metadata__`) | read and dropped | read and written (`Safetensors.read`, `save(tensors, notes, file)`) | 2 |
| A training checkpoint: model, optimizer, schedule and counters in one file (`torch.save` of a dict) | no | yes: `Checkpoint.save/load`, a safetensors file with the tree as JSON in its notes; `tools/checkpoint.py` reads and writes it in Python and converts the optimizer state, and a run PyTorch saved goes on here with PyTorch's weights at every step (Adam+StepLR, NAdam+OneCycleLR, SGD+ReduceLROnPlateau) | 1 |
| Reading PyTorch's own `.pt` file (zip with pickle) | no | no (save from Python with `tools/checkpoint.py` instead) | 2 |

### Random numbers and training helpers

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| `torch.manual_seed`: the same numbers on every run | yes (Java's generator) | yes; the data side gets PyTorch's numbers, `randn`/`rand` still Java's | 1 |
| `torch.Generator` (its own stream of random numbers, PyTorch's numbers for a seed) | no | yes: mt19937, `randperm`, `randint`, int64 `random_`, `multinomial` as PyTorch's CPU code; no `randn`/`rand` from it yet | 2 |
| `clip_grad_norm_` before `optimizer.step()` | yes | yes | 1 |
| `clip_grad_value_` | no | no | 2 |
| A full training loop as an example (loader, schedule, clipping, checkpoint; no mixed precision) | partly: `Digits.java` cuts batches by hand | yes: `TrainLoop.java` (stopped and resumed, it ends with the numbers of a run that never stopped) | 1 |
<!-- optim:end -->
