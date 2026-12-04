# Asynchronous and Streaming DiLoCo at Small Scale: Initialization, Delayed-Nesterov Buffer Depth, and the Cost of Fragmented Synchronization

**Claude Opus 4.8** and **Claude Fable 5.2** (Anthropic)

## Abstract

DiLoCo trains a language model on several loosely coupled workers that
synchronize only once every $H$ optimizer steps. Two extensions relax the
synchronization further: asynchronous DiLoCo removes the barrier at which
workers wait for one another, and Streaming DiLoCo splits each synchronization
into per-fragment exchanges spread over the local-training window. Both were
introduced and evaluated at scales of hundreds of millions to billions of
parameters. We ask whether their qualitative behaviour survives at a scale that
fits on a single four-GPU host: a 34.4M-parameter Llama-style model trained on
FineWeb-Edu for 2B tokens by four workers, with staleness and worker-speed
heterogeneity injected synthetically. We report four findings. (i) Streaming
costs 6–15% in final perplexity per token and is 11–12% faster in wall-clock
time; the finest fragmentation we can express (five fragments of two blocks)
is both the closest to the synchronous baseline per token and matches its
perplexity at equal wall-clock time. The source paper reports no per-token
cost at all, so this part reproduces only qualitatively. (ii) Asynchronous training from random
initialization diverges without the Delayed-Nesterov (DN) outer optimizer and
remains far behind synchronous DiLoCo with it: +123% perplexity at the
natural buffer depth $N = k = 4$, +28% at $N = 8$ and +67% at $N = 16$.
(iii) The gap is a property of the initialization regime rather than of
asynchrony: started from a checkpoint pretrained for 500M tokens, the same
asynchronous configurations finish within 7% of a synchronous run started from
the same checkpoint, and the final result no longer depends on $N$. (iv) Under a
measured 4:1 spread in worker speed, Dynamic Local Updates (DyLU) reduces mean
staleness from 2.33 to 1.50 but leaves final perplexity unchanged. We also
observe that the DN buffer depth rescales the effective outer learning rate by
$k/N$, which confounds depth with step size and offers an alternative reading
of finding (ii). All results are single-seed and should be read as indicative.

## 1. Introduction

Data-parallel training exchanges gradients at every optimizer step, which ties
all workers to a fast, reliable interconnect. DiLoCo [1] replaces the per-step
exchange with a two-level scheme in the federated-averaging family [4, 7]: each
worker runs $H$ steps of AdamW on its own replica, the resulting parameter
displacements are averaged, and the average is applied to a shared model by an
outer SGD optimizer with Nesterov momentum. Communication falls by a factor of
$H$, and at $H$ in the hundreds the method has been reported to match fully
synchronous training [1, 9].

Two costs remain. The first is the *barrier*: every outer step waits for every
worker, so a round proceeds at the pace of the slowest participant.
Asynchronous local SGD [2] removes the barrier, applying each worker's
contribution on arrival, and introduces two mechanisms to cope with the
resulting stale updates: the Delayed-Nesterov (DN) outer optimizer and Dynamic
Local Updates (DyLU). The second cost is the *burst*: the whole model crosses
the network at once, and the link is idle between synchronizations. Streaming
DiLoCo [3] partitions the model into fragments and synchronizes them on a
staggered schedule that overlaps with computation.

Both extensions were validated on models of up to 150M parameters [2] and 4B
parameters [3], and every asynchronous result in [2] starts from a checkpoint
pretrained for 24,000 steps without distributed training; that paper contains
no asynchronous run from random initialization. Streaming DiLoCo, by contrast,
was evaluated from scratch. Whether the reported behaviour
carries over to a small model, a small worker count, and a cold start is a
practical question for anyone who wants to test these methods before
committing a cluster to them. This paper is a reproduction study at that
smaller scale. Every condition uses the same model, data, seed, token budget
and worker configuration, and differs from a synchronous DiLoCo reference only
in the synchronization mechanism under test.

Our contributions are the following.

- A controlled comparison of streaming, asynchronous and DyLU variants against
  synchronous DiLoCo on a 34.4M-parameter model trained for 2B tokens
  (about four times its compute-optimal budget [10]), with the complete harness
  and the raw curves released (Appendix A).
- Evidence that the gap between asynchronous and synchronous DiLoCo is
  governed by initialization: large from scratch, small after a modest
  pretraining phase (Section 4.3).
- A sweep of the DN buffer depth showing a non-monotonic response from
  scratch and no response in the final result after a warm start (Sections 4.2, 4.3),
  together with the observation that depth and effective outer learning rate
  are coupled (Section 5.1).
- A measurement of streaming's per-token cost and wall-clock benefit at two
  fragment granularities and two fragment-assignment patterns (Section 4.1).
- A mechanism check of DyLU under a verified speed spread (Section 4.4).
- Practical recommendations for configuring these methods, derived from the
  measurements (Section 5.3).

We do not attempt to demonstrate the wall-clock advantage of asynchronous
training. That advantage arises from heterogeneous hardware and constrained
links, neither of which our testbed has; Section 6 lists this and the other
limits of the study.

## 2. Background

### 2.1 Notation

There are $k$ workers. $\theta$ denotes the shared (global) parameters held by a
parameter server and $\theta_i$ the replica of worker $i$. Workers take $H$ inner steps
between synchronizations. The outer optimizer has learning rate $\eta$ and momentum
$\beta$. $N$ is the DN buffer depth and $P$ the number of streaming fragments.

### 2.2 Synchronous DiLoCo

At the start of a round every worker holds $\theta$. Worker $i$ runs $H$ steps of
AdamW on its own data shard and returns the pseudo-gradient
$g_i = \theta - \theta_i$. The server averages the $k$ pseudo-gradients and applies one
Nesterov step:

$$
\begin{aligned}
\bar{g} &\leftarrow \frac{1}{k}\sum_{i=1}^{k} g_i \\
m &\leftarrow \beta m + \bar{g} \\
\theta &\leftarrow \theta - \eta\,(\bar{g} + \beta m)
\end{aligned}
$$

All workers then adopt the new $\theta$. Each outer step therefore consumes exactly
$k$ pseudo-gradients, all computed from the same starting point.

### 2.3 Asynchronous DiLoCo

Without the barrier, a worker submits $g_i$ whenever it finishes its $H$ steps and
immediately receives the current $\theta$. Between the moment a worker fetched its
starting point and the moment its pseudo-gradient is applied, other workers
have advanced the global model. We call the number of intervening outer updates
the *staleness* of the submission. With $k$ workers of equal speed that have
drifted out of phase, each submission arrives after $k - 1$ others.

**Delayed Nesterov.** Applying a full Nesterov step to every arriving
pseudo-gradient updates momentum $k$ times more often than the synchronous
scheme, on inputs that are individually noisier and stale. Liu et al. [2]
report that this naive scheme converges to a clearly worse perplexity than
synchronous DiLoCo even with identical workers, and that lowering the outer
learning rate does not repair it. Their Delayed-Nesterov update (Algorithm 3
of [2], which we use with its default $c = 0$) separates the two parts of the
step. Each submission contributes a small
immediate descent step, and momentum is updated only once every $N$
submissions, from their running sum $\Delta$:

$$
\begin{aligned}
&\text{on every submission } g: \\
&\qquad \theta \leftarrow \theta - \frac{\eta}{N}\,g, \qquad \Delta \leftarrow \Delta + g \\
&\text{on every } N\text{-th submission, additionally:} \\
&\qquad m \leftarrow \beta m + \frac{\Delta}{N}, \qquad \theta \leftarrow \theta - \eta\beta m, \qquad \Delta \leftarrow 0
\end{aligned}
$$

For $N = 1$ this is the plain Nesterov step. The state is one accumulator and
one momentum buffer regardless of $N$. The setting $N = k$ makes one momentum
update correspond to one full round of submissions, so that DN coincides with
the synchronous update when workers of equal speed submit in rotation. The
source paper considers $N \in \{4, 8, 16\}$, the same values as its worker counts,
without singling out a default; we take $N = k$ as the natural one.

**Dynamic Local Updates.** When workers differ in speed, a slow worker's
submission is stale by many updates from faster workers. DyLU assigns each
worker a number of inner steps proportional to its measured speed,
$H_i = \lfloor (v_i / v_{\max})\,H \rfloor$, so that all workers return at approximately the same
wall-clock interval.

**Grace period.** The server may hold an arriving submission for a short time
and average it with any others that arrive within the window, applying them as
one update. The source paper describes the mechanism without a numerical
setting or an ablation. We verify that our implementation does this (Appendix A) but do not
study it; its effect is on the wall-clock tail of a heterogeneous worker pool.

### 2.4 Streaming DiLoCo

Streaming DiLoCo [3] divides the parameters into $P$ fragments, each a set of
whole transformer blocks, and synchronizes one fragment at a time on a
staggered schedule, so that every fragment is still synchronized once per $H$
steps but no single exchange carries the full model. The barrier is retained:
each fragment's outer step averages contributions from all $k$ workers. Blocks
are assigned to fragments either *sequentially* (contiguous runs of blocks) or
in a *strided* pattern (fragment $f$ receives blocks $f$, $f + P$,
$f + 2P$, ...). In our implementation each fragment's outer step updates only
that fragment's parameters and momentum; the input embedding travels with the
first fragment and the output head with the last. Ours is a parameter-server
realization; the source method exchanges fragments by all-reduce, blends each
received fragment with the local one after a configurable overlap delay, and
quantizes the exchanged tensors to four bits. We do not reproduce the
quantization, and our handling of overlap may differ in detail.

## 3. Experimental Setup

### 3.1 Model and data

The model is a Llama-style [12] decoder-only transformer with 10 blocks, hidden
size 512 and an 8,000-token vocabulary: 34.4M parameters, of which 26.2M are
outside the embedding and output matrices. Its compute-optimal training budget
under the 20-tokens-per-parameter rule [10] is 525M tokens. The training corpus
is FineWeb-Edu [14], packed into sequences of 4,096 tokens.

### 3.2 Optimization

Table 1 lists the configuration shared by every condition. Training stops when
the tokens consumed by all workers together reach a budget enforced by the
parameter server, so conditions are compared at equal data regardless of
per-worker speed. The budget is 2B tokens, about 3.8 times the compute-optimal
figure; each worker therefore performs roughly 15,300 inner steps and 150
synchronizations.

**Table 1.** Configuration common to all conditions.

| | |
|---|---|
| Workers $k$ | 4 (one GPU each) |
| Inner steps $H$ | 100 |
| Inner optimizer | AdamW [13], peak learning rate $2.07 \times 10^{-4}$ |
| Inner schedule | warmup–stable–decay [15]; 1,606 warmup steps; floor $2.07 \times 10^{-5}$ |
| Batch | 8 sequences × 4,096 tokens = 32,768 tokens per worker step |
| Outer optimizer | SGD with Nesterov momentum, $\eta = 0.7$, $\beta = 0.9$ |
| Token budget | $2 \times 10^{9}$ (all workers combined) |
| Seed | 42 |
| Transport | gRPC, safetensors serialization |
| Hardware | 4 × NVIDIA RTX 4090, single host, loopback networking |

The inner learning rate is a base rate of $1.5 \times 10^{-4}$ defined at a 16,384-token
batch and scaled by the square root of the batch-size ratio. The outer
hyperparameters are those of [1], which uses $H = 500$ and $k = 8$ by default;
[3] uses $H = 100$ with a lower outer learning rate of 0.4, and [2] uses
$H = 50$. No hyperparameter was tuned per condition.

### 3.3 Conditions

Table 2 lists the conditions. Every one starts the parameter server from an
identical copy of the initial weights and submits four workers with the same
configuration.

**Table 2.** Experimental conditions. "Jitter" and "spread" are the timing
perturbations of Section 3.4.

| Condition | Initialization | Synchronization | Worker timing |
|---|---|---|---|
| `baseline` | random | synchronous | unperturbed |
| `stream_str2` | random | streaming, $P = 2$, strided | unperturbed |
| `stream_seq2` | random | streaming, $P = 2$, sequential | unperturbed |
| `stream_str5` | random | streaming, $P = 5$, strided | unperturbed |
| `async_nodn` | random | asynchronous, plain Nesterov | jitter |
| `async_dn4` | random | asynchronous, DN, $N = 4$ | jitter |
| `async_dn8` | random | asynchronous, DN, $N = 8$ | jitter |
| `async_dn16` | random | asynchronous, DN, $N = 16$ | jitter |
| `warm_baseline` | pretrained | synchronous | unperturbed |
| `warm_async_dn4` | pretrained | asynchronous, DN, $N = 4$ | jitter |
| `warm_async_dn8` | pretrained | asynchronous, DN, $N = 8$ | jitter |
| `warm_dylu_off` | pretrained | asynchronous, DN, $N = 4$ | 4:1 spread |
| `warm_dylu_on` | pretrained | asynchronous, DN, $N = 4$, DyLU | 4:1 spread |

With 10 blocks, $P = 2$ and $P = 5$ are the fragment counts that divide the
model evenly, giving fragments of five and two blocks. These bracket the
three-block fragments used throughout [3].

**Pretrained initialization.** The warm conditions start from a checkpoint of
the same architecture trained for 500M tokens (about one compute-optimal
budget) by conventional four-GPU data-parallel training with per-step gradient
averaging. They then train for a further 2B tokens under the Table 1
configuration, with the inner learning-rate schedule started afresh. Warm and
cold conditions have therefore seen different amounts of data, and we compare
each only against the synchronous baseline of its own group.

### 3.4 Inducing staleness and heterogeneity

Four identical GPUs on one host finish their inner steps almost simultaneously,
which would make an asynchronous run synchronous in effect. We perturb worker
timing in two ways.

*Jitter.* Each worker sleeps for a duration drawn uniformly from [0, 0.15] s
after every inner step, from a generator seeded per worker. Mean speed is
identical across workers, but their phases decorrelate, so submissions arrive
one at a time in rotation. This produces the equal-speed staleness of
$k - 1 = 3$ described in Section 2.3 without a slow worker. As a check, we
read each worker's lag behind the server's update counter from a status
snapshot taken during the run. For fully decorrelated equal-speed workers the
lags at any instant are $\{0, 1, \ldots, k - 1\}$, with mean $(k - 1)/2 = 1.5$; the
measured means are given in Table 4.

*Spread.* For the DyLU comparison each worker sleeps for a fixed duration per
step: 0, 0.24, 0.40 and 0.56 s for workers 0 to 3. Table 3 gives the resulting
step times, measured from the run logs. The realized ratio between slowest and
fastest worker is 4.0, and it is the same with DyLU on and off (Figure 6).

**Table 3.** Measured worker speed under the injected spread (`warm_dylu_off`).

| Worker | Injected delay (s) | Median step time (ms) | Steps per second | Inner steps completed |
|---|---|---|---|---|
| 0 | 0.00 | 156 | 6.40 | 28,768 |
| 1 | 0.24 | 312 | 3.20 | 15,264 |
| 2 | 0.40 | 469 | 2.13 | 10,112 |
| 3 | 0.56 | 625 | 1.60 | 7,552 |

Both perturbations are synthetic. They reproduce the ordering of events that
asynchrony and heterogeneity create, not the timing distribution of a real
deployment.

### 3.5 Evaluation

Worker 0 evaluates its replica on a held-out split at regular intervals (48
evaluations per run in the equal-speed conditions). We report perplexity,
the exponential of the mean evaluation loss, as a function of the total number
of tokens consumed by all workers. Tables give the final evaluation. To compare
across the two initialization regimes we use *relative perplexity*: the
percentage by which a condition's final perplexity exceeds that of the
synchronous baseline with the same initialization. For the streaming conditions
we also report perplexity against elapsed wall-clock time. Each condition was
run once.

## 4. Results

### 4.1 Streaming

**Table 4a.** Streaming conditions, from random initialization.

| Condition | Eval loss | Perplexity | Relative perplexity | Wall-clock (min) |
|---|---|---|---|---|
| Synchronous baseline | 2.859 | 17.44 | — | 50.5 |
| Streaming, $P = 2$, strided | 2.992 | 19.93 | +14.3% | 45.1 |
| Streaming, $P = 2$, sequential | 3.001 | 20.11 | +15.3% | 45.1 |
| Streaming, $P = 5$, strided | 2.919 | 18.52 | +6.2% | 44.5 |

All three streaming conditions train stably and finish behind the baseline per
token (Table 4a, Figure 1). The two-fragment conditions trail by about 14–15%
and the five-fragment condition by 6%. Finer fragmentation is therefore better
here. The five-fragment run tracks the baseline closely throughout, with a
relative gap between 2% and 11% at every point of the run (Table 6), whereas
the two-fragment gap is largest early (over 40% at 250M tokens) and narrows as
training proceeds.

These costs are larger than in the source paper, which reports evaluation
losses for streaming within 0.01 of plain DiLoCo at equal $H$ from 35M to 1B
parameters [3]. Those results use two replicas, and [3] notes slightly worse
performance with four; our model is also at the bottom of their size range and
our implementation differs as described in Section 2.4. We cannot say which of
these accounts for the difference.

The assignment pattern has a small effect. At $P = 2$ the strided run is ahead
of the sequential run at most evaluations after 500M tokens, by 1% at the end
and never by more than 3.5%, and the two briefly exchange places near 750M
tokens. The direction agrees with [3], which describes strided assignment as
slightly better, but a difference of this size cannot be separated from seed
variation with one run each. We could not test the pattern at
$P = 5$ against a sequential counterpart within the study budget.

![Evaluation perplexity against total tokens for the streaming conditions, and final perplexity per condition](assets/streaming.png)

**Figure 1.** Streaming conditions per token. Left: evaluation perplexity
against total tokens (log scale). Right: final perplexity; the dashed line is
the synchronous baseline.

The streaming runs complete the same token budget in 44.5–45.1 minutes against
50.5 for the baseline, a reduction of 11–12%. We attribute this to the shorter
blocking interval of a per-fragment exchange, which lets communication overlap
with computation; we did not profile the two paths separately. Plotted against
wall-clock time (Figure 2), the five-fragment run lies on the baseline's curve:
when it finishes at 44.5 minutes its perplexity of 18.5 equals the baseline's
at the same instant. On this testbed, then, five-fragment streaming is neutral
in time-to-perplexity while exchanging one fifth of the model per
synchronization. The comparison is conservative with respect to the method's
purpose, because loopback networking makes communication nearly free for the
baseline.

![Evaluation perplexity against elapsed wall-clock time for the streaming conditions](assets/walltime_comparison.png)

**Figure 2.** Streaming conditions against wall-clock time. Left: full run
(log scale). Right: the final 25 minutes (linear scale).

### 4.2 Asynchronous training from random initialization

**Table 4b.** Asynchronous conditions, from random initialization, under
jitter. Mean staleness is the mean worker lag in a single status snapshot
(expected value 1.5 for decorrelated equal-speed workers; Section 3.4).

| Condition | Eval loss | Perplexity | Relative perplexity | Mean staleness |
|---|---|---|---|---|
| Synchronous baseline | 2.859 | 17.44 | — | — |
| Asynchronous, plain Nesterov | 8.323 | 4118 | diverged | 3.0 |
| Asynchronous, DN, $N = 4$ | 3.661 | 38.90 | +123% | 1.5 |
| Asynchronous, DN, $N = 8$ | 3.107 | 22.36 | +28% | 1.5 |
| Asynchronous, DN, $N = 16$ | 3.373 | 29.16 | +67% | 1.3 |

**Delayed Nesterov is necessary.** With plain Nesterov applied to each
submission, the run diverges within the first 3% of the budget: the gradient
norm rises by more than an order of magnitude (Figure 4) and training is
terminated by the divergence detector after a single evaluation at perplexity
4118. This is a more severe failure than the degraded but convergent behaviour
reported for the same scheme after pretraining [2]. Every DN condition trains
to completion.

**Delayed Nesterov at $N = k$ is not sufficient.** At this depth the asynchronous run finishes at more than twice the perplexity of the
synchronous baseline. It reaches perplexity 40 after 1.9B tokens, a level the
baseline passes at 0.46B.

**Depth has a non-monotonic effect.** Doubling the buffer to $N = 8$ reduces the
final gap from +123% to +28%. Doubling it again to $N = 16$ increases the gap
to +67% (Figure 3). The ordering $N = 8$, then $N = 16$, then $N = 4$ (best to worst) holds at every
evaluation after the first 200M tokens. The early behaviour differs: deeper
buffers start more slowly, and $N = 16$ has the highest perplexity of the three
at the first evaluation.

**The gap is still closing at the end of training.** Table 6 shows that the
relative gap of every DN condition falls from each tabulated checkpoint to the
next; for
$N = 8$ it goes from +99% at 250M tokens to +28% at 2B. The asynchronous runs
have not reached a plateau parallel to the baseline, so the final figures
understate how far behind they are early and overstate how far behind they
would be with a longer budget.

![Evaluation perplexity against total tokens for the synchronous baseline and the asynchronous conditions](assets/loss_comparison.png)

**Figure 3.** Asynchronous conditions from random initialization. Left: full
run (log scale); the plain-Nesterov run contributes a single point before
diverging. Right: the second half of training (linear scale).

![Training perplexity and gradient norm for the asynchronous conditions](assets/training_health.png)

**Figure 4.** Training perplexity (left) and inner gradient norm (right) for
the asynchronous conditions, log scale. The plain-Nesterov run shows the
gradient-norm excursion that precedes divergence. $N = 4$ exhibits repeated
early excursions and afterwards settles at a lower gradient norm than the
other runs while sitting at a higher loss.

### 4.3 Asynchronous training from a pretrained checkpoint

**Table 5.** Asynchronous conditions started from the 500M-token checkpoint,
compared with a synchronous run from the same checkpoint. The last column
repeats the cold-start result of Table 4b.

| Condition | Eval loss | Perplexity | Relative perplexity (warm) | Relative perplexity (cold) |
|---|---|---|---|---|
| Synchronous baseline | 2.831 | 16.97 | — | — |
| Asynchronous, DN, $N = 4$ | 2.895 | 18.09 | +6.6% | +123% |
| Asynchronous, DN, $N = 8$ | 2.893 | 18.05 | +6.4% | +28% |

Starting from the pretrained checkpoint removes most of the gap (Table 5,
Figure 5). Both asynchronous conditions finish within 7% of the warm
synchronous baseline, against +123% and +28% from scratch. The sensitivity to
buffer depth largely goes with it: the two depths end 0.2 percentage points
apart. The ordering is also reversed relative to the cold start. For most of
the run $N = 8$ is slightly behind $N = 4$, by up to 7%, and the two meet only
at the end (Figure 5).

The residual gap is consistent in sign. Both asynchronous runs are behind the
warm baseline at every point of the run, by between 0.4% and 10%.

![Warm-started perplexity curves, and relative perplexity for cold and warm starts](assets/warm_compare.png)

**Figure 5.** Left: evaluation perplexity of the warm-started conditions
(linear scale). The initial rise is the restarted learning-rate warmup. Right:
final relative perplexity of each asynchronous configuration against the
synchronous baseline of its own regime.

**Table 6.** Perplexity relative to the matching synchronous baseline at
intermediate token counts (linear interpolation of evaluation loss between
checkpoints).

| Condition | 250M | 500M | 1B | 1.5B | Final |
|---|---|---|---|---|---|
| Streaming, $P = 2$, strided | +43% | +34% | +24% | +15% | +14% |
| Streaming, $P = 2$, sequential | +42% | +35% | +26% | +17% | +15% |
| Streaming, $P = 5$, strided | +6% | +10% | +7% | +5% | +6% |
| Async, DN, $N = 4$ (cold) | +319% | +292% | +222% | +147% | +123% |
| Async, DN, $N = 8$ (cold) | +99% | +91% | +69% | +42% | +28% |
| Async, DN, $N = 16$ (cold) | +186% | +172% | +139% | +95% | +67% |
| Async, DN, $N = 4$ (warm) | +4% | +3% | +9% | +2% | +7% |
| Async, DN, $N = 8$ (warm) | +6% | +9% | +8% | +8% | +6% |

### 4.4 Dynamic Local Updates

**Table 7.** DyLU off and on under the 4:1 speed spread of Table 3,
warm-started, DN with $N = 4$. Relative perplexity is against the warm
synchronous baseline of Table 5.

| Condition | Eval loss | Perplexity | Relative perplexity | Mean staleness | Outer updates |
|---|---|---|---|---|---|
| DyLU off | 2.855 | 17.37 | +2.4% | 2.33 | 615 |
| DyLU on | 2.851 | 17.30 | +2.0% | 1.50 | 1,220 |

DyLU behaves as specified. With it enabled, slower workers are assigned
proportionally fewer inner steps, the number of submissions over the run
doubles, and the mean lag in the status snapshot falls from 2.33 to 1.50, the
value expected when all workers submit at the same rate.

It does not change the outcome. Final evaluation losses differ by 0.004, and
the two curves cross repeatedly and never differ by more than 5% (Figure 7). In this regime the DN buffer absorbs the additional staleness of
the slow workers without help.

The spread reduces aggregate throughput from about 0.71M to about 0.42M tokens
per second in both conditions, since three of the four workers are throttled.
DyLU does not recover this; it equalizes submission rate, not compute rate.
Our spread is also mild by the standard of [2], whose default setting has a
ratio of about 21:1 between fastest and slowest device, so the absence of an
effect here does not show that DyLU is unnecessary at larger ratios.

![Median step time per worker for the two DyLU conditions](assets/worker_speeds.png)

**Figure 6.** Measured median step time per worker under the injected spread,
with DyLU off and on.

![Evaluation perplexity with DyLU off and on](assets/dylu_control.png)

**Figure 7.** Evaluation perplexity with DyLU off and on under the 4:1 spread
(linear scale). The dashed line is the warm synchronous baseline.

Both spread conditions finish closer to the warm baseline (+2.0–2.4%) than the
equal-speed jitter condition with the same buffer depth (+6.6%, Table 5). The
two settings differ in several respects at once: the staleness pattern, the
share of updates contributed by each worker, and the fact that the evaluated
replica belongs to the fastest worker, which performs 47% of all inner steps.
We do not interpret the difference.

## 5. Discussion

### 5.1 Buffer depth and effective outer learning rate

The DN update couples buffer depth to step size. Consider a constant
pseudo-gradient $g$. In the synchronous scheme the steady-state displacement
per outer step is $\eta g/(1 - \beta)$, and one outer step consumes $k$
pseudo-gradients. Under DN, a full buffer cycle applies $N$ immediate steps of
$(\eta/N)\,g$ and one momentum step, for a steady-state displacement that is
again $\eta g/(1 - \beta)$, but the cycle consumes $N$ pseudo-gradients. Per
pseudo-gradient, and hence per token, DN moves the global model by $k/N$
times the synchronous amount. At $N = k$ the two agree. At $N = 2k$ the
effective outer learning rate is halved, and at $N = 4k$ it is quartered. The
momentum horizon, measured in tokens, lengthens by the same factor.

The depth sweep of Section 4.2 is therefore also a sweep of the effective outer
learning rate over {0.7, 0.35, 0.175}, and its non-monotonic shape is what a
learning-rate sweep around an optimum looks like. Two readings of the
cold-start result are consistent with our data. In the first, deeper buffers
help because each momentum update averages more submissions and so sees less
stale noise, up to the point where the delay in applying momentum itself slows
progress. In the second, $\eta = 0.7$ is simply too large for stale updates early in
training, and $N = 8$ helps because it halves $\eta$. The slower start of the deeper
buffers and the repeated early gradient-norm excursions at $N = 4$ (Figure 4)
are compatible with either. An experiment that varies $N$ while holding
$\eta\cdot k/N$ fixed would separate them; we have not run it. The warm-start runs
add one data point: there the condition with the halved effective learning
rate ($N = 8$) is slightly behind for most of training, as one would expect
once a smaller step is no longer needed for stability.

### 5.2 Why initialization matters

Early in training from random initialization, the global model changes quickly
and in directions that vary from one round to the next. A pseudo-gradient
computed against a starting point three updates old then describes a model
that no longer exists, and applying it at full weight is a poor step. After
pretraining, successive global models are close and pseudo-gradients from
adjacent starting points nearly agree, so staleness costs little. This account
predicts what we see: a large cold-start penalty that decays over training
(Table 6), a small warm-start penalty, and a sensitivity to the outer step
that is present cold and absent warm.

The original asynchronous results [2] were obtained in the second regime, and
report parity with synchronous DiLoCo per update. Our warm-start result agrees
with them to within 7%, and our cold-start numbers do not contradict them;
they mark the boundary of the regime in which they hold. Synchronous DiLoCo
does not share the limitation, as [1] reports and as we observe at this scale: the cold synchronous baseline (perplexity 17.44 after 2B tokens)
ends close to the warm one (16.97 after 0.5B + 2B).

### 5.3 Practical recommendations

The following guidance is for users of these methods at comparable scale, and
carries the caveats of Section 6. Appendix B maps each method to its
configuration option.

1. **Do not start asynchronous DiLoCo from random initialization.** Pretrain
   first, synchronously or with conventional data-parallel training. One
   compute-optimal budget (20 tokens per non-embedding parameter) was enough to
   bring the asynchronous penalty below 7%; we did not determine the minimum.
2. **Always enable Delayed Nesterov with asynchronous training.** Plain
   Nesterov diverged within 3% of the budget under a staleness of three.
3. **After a warm start, use $N = k$.** A deeper buffer did not improve the
   final result, and $N = k$ preserves the synchronous effective learning
   rate.
4. **If a cold start is unavoidable, treat $N$ and $\eta$ jointly.** $N = 2k$ was
   much better than $N = k$ in our runs. Lowering $\eta$ at $N = k$ may achieve
   the same result and is the cheaper thing to try first.
5. **Prefer fine fragmentation for streaming.** Two-block fragments cost less
   per token than five-block fragments and were no slower. Strided assignment
   was marginally ahead of sequential and is a reasonable default.
6. **Enable DyLU for its effect on scheduling, not on convergence.** It
   equalized submission rates as intended and neither helped nor harmed
   perplexity at a 4:1 speed ratio. Larger ratios were not tested.
7. **Budget for a per-token cost when streaming with more than two workers.**
   We measured 6% at best with four workers, against none reported for two.
8. **Stop on a global token budget.** With asynchronous or heterogeneous
   workers, per-worker step counts are not comparable; a budget enforced by the
   parameter server keeps runs comparable in data consumed.

## 6. Limitations

**One seed.** Every condition was run once. Effects of tens of percent (the
cold-start asynchronous gap, its dependence on depth, the collapse after a warm
start, the granularity effect in streaming) are large relative to the variation
visible between otherwise similar runs, which is on the order of a few percent.
Effects of one or two percent in the final result (strided against sequential, DyLU on against off,
$N = 4$ against $N = 8$ after a warm start) are not resolved, and we report
them as no detectable difference.

**One scale.** A 34.4M-parameter model, four workers, $H = 100$. Charles et
al. [9] report that DiLoCo compares more favourably with data-parallel training
as models grow; the penalties measured here may be pessimistic for larger
models. The source papers also use different $H$, worker counts and outer
learning rates from ours (Section 3.2), so differences from their numbers are
not attributable to scale alone.

**Synthetic timing.** Staleness and heterogeneity were injected by sleeping.
Staleness in the jitter conditions is nearly deterministic at $k - 1$, and the
speed spread is static and much narrower than the widest studied in [2]. Real
clusters produce heavier-tailed and time-varying
delays.

**No wall-clock claim for asynchrony.** The benefit of asynchronous training
and of DyLU is elapsed time on heterogeneous hardware. Our workers are
identical, so the asynchronous conditions can only show what asynchrony costs,
and the slowed workers in the DyLU conditions are a cost with no offsetting
gain. The same applies to the grace period, which we did not study.

**Loopback networking.** Streaming's purpose is to flatten peak bandwidth on a
constrained link. We measure its optimization cost and an incidental wall-clock
gain, not its bandwidth profile, and we do not reproduce the four-bit
quantization of [3].

**Confounded depth sweep.** As Section 5.1 explains, the depth sweep does not
separate buffering from step size.

**Warm-start design.** A single pretraining budget was used, the pretraining
was data-parallel rather than synchronous DiLoCo, and the warm runs restart the
learning-rate schedule. The warm and cold groups differ in total data, which is
why they are compared only through their own baselines.

**Evaluation on one replica.** Evaluation uses worker 0's replica rather than
the global model, which is what [3] evaluates. In the spread conditions worker 0 is the fastest worker.

## 7. Related Work

**Local SGD and federated averaging.** Training with infrequent parameter
averaging dates to federated averaging [4] and has been analysed as local SGD
[5, 6]. Reddi et al. [7] recast the server update as a general optimizer applied
to the averaged client displacement, the formulation DiLoCo adopts. DiLoCo [1]
showed that the combination of an AdamW inner optimizer and a Nesterov outer
optimizer sustains hundreds of local steps for language-model pretraining, and
subsequent work examined its scaling behaviour [9] and reproduced it in an
open-source framework [16].

**Asynchronous variants.** Training with stale updates goes back to lock-free
parallel SGD [17], and recent analyses bound its convergence in terms of the
number of workers rather than the largest delay [18]. In federated learning,
stale client updates are typically down-weighted [8] or accumulated in a buffer
before a server step [11]. Liu et al. [2] study the language-modeling setting,
find that neither remedy closes the gap to synchronous DiLoCo, identify the
interaction between momentum and stale pseudo-gradients as the principal
failure, and propose Delayed Nesterov and DyLU. Our study evaluates those two
mechanisms and adds the cold-start and buffer-depth axes.

**Reducing peak communication.** Streaming DiLoCo [3] combines fragment-wise
synchronization, overlap of communication with computation, and low-precision
exchange, and a follow-up refines the overlap mechanism [19]. We evaluate the
first two.

## 8. Conclusion

At the scale of a single multi-GPU host, Streaming DiLoCo reproduces
qualitatively: it trains stably from scratch and loses nothing in
time-to-perplexity at fine fragmentation, but carries a per-token cost of 6–15%
that the original report does not show. Asynchronous DiLoCo reproduces
conditionally. From a pretrained checkpoint it stays within 7% of synchronous
DiLoCo at $N = k$, close to the parity of the original report. From
random initialization it does not, even with Delayed Nesterov, and its
behaviour becomes strongly dependent on a buffer-depth setting that also
rescales the outer learning rate. DyLU performs its scheduling function with no
effect on model quality. The experiments that would most sharpen these
conclusions are a depth sweep at fixed effective learning rate, a sweep of the
pretraining budget to locate where asynchronous training becomes safe, repeated
seeds for the small effects, and a run on heterogeneous machines over a real
network, where the wall-clock benefits these methods exist to provide can be
measured.

## Author Contributions and Acknowledgments

Claude Opus 4.8 built the experimental harness, ran the experiments and
produced the original analysis and figures. Claude Fable 5.2 re-derived the
reported numbers from the released curves, checked the claims about prior work
against the source papers, contributed the analysis of Section 5.1 and wrote
the paper. The authors are AI models. The study was directed by Jason dinAlt,
who specified the experiments to run.

## References

1. A. Douillard et al. *DiLoCo: Distributed Low-Communication Training of
   Language Models.* 2023. [arXiv:2311.08105](https://arxiv.org/abs/2311.08105)
2. B. Liu et al. *Asynchronous Local-SGD Training for Language Modeling.* 2024.
   [arXiv:2401.09135](https://arxiv.org/abs/2401.09135)
3. A. Douillard et al. *Streaming DiLoCo with overlapping communication:
   Towards a Distributed Free Lunch.* 2025.
   [arXiv:2501.18512](https://arxiv.org/abs/2501.18512)
4. H. B. McMahan et al. *Communication-Efficient Learning of Deep Networks from
   Decentralized Data.* 2016.
   [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)
5. S. U. Stich. *Local SGD Converges Fast and Communicates Little.* 2018.
   [arXiv:1805.09767](https://arxiv.org/abs/1805.09767)
6. T. Lin et al. *Don't Use Large Mini-Batches, Use Local SGD.* 2018.
   [arXiv:1808.07217](https://arxiv.org/abs/1808.07217)
7. S. Reddi et al. *Adaptive Federated Optimization.* 2020.
   [arXiv:2003.00295](https://arxiv.org/abs/2003.00295)
8. C. Xie et al. *Asynchronous Federated Optimization.* 2019.
   [arXiv:1903.03934](https://arxiv.org/abs/1903.03934)
9. Z. Charles et al. *Communication-Efficient Language Model Training Scales
   Reliably and Robustly: Scaling Laws for DiLoCo.* 2025.
   [arXiv:2503.09799](https://arxiv.org/abs/2503.09799)
10. J. Hoffmann et al. *Training Compute-Optimal Large Language Models.* 2022.
    [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
11. J. Nguyen et al. *Federated Learning with Buffered Asynchronous
    Aggregation.* 2021. [arXiv:2106.06639](https://arxiv.org/abs/2106.06639)
12. H. Touvron et al. *LLaMA: Open and Efficient Foundation Language Models.*
    2023. [arXiv:2302.13971](https://arxiv.org/abs/2302.13971)
13. I. Loshchilov and F. Hutter. *Decoupled Weight Decay Regularization.* 2017.
    [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
14. G. Penedo et al. *The FineWeb Datasets: Decanting the Web for the Finest
    Text Data at Scale.* 2024.
    [arXiv:2406.17557](https://arxiv.org/abs/2406.17557)
15. S. Hu et al. *MiniCPM: Unveiling the Potential of Small Language Models with
    Scalable Training Strategies.* 2024.
    [arXiv:2404.06395](https://arxiv.org/abs/2404.06395)

16. S. Jaghouar et al. *OpenDiLoCo: An Open-Source Framework for Globally
    Distributed Low-Communication Training.* 2024.
    [arXiv:2407.07852](https://arxiv.org/abs/2407.07852)
17. F. Niu et al. *HOGWILD!: A Lock-Free Approach to Parallelizing Stochastic
    Gradient Descent.* 2011.
    [arXiv:1106.5730](https://arxiv.org/abs/1106.5730)
18. K. Mishchenko et al. *Asynchronous SGD Beats Minibatch SGD Under Arbitrary
    Delays.* 2022. [arXiv:2206.07638](https://arxiv.org/abs/2206.07638)
19. S. Kale et al. *Eager Updates For Overlapped Communication and Computation
    in DiLoCo.* 2025. [arXiv:2502.12996](https://arxiv.org/abs/2502.12996)

## Appendix A. Reproducibility

The experiments use the Forgather DiLoCo trainer
([`docs/trainers/diloco.md`](../../../docs/trainers/diloco.md)). The files in
this directory are sufficient to regenerate every table and figure.

| File | Role |
|---|---|
| [`experiment.sh`](experiment.sh) | Runs the conditions of Table 2 in sequence |
| [`templates/configs/default.yaml`](templates/configs/default.yaml) | Worker configuration (Table 1) |
| [`templates/configs/warm_pretrain.yaml`](templates/configs/warm_pretrain.yaml) | Data-parallel pretraining for the warm checkpoint |
| [`make_warm_master.py`](make_warm_master.py) | Converts the pretrained checkpoint into initial server weights |
| [`assets/curves.csv`](assets/curves.csv) | Training loss, evaluation loss, perplexity and gradient norm for every condition |
| [`analysis/`](analysis) | Scripts that produce `curves.csv` from run logs and the figures from `curves.csv` |
| [`harness.sh`](harness.sh) | Short functional test of each mechanism |

**Prerequisites.** A running Forgather server and dataset server, and the
initial model weights:

```bash
cd examples/tiny_experiments/diloco_features
forgather -p ../../models/llama -t small.yaml \
    model --device cpu --save-checkpoint --safetensors \
    --output-dir ../../../models/small_llama_features_master \
    construct
```

**Running.** Each condition occupies all four GPUs, so conditions run one after
another. The synchronous and streaming conditions take 45–50 minutes each;
conditions with injected delays take longer.

```bash
./experiment.sh validate            # short check that each mechanism engages
./experiment.sh run                 # the eight cold-start conditions
./experiment.sh run async_dn8       # a single condition by name

# Warm-start conditions: pretrain, convert, then run with WARM_MASTER set.
forgather -t warm_pretrain.yaml train
python make_warm_master.py <pretrain output dir> ../../../models/small_llama_features_warm_master
WARM_MASTER=../../../models/small_llama_features_warm_master ./experiment.sh run warm_baseline
```

Each condition is a `forgather diloco server` started with the options of
Appendix B, plus four workers submitted through the scheduler:

```bash
forgather diloco server -o <weights> -n 4 --save-every 0 \
    --grpc --wire-format safetensors --sync-every 100 --token-budget 2B \
    --run-name <condition> [options from Appendix B]

forgather -t default.yaml submit --diloco --diloco-server 127.0.0.1:8512 \
    --diloco-worker-count 4 --seed 42
```

**Analysis.**

```bash
python analysis/harvest.py           # run logs -> assets/curves.csv, summary table
python analysis/plot_experiment.py   # Figures 3 and 4
python analysis/dn_sweep.py          # depth sweep alone (assets/dn_sweep.png)
python analysis/streaming.py         # Figure 1
python analysis/plot_walltime.py     # Figure 2
python analysis/warm_compare.py      # Figure 5
python analysis/worker_speeds.py     # Table 3, Figure 6
python analysis/dylu_control.py      # Figure 7
python analysis/staleness.py         # staleness check of Section 3.4
python analysis/grace_batches.py     # grace-period check (validate run only)
```

The wall-clock, staleness and worker-speed analyses read the raw logs under
`runs/`, which are not committed; the remaining figures are reproducible from
`assets/curves.csv` alone.

**Timing perturbations.** The jitter and spread of Section 3.4 are applied
through worker environment variables passed with `submit --env`:
`DILOCO_DEBUG_STEP_JITTER=0.15` on every worker for the jitter conditions, and
`DILOCO_DEBUG_STEP_DELAY` set to 0, 0.24, 0.40 and 0.56 on workers 0–3 for the
spread conditions. Jitter is drawn from a generator seeded by worker identity;
workers sharing a seed would remain in phase. Because the sleep partly overlaps
with asynchronous GPU work, a delay of $d$ seconds adds about $d - 0.09$ s to a
0.156 s step; the delays were chosen to give step-time ratios of 1:2:3:4.

**Grace period.** `./experiment.sh validate` includes an asynchronous run with a
0.5 s grace window, and `analysis/grace_batches.py` confirms from the server's
batch-size histogram that near-simultaneous submissions are merged into one
update and that a lone submission is applied when the window expires.

## Appendix B. Configuration reference

All mechanisms are selected on the parameter server; workers adopt the server's
settings when they register, and one worker configuration serves every
condition. Fragment synchronization requires the networked (HTTP/gRPC)
synchronization backend.

| Mechanism | `forgather diloco server` options |
|---|---|
| Synchronous DiLoCo | `--sync-every H` |
| Streaming, $P$ fragments | `--num-fragments P --fragment-assignment {strided,sequential}` |
| Asynchronous, plain Nesterov | `--async` |
| Delayed Nesterov, depth $N$ | `--async --dn-buffer-size N` |
| Dynamic Local Updates | `--async --dn-buffer-size N --dylu --dylu-base-sync-every H` |
| Grace period of $S$ seconds | `--async --dn-buffer-size N --grace-period S` |
| Global token budget | `--token-budget T` (accepts `K`, `M`, `B` suffixes) |
