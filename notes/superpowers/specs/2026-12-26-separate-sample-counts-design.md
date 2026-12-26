# Separate MC and nature sample counts

Status: awaiting approval. Branch: `feat/n-samples`.

## Intent

A user usually has a fixed number of nature events and chooses how many MC
events to generate, often several times more. `n_samples` forces the two to be
equal. Replace it with two settings, and make sure that generating more MC
never makes the unfolding worse.

## Goals

- `train` and `uncertainty` take the MC and nature counts separately, through
  flags, config files and environment variables.
- The MC:nature ratio does not change what is being optimised. In particular
  `lambda_dispersion` means the same thing at every ratio.
- Runs at 1:1 stay statistically equivalent to today's.
- A run that cannot work fails before training, with a message naming the counts.

Non-goals: stratified batches or splits, retuning `lambda_dispersion` or the
learning rates, choosing an MC count for the user, changing the OmniFold or IBU
algorithms.

Anti-goal: a run that finishes and looks normal but is wrong because of its
counts.

## Why the loss has to change

The BCE is averaged over the pooled batch, so with nature fraction `pi` it is
`pi * mean_nature + (1 - pi) * mean_mc`. At an optimal `d`, `g` minimises a
`pi`-weighted Jensen-Shannon divergence. That has the right minimum for every
`pi`, but near it the divergence scales as `pi * (1 - pi)`, while
`lambda_dispersion * Var(w)` does not scale at all. The penalty is therefore
stronger, relative to the signal, by `1 / (4 pi (1 - pi))`: 1.8x at 5:1, 3x at
10:1, 26x at 100:1.

Solved numerically for a smeared 1D Gaussian (optimal `d`, infinite statistics,
lambda = 0.015), as the fraction of the true mean shift recovered:

| MC:nature | Pooled (today) | Balanced |
| --------- | -------------- | -------- |
| 1:1       | 0.85           | 0.85     |
| 2:1       | 0.84           | 0.85     |
| 10:1      | 0.67           | 0.85     |
| 100:1     | 0.20           | 0.85     |

With lambda = 0 every ratio recovers 1.00, so the penalty is the whole effect.

Extra MC is still worth having after balancing: the statistical variance goes
roughly as `1/N_nature + 1/N_mc`, so 100k nature with 500k MC has about 0.77 of
the error of 100k with 100k. Balancing changes how much each event counts, not
how many are used.

## Approaches

1. **Plumbing only.** Two counts, same loss. Smallest change, but lambda would
   need retuning per ratio and more MC would mean more bias.
2. **Balance the loss, keep pooled batches (chosen).** Each class contributes
   half the BCE. Batches at 5:1 hold about 170 nature events in 1024, so
   updates are noisier on the nature side.
3. **Balance the loss and the batches.** Every batch is half nature. Steadier
   gradients, but nature events repeat within an epoch, so `d` can memorise
   them, and an epoch stops meaning one pass over the data. Revisit only if
   measurement shows approach 2 falling short.

## Settings

| Flag                 | Config key         | Default |
| -------------------- | ------------------ | ------- |
| `--n-samples-mc`     | `n-samples-mc`     | 500,000 |
| `--n-samples-nature` | `n-samples-nature` | 500,000 |

They apply to `train`, `uncertainty freeze` and `uncertainty run`. Environment
variables follow the existing scheme, e.g. `DECONVOLVE_TRAIN_N_SAMPLES_MC`.

`--n-samples`/`-n` is **removed**, not kept as a shorthand for both. A shorthand
raises precedence questions across the config layers (a project file's
`n-samples` against the environment's `N_SAMPLES_MC`) that no rule makes
obvious. An old flag or config key is an error. An old environment variable is
ignored silently, as for any unknown `DECONVOLVE_*` name, so the changelog says so.

## Data

- `load_jet_dataset`, `generate_gaussian_dataset`, `_draw_gaussian` and
  `base_populations` take `n_samples_mc` and `n_samples_nature`. They are
  **keyword-only** everywhere: two adjacent integers are too easy to swap.
- Jets check availability per side: `z_true` against nature, `z_gen` against MC.
  The error names the side. Standardisation still uses `z_gen` only.
- Gaussian: the four draws already use independent keys, so 1:1 samples are
  unchanged for a given seed. The cache key holds both counts, so existing
  cached Gaussian files are regenerated once.
- `Populations`, `ZXY`, the splits, the metrics and MMD selection already accept
  unequal classes. The pooled shuffle stays, so class counts per split vary a
  little around their expected share.

## Loss

`bce_sums` returns four sums, laid out like `critic_sums`: nature loss, nature
weight, MC loss, MC weight. `bce_from_sums` returns

    0.5 * nature_loss / (nature_weight + EPS) + 0.5 * mc_loss / (mc_weight + EPS)

and its `n_sums` becomes 4. Training applies it per batch and validation once
per split, through the existing `ObjectiveFns` path. Consequences:

- An uninformative `d` still scores `ln 2` at any ratio, so `losses.pdf`'s
  reference line and axis stay correct.
- 1:1 runs change slightly, not bit-identically: a batch's class mix fluctuates
  around half (about 3%), and that fluctuation no longer reaches the loss.
- `normalize_weights`, `weight_dispersion` and the Wasserstein critic loss do
  not change. The critic gap is already a difference of per-class means.
- The gradient penalty still averages over all rows. It constrains the critic
  on the support and estimates nothing about either class.

Per-class batch means were chosen over fixed factors `N / (2 N_class)` computed
from the split. Both agree on average, but the batch means need no extra
constants and do not let one lone nature event carry a large weight.

## Too few events

Checked at the start of `engine.train`, so every caller is covered:

- **Error** if any split has fewer than 2 events of either class. MMD divides by
  `n * (n - 1)`; with one nature event it is NaN, and `argmin` then silently
  restores epoch 1. The message lists the class counts per split.
- **Warning** if a training batch is expected to hold fewer than 5 events of
  either class. Below that, some batches have none of that class, and the
  balance above no longer holds on average.

Anything else is the user's decision.

## Records

- `RunConfig` replaces `n_samples` with the two fields. By the existing policy
  there is no support for older files, so **run directories written before this,
  including those committed under `runs/`, can no longer be read** by
  `evaluate`, `plot`, `report` or the baselines. Label the PR `breaking`.
- `design.json` and the cell metadata record both counts. Both join
  `_SHARED_SETTINGS_KEYS`, so `collect` refuses a grid whose cells used
  different counts. An old `design.json` is refused by the existing
  completeness check.
- `n_eval` still comes out of the MC count only.

## Baselines

- **IBU**: no change. It works on bin counts and normalises its weights.
- **OmniFold** (0.1.36, as locked): no change. Its classifiers also see unequal
  classes, but the ratio enters `f / (1 - f)` as a constant factor, there is no
  weight penalty for it to compete with, and the worker normalises the final
  weights to mean one.
- Both log both counts.

## Scripts, benchmarks, docs

- `submit.zsh` clamps each side to what is on disk; `submit_hparam.zsh` and
  `submit_uncertainty.zsh` pass both flags. Defaults stay 1:1.
- `benchmarks/ceiling.py` must match a run, so it takes both counts, and it
  applies the same class balance to its Keras fit (`sample_weight` factors
  `N / (2 N_class)`), since it compares its BCE with the run's `val_d`. The
  other benchmarks keep one count and pass it for both.
- Update the README, `docs/user-guide/{cli,configuration}.md`,
  `notes/agent/{cli-and-running,training-loop}.md`, `benchmarks/README.md` and
  the loss line in `CLAUDE.md`.

## Testing

- **Ratio invariance**, the main test: repeating every MC row k times leaves the
  loss, `d`'s gradient, and `g`'s gradient with the dispersion penalty on,
  unchanged to float32 tolerance.
- `ln 2` for a constant `d` at an unequal ratio; a batch missing one class gives
  a finite loss and gradient; padded and summed batches match one pass.
- Existing BCE tests that pin the pooled mean are rewritten to the new formula.
- Unequal counts through both loaders, `config.json`, reload, and one small
  uncertainty cell; the count error and the warning.
- No full training runs locally.

## Follow-up measurement (not required to merge)

On the cluster, submitted by Krish: nature fixed at 100k, MC at 100k, 200k and
500k, several init seeds each, compared on the particle-level metrics. Expected:
no loss of accuracy as MC grows, with most of the gain by 5:1. A decline would
be the reason to revisit approach 3.

## Left to the builder

Order of work, exact messages, helper names, and how the loader signatures are
threaded through `workflows/`.
