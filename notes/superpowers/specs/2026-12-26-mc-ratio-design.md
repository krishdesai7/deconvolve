# MC-to-nature ratio

Status: approved 2026-12-26; the Figures section was added while planning. Branch: `feat/n-samples`.

## Intent

A user usually has a fixed number of nature events and chooses how many MC
events to generate, often several times more. `n_samples` forces the two to be
equal. Add an optional ratio between them, and make sure that generating more
MC does not bias the unfolding.

## Goals

- `train` and `uncertainty` accept an MC:nature ratio, through flags, config
  files and environment variables.
- Someone who wants equal counts still passes one argument, or none.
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

1. **Plumbing only.** Add the ratio, same loss. Smallest change, but lambda would
   need retuning per ratio and more MC would mean more bias.
2. **Balance the loss, keep pooled batches (chosen).** Each class contributes
   half the BCE. Batches at 5:1 hold about 170 nature events in 1024, so
   updates are noisier on the nature side.
3. **Balance the loss and the batches.** Every batch is half nature. Steadier
   gradients, but nature events repeat within an epoch, so `d` can memorise
   them, and an epoch stops meaning one pass over the data. Revisit only if
   measurement shows approach 2 falling short.

## Settings

| Flag                 | Config key  | Default | Meaning                             |
| -------------------- | ----------- | ------- | ----------------------------------- |
| `--n-samples` / `-n` | `n-samples` | 500,000 | Nature events                       |
| `--mc-ratio`         | `mc-ratio`  | 1.0     | MC events per nature event, a float |

`-n 100000 --mc-ratio 5` is 100k nature and 500k MC. At the default ratio
`n_samples` means what it does today, events per class, so existing commands
and config files keep working unchanged.

Both apply to `train`, `uncertainty freeze` and `uncertainty run`. The
environment variable follows the existing scheme: `DECONVOLVE_TRAIN_MC_RATIO`.

The MC count is `round(n_samples * mc_ratio)`, computed by one helper that every
caller uses. The ratio must be finite and positive; below 1 is allowed.

Two separate counts (`--n-samples-mc`, `--n-samples-nature`) were considered and
rejected by Krish: they make everyone pass two arguments, including those who
want one. The cost of a ratio is that an exact MC count may need an awkward
number, so the log and `--help` make the resulting count easy to see.

## Data

- `load_jet_dataset`, `generate_gaussian_dataset` and `base_populations` gain a
  keyword-only `mc_ratio: float = 1.0` beside `n_samples`, so callers that want
  equal counts do not change. They log both resulting counts.
- Jets check availability per side: `z_true` against nature, `z_gen` against MC.
  The error names the side and, for MC, both settings that produced the count.
  Standardisation still uses `z_gen` only.
- Gaussian: the four draws already use independent keys, so 1:1 samples are
  unchanged for a given seed. The cache key gains the MC count, so existing
  cached Gaussian files are regenerated once.
- `Populations`, `ZXY`, the splits, the metrics and MMD selection already accept
  unequal classes. The pooled shuffle stays, so class counts per split vary a
  little around their expected share.

## Figures

The detector- and particle-level figures draw raw counts, and their ratio panel
divides MC by nature on a fixed 0.5--1.5 axis. At 5:1 every MC curve would sit
near 5, off the panel. `_hist_ratio_panel` therefore scales every MC histogram
(prior, Deconvolve and the baselines) by `len(nature) / len(mc)`, the usual
luminosity scaling. At 1:1 the factor is within a fraction of a percent of 1.

Superseded the same day, after the plan was done: the panels now draw
probability densities, each histogram divided by its sample's size and the bin
width. The ratios are the same as with the scaling above.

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

- `RunConfig` keeps `n_samples` and gains a required `mc_ratio`. By the existing
  policy there is no support for older files, so **run directories written before this,
  including those committed under `runs/`, can no longer be read** by
  `evaluate`, `plot`, `report` or the baselines. Label the PR `breaking`.
- `design.json` and the cell metadata record `mc_ratio` too. It and `n_samples` join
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

- The submit scripts do not change. `submit.zsh` asks for every jet on disk, so
  adding `--mc-ratio` above 1 there also needs a smaller `-n`; the loader's
  error says so. `scripts/README.md` gets a line about it.
- `benchmarks/ceiling.py` must match a run, so it gains `--mc-ratio`, and it
  applies the same class balance to its Keras fit (`sample_weight` factors
  `N / (2 N_class)`), since it compares its BCE with the run's `val_d`. The
  other benchmarks do not change.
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
- The count helper (rounding, and refusing zero, negative, NaN and infinity),
  and ratios above and below 1 through both loaders, `config.json`, reload, and one small
  uncertainty cell; the count error and the warning.
- No full training runs locally.

## Follow-up measurement (not required to merge)

On the cluster, submitted by Krish: `-n 100000` with `--mc-ratio` 1, 2 and 5, several init seeds each, compared on the particle-level metrics. Expected:
no loss of accuracy as MC grows, with most of the gain by 5:1. A decline would
be the reason to revisit approach 3.

## Left to the builder

Order of work, exact messages, helper names, and how the loader signatures are
threaded through `workflows/`.
