# Particle submarine: terrain-based navigation with a bootstrap particle filter

Handoff notes for continuing this project. Read this file first.

## Goal

An example application of `WeightedSampling.jl` for a presentation (built with
reveal.js). A submarine navigates using only an altimeter (altitude above the
sea floor) and a known terrain map. Its initial position is very uncertain.
A bootstrap particle filter recovers the position over time.

Deliverables (all written to `plots/` for use in the slides):

1. `terrain_trajectories.gif` / `.mp4`: an animation of 7 trajectories
   simulated from the prior model, each in its own colour, unfolding over a
   contour map of the terrain. The ground truth is crimson. The final frame
   is saved as `terrain_trajectories.png`.
2. `particle_filter.gif` and `particle_filter.mp4`: an animation of the
   filtering distribution over time. Each frame shows the particle cloud, the
   true path and position, and the posterior mean.

## Model

- State `x = (p, v)` with position `p ∈ ℝ²` (km) and velocity `v ∈ ℝ²` (km per step).
- Dynamics: `x_{t+1} = A x_t + B u_t + C`, where
  `A = [I Δt·I; 0 I]`, `B = [0; Δt·I]` and `C ~ N(0, blockdiag(0, Σₓ))`.
  Process noise (currents) acts on the velocity only.
- Observation: `y_t = altitude(p_{t+1}) + D` with `D ~ N(0, σ_y²)`. The
  observation at loop step `t` is made at the newly reached position `p{t+1}`.
- Prior: `p_1 ~ N(μₚ, Σₚ)` and `v_1 ~ N(μᵥ, Σᵥ)`, both broad.
- Controls `u_t`: open-loop accelerations producing a smooth constant-rate turn
  (`turn_rate`). These are the increments of a rotating nominal velocity `μᵥ` (the prior mean of the initial velocity).
- Terrain `altitude(p)` is a synthetic analytic map on [0, 100]² km. It is a
  regional slope plus a diagonal ridge, a trench, Gaussian seamounts and
  sinusoidal rolling hills. The rolling hills create ambiguity, so the posterior
  is multimodal at first.

Current parameter values are in `common.jl`: `T = 60`, `Σₓ = 0.05² I`, `σ_y = 25`,
`Σₚ = 10² I`, `Σᵥ = 0.3² I`, `N = 5000` particles.

## Files

| File | Purpose |
| --- | --- |
| `common.jl` | Parameters, `altitude`, controls `u`, the two `@model`s, `ground_truth()`, terrain grid and the `terrain_axis` plot helper. Included by both scripts. |
| `simulate.jl` | Deliverable 1. Runs `submarine_prior` (no observations) and animates a few colour-coded trajectories over the contour map. |
| `filter.jl` | Deliverable 2. Reruns `submarine_filter(obs[1:k], u)` for `k = 0..T` and records the animation. |
| `plots/` | Output figures for the presentation. |
| `Project.toml` / `Manifest.toml` | Julia environment. WeightedSampling is `dev`ed from `~/.julia/dev/WeightedSampling`. |

Run from the repository root:

```sh
julia --project=. simulate.jl   # ~15 s
julia --project=. filter.jl     # ~30 s
```

## Technical details and gotchas

- **WeightedSampling DSL**: `x .= expr` is a deterministic assignment,
  `x ~ Dist(...)` samples, `y => Dist(...)` observes, and `p{t}` creates a
  dynamic variable (column `:p_t`). Global functions and constants (for
  example `altitude`, `μₚ`, `I₂`) can be used inside `@model` bodies.
  Model arguments such as `u` and `y` can be indexed.
- **Why the filter is rerun for each k**: after a run, column `p_j` for
  `j < k + 1` holds the *smoothing* distribution, which is also degenerate
  because of resampling. Only the last column `p_{k+1}` is the filtering
  distribution. The filter is therefore rerun on `obs[1:k]` for each frame
  (O(T²) total cost, which is cheap here).
- **Same seed for every rerun** (`seed` in `filter.jl`): run `k + 1` consumes
  the RNG identically to run `k` and then adds one step. All frames therefore
  come from one coherent filter run, without random flicker between frames.
- Weighted mean: `WeightedSampling.expectation(state[pk], state.weights)`.
  The `@E` macro needs literal column names, so it can't be used with the
  dynamic name `pk`. Particle clouds are drawn with `sample(state, n_plot)`.
- `ground_truth()` uses `seed = 1`. It simulates 200 prior
  trajectories, picks the first that stays inside the map as the truth, and
  generates `obs` from it. Both scripts call it, so they share the same truth.
- Plot conventions follow `~/.julia/dev/WeightedSampling/examples`: CairoMakie,
  section headers as `# ====` comment blocks, and `save(...; px_per_unit=...)`.
  Plot colours: `colormap=:deep` (light = shallow, dark = deep), crimson for
  the truth, a fixed palette (`colors` in `simulate.jl`) for the other
  simulated trajectories, salmon (`#FF6B81`) for particles. Particles are drawn as short filled
  arrows (`arrows2d!`, `n_plot = 200`, `arrow_scale = 2.5`) showing position and
  velocity. Figures are 380×380 (both), no legend or colorbar, saved with
  `px_per_unit = 3`.
- GIF output uses Makie's `record` (FFMPEG_jll, bundled). It is meant for
  embedding in reveal.js slides.

## Tuning knobs

- Harder problem or slower convergence: increase `Σₚ`, `σ_y` or `Σₓ`.
  Making the terrain smoother also helps.
- Bootstrap filters lose particle diversity (particle collapse) when `σ_y` is
  small relative to terrain gradients. If the cloud collapses onto a wrong
  mode, increase `N` or `σ_y`.
- Trajectory shape: change `μᵥ`, `turn_rate`, `T`.

## Possible next steps

- Add a tiled grid figure of selected frames (currently individual PNGs).
- Plot the posterior-mean error and the ESS over time.
- Compare against a dead-reckoning-only estimate (prior without observations).
