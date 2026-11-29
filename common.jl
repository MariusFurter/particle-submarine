# Shared setup for the terrain-based navigation example: terrain map, control
# inputs, WeightedSampling models and ground-truth simulation.
# Included by `simulate.jl` and `filter.jl`.

using WeightedSampling
using Random
using LinearAlgebra
using CairoMakie

const PLOT_DIR = joinpath(@__DIR__, "plots")
mkpath(PLOT_DIR)

# =============================================================================
# Parameters
# =============================================================================

const T = 60                      # number of time steps / observations
const dt = 1.0                    # time step
const MAP_X = (0.0, 100.0)        # map extent in km
const MAP_Y = (0.0, 100.0)

const p0_mean = [15.0, 20.0]      # broad Gaussian prior on initial position
const p0_std = 10.0
const v0 = [1.3, 0.1]             # mean initial velocity (km / step); also defines the nominal controls
const v0_std = 0.3                # broad Gaussian uncertainty on the initial velocity

const σ_v = 0.05                  # std of velocity disturbance per step (currents)
const σ_y = 25.0                  # std of altimeter noise (m)

const I2 = [1.0 0.0; 0.0 1.0]

# =============================================================================
# Terrain: altitude of the submarine above the sea floor (m)
# =============================================================================

# The submarine cruises at a fixed depth, so its altitude above the sea floor
# is a known function of horizontal position. The map is a sum of smooth
# features: a gentle regional slope, a diagonal ridge, a trench and seamounts.
bump(p, c, s) = exp(-((p[1] - c[1])^2 + (p[2] - c[2])^2) / (2s^2))

function ridge(p, a, b, s)
    # Gaussian profile around the line segment from `a` to `b`.
    d = b - a
    λ = clamp(dot(p - a, d) / dot(d, d), 0.0, 1.0)
    q = a + λ * d
    exp(-((p[1] - q[1])^2 + (p[2] - q[2])^2) / (2s^2))
end

function altitude(p)
    h = 800.0 + 3.0 * p[1] + 2.0 * p[2]                           # regional slope
    h -= 450.0 * ridge(p, [10.0, 70.0], [70.0, 10.0], 5.0)          # diagonal ridge
    h += 500.0 * ridge(p, [55.0, 95.0], [95.0, 45.0], 4.0)          # trench
    h -= 550.0 * bump(p, [30.0, 30.0], 6.0)                         # seamounts
    h -= 400.0 * bump(p, [70.0, 70.0], 8.0)
    h -= 300.0 * bump(p, [45.0, 80.0], 5.0)
    h -= 250.0 * bump(p, [80.0, 25.0], 6.0)
    h += 150.0 * sin(p[1] / 7.0) * cos(p[2] / 9.0)                  # rolling hills
    return h
end

# =============================================================================
# Control inputs: smooth curved transit
# =============================================================================

# Nominal velocity rotates at a constant turn rate; the controls are the
# velocity increments (accelerations) realising this turn.
rot(θ) = [cos(θ) -sin(θ); sin(θ) cos(θ)]
const turn_rate = deg2rad(1.5)
const u = [(rot(turn_rate * t) - rot(turn_rate * (t - 1))) * v0 / dt for t in 1:T]

# State x = (p, v) evolves as x_{t+1} = A x_t + B u_t + C with
#   A = [I dt*I; 0 I],  B = [0; dt*I],  C ~ N(0, blockdiag(0, σ_v² I)).

# =============================================================================
# Models
# =============================================================================

# Forward model without observations: simulates trajectories from the prior.
@model function submarine_prior(u)
    p{1} ~ MvNormal(p0_mean, p0_std^2 * I2)
    v ~ MvNormal(v0, v0_std^2 * I2)
    for t in eachindex(u)
        p{t + 1} .= p{t} + dt * v
        dv ~ MvNormal([0.0, 0.0], σ_v^2 * I2)
        v .= v + dt * u[t] + dv
    end
end

# Bootstrap particle filter: same dynamics, conditioned on altimeter readings.
# `obs[t]` is the altitude measured at position p{t + 1}.
@model function submarine_filter(obs, u)
    p{1} ~ MvNormal(p0_mean, p0_std^2 * I2)
    v ~ MvNormal(v0, v0_std^2 * I2)
    for (t, y) in enumerate(obs)
        p{t + 1} .= p{t} + dt * v
        dv ~ MvNormal([0.0, 0.0], σ_v^2 * I2)
        v .= v + dt * u[t] + dv
        y => Normal(altitude(p{t + 1}), σ_y)
    end
end

pnames(n) = [Symbol(:p_, i) for i in 1:n]

# =============================================================================
# Ground truth
# =============================================================================

"""
    simulate_trajectories(n; seed)

Run `submarine_prior` with `n` particles and return the positions as a vector
of trajectories (each a vector of `T + 1` 2D positions).
"""
function simulate_trajectories(n; seed=2)
    Random.seed!(seed)
    state = SMCState(n)
    run!(submarine_prior(u), state)
    df = sample(state, n)
    return [[row[c] for c in pnames(T + 1)] for row in eachrow(df)]
end

in_map(p) = MAP_X[1] <= p[1] <= MAP_X[2] && MAP_Y[1] <= p[2] <= MAP_Y[2]

"""
    ground_truth(; seed)

Simulated trajectories, the index of the one used as ground truth (first one
staying inside the map), and noisy altimeter readings along it.
"""
function ground_truth(; seed=1, n=200)
    trajs = simulate_trajectories(n; seed=seed)
    idx = findfirst(tr -> all(in_map, tr), trajs)
    truth = trajs[idx]
    obs = [altitude(truth[t + 1]) + σ_y * randn() for t in 1:T]
    return trajs, idx, truth, obs
end

# Terrain grid for contour plots.
const xs_grid = range(MAP_X..., length=300)
const ys_grid = range(MAP_Y..., length=300)
const alt_grid = [altitude([x, y]) for x in xs_grid, y in ys_grid]
