# Terrain-based navigation of a submarine with a bootstrap particle filter.
#
# A submarine knows the terrain map and measures only its altitude above the
# sea floor. State-space model, with state x_t = (p_t, v_t) (position, velocity):
#
#   Initial state   p_1 ~ N(μₚ, Σₚ),   v_1 ~ N(μᵥ, Σᵥ)          (broad: location unknown)
#   Dynamics        p_{t+1} = p_t + Δt v_t
#                   v_{t+1} = v_t + Δt u_t + noise,  noise ~ N(0, Σₓ)   (currents)
#   Observation     y_t = altitude(p_{t+1}) + noise,  noise ~ N(0, σ_y²)
#
# In matrix form x_{t+1} = A x_t + B u_t + C with A = [I Δt·I; 0 I],
# B = [0; Δt·I] and C ~ N(0, blockdiag(0, Σₓ)). The controls u_t are known.
#
# This file holds the shared setup: parameters, terrain, controls, the two
# WeightedSampling models and the ground-truth simulation. It is included by
# `simulate.jl` (trajectories) and `filter.jl` (particle filter).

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
const Δt = 1.0                    # time step
const MAP_X = (0.0, 100.0)        # map extent in km
const MAP_Y = (0.0, 100.0)

const I₂ = [1.0 0.0; 0.0 1.0]

# Initial position and velocity: broad Gaussian priors.
const μₚ = [15.0, 20.0]           # mean initial position (km)
const Σₚ = 10.0^2 * I₂
const μᵥ = [1.3, 0.1]             # mean initial velocity (km / step); also defines the nominal controls
const Σᵥ = 0.3^2 * I₂

const Σₓ = 0.05^2 * I₂            # velocity disturbance per step (currents); position is undisturbed
const σ_y = 25.0                  # std of altimeter noise (m)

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

# Nominal velocity rotates at a constant turn rate; u_t is the velocity
# increment (acceleration) that realises this turn. Open-loop: it does not
# react to the noise, which is why the true path drifts away from the nominal one.
rot(θ) = [cos(θ) -sin(θ); sin(θ) cos(θ)]
const turn_rate = deg2rad(1.5)    # per time step
const u = [(rot(turn_rate * t) - rot(turn_rate * (t - 1))) * μᵥ / Δt for t in 1:T]

# =============================================================================
# Models
# =============================================================================

# WeightedSampling syntax used below:
#   x ~ Dist(...)    sample x from a distribution
#   x .= expr        deterministic assignment
#   y => Dist(...)   condition on an observed value y (reweights the particles)
#   p{t}             a variable indexed by time (stored as column :p_t)

# Forward model without observations: simulates trajectories from the prior.
@model function submarine_prior(u)
    p{1} ~ MvNormal(μₚ, Σₚ)
    v{1} ~ MvNormal(μᵥ, Σᵥ)
    for t in eachindex(u)
        p{t + 1} .= p{t} + Δt * v{t}
        v{t + 1} ~ MvNormal(v{t} + Δt * u[t], Σₓ)
    end
end

# Bootstrap particle filter: same dynamics, conditioned on altimeter readings.
# `y[t]` is the altitude measured at position p{t + 1}. After the last
# reading y[k], the column p_{k+1} holds the filtering distribution.
@model function submarine_filter(y, u)
    p{1} ~ MvNormal(μₚ, Σₚ)
    v{1} ~ MvNormal(μᵥ, Σᵥ)
    for t in eachindex(y)
        p{t + 1} .= p{t} + Δt * v{t}
        v{t + 1} ~ MvNormal(v{t} + Δt * u[t], Σₓ)
        y[t] => Normal(altitude(p{t + 1}), σ_y)
    end
end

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
    position_columns = [Symbol(:p_, t) for t in 1:(T + 1)]
    return [[row[c] for c in position_columns] for row in eachrow(df)]
end

in_map(p) = MAP_X[1] <= p[1] <= MAP_X[2] && MAP_Y[1] <= p[2] <= MAP_Y[2]

"""
    ground_truth(; seed, n)

Simulate `n` prior trajectories and use the first one that stays inside the
map as the true path. Returns all trajectories, the true path and noisy
altimeter readings along it.
"""
function ground_truth(; seed=1, n=200)
    trajs = simulate_trajectories(n; seed=seed)
    truth = trajs[findfirst(tr -> all(in_map, tr), trajs)]
    obs = [altitude(truth[t + 1]) + σ_y * randn() for t in 1:T]
    return trajs, truth, obs
end

# =============================================================================
# Plotting: terrain map
# =============================================================================

const xs_grid = range(MAP_X..., length=300)
const ys_grid = range(MAP_Y..., length=300)
const alt_grid = [altitude([x, y]) for x in xs_grid, y in ys_grid]

# Square map axis with the altitude as filled contours plus faint contour lines.
function terrain_axis(fig; title)
    ax = Axis(fig[1, 1]; title, xlabel="p₁ (km)", ylabel="p₂ (km)",
        aspect=DataAspect(), limits=(MAP_X, MAP_Y))
    contourf!(ax, xs_grid, ys_grid, alt_grid; levels=20, colormap=:deep)
    contour!(ax, xs_grid, ys_grid, alt_grid; levels=20, color=(:black, 0.15),
        linewidth=0.5)
    return ax
end
