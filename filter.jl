# Deliverable 2: bootstrap particle filter, animated over time.

using WeightedSampling
using Random
using LinearAlgebra
using CairoMakie

include(joinpath(@__DIR__, "common.jl"))

# =============================================================================
# Ground truth and observations (same truth as in `simulate.jl`)
# =============================================================================

_, truth, obs = ground_truth()

# =============================================================================
# Bootstrap particle filter, rerun for every final time k = 0, ..., T
# =============================================================================

# `submarine_filter(obs[1:k], u)` conditions on the first k readings. Its
# p_{k+1} column is the filtering distribution at time k. Earlier columns
# p_j (j ≤ k) are smoothing distributions, which are degenerate, so we rerun
# the filter for every k. Using the same seed for every run means run k + 1
# replays run k and then adds one step, so the frames form one coherent run.
n_particles = 5000
n_plot = 200      # particles drawn in the animation
seed = 2024

# Per time k (index k + 1): plotted positions and velocities, posterior mean.
positions = Vector{Vector{Vector{Float64}}}(undef, T + 1)
velocities = Vector{Vector{Vector{Float64}}}(undef, T + 1)
means = Vector{Vector{Float64}}(undef, T + 1)
for k in 0:T
    Random.seed!(seed)
    state = SMCState(n_particles)
    run!(submarine_filter(obs[1:k], u), state)

    p_col, v_col = Symbol(:p_, k + 1), Symbol(:v_, k + 1)
    means[k + 1] = WeightedSampling.expectation(state[p_col], state.weights)
    draw = sample(state, n_plot)   # weighted draw with replacement
    positions[k + 1] = draw[!, p_col]
    velocities[k + 1] = draw[!, v_col]
end

errors = [norm(means[k + 1] - truth[k + 1]) for k in 0:T]
println("Posterior-mean position error at k = 0, 10, ..., T: ",
    round.(errors[1:10:end]; digits=2))

# =============================================================================
# Animation: particles over the terrain map as observations arrive
# =============================================================================

# `k_obs` is the current time; every plotted quantity updates when it changes.
k_obs = Observable(0)
particle_pos = @lift Point2f.(positions[$k_obs + 1])
particle_vel = @lift Vec2f.(velocities[$k_obs + 1])
mean_pt = @lift [Point2f(means[$k_obs + 1])]
true_pt = @lift [Point2f(truth[$k_obs + 1])]
true_path = @lift Point2f.(truth[1:($k_obs + 1)])

fig = Figure(; size=(380, 380))
ax = terrain_axis(fig; title=@lift "Bootstrap particle filter, t = $($k_obs)")

# Each particle is an arrow: the tail is its position, direction and length
# encode its velocity (lengthened by `arrow_scale` to be visible).
particle_color = "#FF6B81"
arrow_scale = 2.5
arrows2d!(ax, particle_pos, @lift($particle_vel .* arrow_scale);
    color=particle_color, shaftwidth=0.8, tipwidth=3.5, tiplength=3.0)
lines!(ax, true_path; color=:crimson, linewidth=2.5)
scatter!(ax, true_pt; color=:crimson, markersize=14, strokecolor=:white, strokewidth=1.5)
scatter!(ax, mean_pt; color=:white, marker=:xcross, markersize=14,
    strokecolor=:black, strokewidth=1)

resize_to_layout!(fig)

for ext in ("gif", "mp4")
    record(fig, joinpath(PLOT_DIR, "particle_filter.$ext"), 0:T;
        framerate=6, px_per_unit=3.0) do k
        k_obs[] = k
    end
end
