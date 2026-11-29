using WeightedSampling
using Random
using CairoMakie

include(joinpath(@__DIR__, "common.jl"))

# =============================================================================
# Ground truth and observations (same as in `simulate.jl`)
# =============================================================================

trajs, idx, truth, obs = ground_truth()

# =============================================================================
# Bootstrap particle filter, rerun for every final time k = 0, ..., T
# =============================================================================

# `submarine_filter(obs[1:k], u)` targets the joint posterior of p_1..p_{k+1}
# given the first k readings; its p_{k+1} marginal is the filtering
# distribution at time k. Earlier p_j columns are smoothed (and degenerate), so
# we rerun the filter for each k. Using the same seed for every run means run
# k + 1 replays run k and then adds one step, so the frames form one coherent
# filter run.
n_particles = 5000
n_plot = 2000
seed = 2024

clouds = Vector{Vector{Vector{Float64}}}(undef, T + 1)
means = Vector{Vector{Float64}}(undef, T + 1)
for k in 0:T
    Random.seed!(seed)
    state = SMCState(n_particles)
    run!(submarine_filter(obs[1:k], u), state)
    pk = Symbol(:p_, k + 1)
    means[k + 1] = WeightedSampling.expectation(state[pk], state.weights)
    clouds[k + 1] = sample(state, n_plot)[!, pk]
end

errors = [norm(means[k + 1] - truth[k + 1]) for k in 0:T]
println("Posterior-mean position error at k = 0, 10, ..., T: ",
    round.(errors[1:10:end]; digits=2))

# =============================================================================
# Animation: particle cloud over the terrain map as observations arrive
# =============================================================================

k_obs = Observable(0)
cloud_pts = @lift Point2f.(clouds[$k_obs + 1])
mean_pt = @lift [Point2f(means[$k_obs + 1])]
true_pt = @lift [Point2f(truth[$k_obs + 1])]
true_path = @lift Point2f.(truth[1:($k_obs + 1)])
title = @lift "Bootstrap particle filter, t = $($k_obs)"

fig = Figure(; size=(620, 500))
ax = Axis(fig[1, 1];
    title=title,
    xlabel="p₁ (km)",
    ylabel="p₂ (km)",
    aspect=DataAspect(),
    limits=(MAP_X, MAP_Y),
)

co = contourf!(ax, xs_grid, ys_grid, alt_grid; levels=20, colormap=:deep)
contour!(ax, xs_grid, ys_grid, alt_grid; levels=20, color=(:black, 0.15), linewidth=0.5)
Colorbar(fig[1, 2], co; label="Altitude above sea floor (m)")

# Particles drawn (with replacement) from the filtering distribution.
scatter!(ax, cloud_pts; color=(:orange, 0.35), markersize=4, strokewidth=0,
    label="Particles")
lines!(ax, true_path; color=:crimson, linewidth=2.5)
scatter!(ax, true_pt; color=:crimson, markersize=14, strokecolor=:white,
    strokewidth=1.5)
scatter!(ax, mean_pt; color=:white, marker=:xcross, markersize=14,
    strokecolor=:black, strokewidth=1, label="Posterior mean")

axislegend(ax; position=:lt)

for ext in ("gif", "mp4")
    record(fig, joinpath(PLOT_DIR, "particle_filter.$ext"), 0:T; framerate=6) do k
        k_obs[] = k
    end
end
