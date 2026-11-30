# Deliverable 1: animation of trajectories simulated from the prior model
# (no observations) over the terrain map.

using CairoMakie

include(joinpath(@__DIR__, "common.jl"))

# =============================================================================
# Simulate trajectories from the prior model
# =============================================================================

trajs, truth, _ = ground_truth()

# Show a handful of trajectories that stay inside the map. The first is the
# ground truth also used in `filter.jl`.
n_show = 7
others = filter(tr -> all(in_map, tr) && tr !== truth, trajs)[1:(n_show - 1)]
shown = [[truth]; others]
colors = [:crimson, :orange, :white, :darkorchid1, :black, :chartreuse, :deepskyblue]

# =============================================================================
# Animation: trajectories unfolding over the terrain map
# =============================================================================

# `k_obs` is the current time; every plotted quantity updates when it changes.
k_obs = Observable(0)
paths = [@lift(Point2f.(tr[1:($k_obs + 1)])) for tr in shown]
heads = [@lift([Point2f(tr[$k_obs + 1])]) for tr in shown]

fig = Figure(; size=(380, 380))
ax = terrain_axis(fig; title=@lift "Simulated trajectories, t = $($k_obs)")

# Start positions, drawn from the broad initial-position prior.
scatter!(ax, [Point2f(tr[1]) for tr in shown]; color=colors, markersize=8,
    strokecolor=:white, strokewidth=1)

for (i, c) in enumerate(colors)
    lines!(ax, paths[i]; color=c, linewidth=i == 1 ? 3.5 : 2.5)  # truth is thicker
    scatter!(ax, heads[i]; color=c, markersize=14, strokecolor=:white, strokewidth=1.5)
end

for ext in ("gif", "mp4")
    record(fig, joinpath(PLOT_DIR, "terrain_trajectories.$ext"), 0:T;
        framerate=6, px_per_unit=3.0) do k
        k_obs[] = k
    end
end

# Final frame as a still image.
k_obs[] = T
save(joinpath(PLOT_DIR, "terrain_trajectories.png"), fig; px_per_unit=3.0)
