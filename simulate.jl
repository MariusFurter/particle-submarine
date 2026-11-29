using WeightedSampling
using Random
using CairoMakie

include(joinpath(@__DIR__, "common.jl"))

# =============================================================================
# Simulate trajectories from the prior model (no observations)
# =============================================================================

trajs, idx, truth, obs = ground_truth()

# A handful of trajectories staying inside the map; the first is the ground
# truth used in `filter.jl`.
n_show = 7
others = filter(tr -> all(in_map, tr) && tr !== truth, trajs)[1:(n_show - 1)]
shown = [[truth]; others]
colors = [:crimson, :orange, :white, :darkorchid1, :black, :chartreuse, :deepskyblue]

# =============================================================================
# Animation: trajectories unfolding over the terrain contour map
# =============================================================================

k_obs = Observable(0)
paths = [@lift(Point2f.(tr[1:($k_obs + 1)])) for tr in shown]
heads = [@lift([Point2f(tr[$k_obs + 1])]) for tr in shown]
title = @lift "Simulated trajectories, t = $($k_obs)"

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

# Start positions, drawn from the broad initial-position prior.
scatter!(ax, [Point2f(tr[1]) for tr in shown]; color=colors, marker=:circle,
    markersize=8, strokecolor=:white, strokewidth=1)

for (i, c) in enumerate(colors)
    lw = i == 1 ? 3.5 : 2.5
    lines!(ax, paths[i]; color=c, linewidth=lw)
    scatter!(ax, heads[i]; color=c, markersize=14, strokecolor=:white,
        strokewidth=1.5)
end

for ext in ("gif", "mp4")
    record(fig, joinpath(PLOT_DIR, "terrain_trajectories.$ext"), 0:T; framerate=6) do k
        k_obs[] = k
    end
end

# Final frame as a still image.
k_obs[] = T
fig
save(joinpath(PLOT_DIR, "terrain_trajectories.png"), fig; px_per_unit=3.0)
