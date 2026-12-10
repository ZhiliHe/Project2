"""Complete the four original visualization tasks. Keep plotting separate from fitting.

The module holds one shared visual language so that every figure can be read
side by side: the same three species colours, the same ink colour for class
boundaries and outlines, and the same axis labels with units.
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --- shared visual language --------------------------------------------------
SPECIES = ("setosa", "versicolor", "virginica")
# Okabe-Ito colour-blind safe palette, one colour per species.
COLORS = {"setosa": "#0072B2", "versicolor": "#E69F00", "virginica": "#009E73"}
INK = "#222222"
REGION_ALPHA = 0.32


def _region_bands(region):
    """Return the level edges that split one integer class per grid cell."""
    return np.arange(-0.5, float(np.max(region)) + 1.5)


def _flower_colors(y):
    return [COLORS[SPECIES[int(k)]] for k in np.ravel(y)]


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Predicted species regions behind the measured flowers.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    xx, yy : (120, 160) meshgrid of petal length and petal width in cm.
    region : (120, 160) integer species id chosen by the classifier at each probe.
    X : (150, 2) measured flowers, columns [petal length, petal width] in cm.
    y : (150,) measured species ids.

    The fill shows what the fitted model predicts everywhere, the dots show what
    was actually measured: a flower that sits in a differently coloured region is
    a flower the region map gets wrong at that resolution.
    """
    # 1) Fill the predicted class regions. contourf interpolates between the
    #    probe cells, so the colour changes are located to sub-cell accuracy.
    levels = _region_bands(region)
    colors = [COLORS[SPECIES[k]] for k in range(len(levels) - 1)]
    ax.contourf(xx, yy, region, levels=levels, colors=colors,
                alpha=REGION_ALPHA, zorder=0, antialiased=False)
    # 2) Draw an edge wherever the winning species changes (slide 3, class_edges).
    if len(levels) > 2:
        ax.contour(xx, yy, region, levels=levels[1:-1], colors=INK,
                   linewidths=1.1, zorder=1)

    # 3) Overlay the measured flowers, coloured by their measured species.
    ax.scatter(X[:, 0], X[:, 1], c=_flower_colors(y), s=46, marker="o",
               edgecolors="white", linewidths=0.9, zorder=3)

    # 4) Ring the flowers that sit inside a differently coloured region.
    ix = np.abs(xx[0][None, :] - X[:, [0]]).argmin(axis=1)
    iy = np.abs(yy[:, 0][None, :] - X[:, [1]]).argmin(axis=1)
    wrong = region[iy, ix] != np.ravel(y)
    if wrong.any():
        ax.scatter(X[wrong, 0], X[wrong, 1], s=170, marker="o",
                   facecolors="none", edgecolors=INK, linewidths=1.3, zorder=4)

    # 5) Axes: measured features, centimetres, and a legend in two rows.
    ax.set_xlabel(r"$x_3$ · petal length (cm)")
    ax.set_ylabel(r"$x_4$ · petal width (cm)")
    ax.set_title("Predicted species regions with the measured flowers",
                 fontsize=11, pad=8)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())

    predicted = [Patch(facecolor=COLORS[s], alpha=0.55, edgecolor=INK,
                       linewidth=0.6, label=f"region: {s}") for s in SPECIES]
    measured = Line2D([], [], marker="o", linestyle="", markersize=7,
                      markerfacecolor="#BBBBBB", markeredgecolor="white",
                      label="flower colour = measured species")
    missed = Line2D([], [], marker="o", linestyle="", markersize=11,
                    markerfacecolor="none", markeredgecolor=INK,
                    label=f"flower in wrong region ({int(wrong.sum())})")
    ax.legend(handles=predicted + [measured, missed], loc="upper left",
              fontsize=8.5, framealpha=1.0, borderaxespad=0.6)
    return int(wrong.sum())


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """One probability panel per species, all on the same fixed 0–1 scale.

    Parameters
    ----------
    axes : length-3 array of matplotlib.axes.Axes.
    probabilities : (120, 160, 3) array, layer k = P(class k) at each probe.
    class_names : names in the model's ``classes_`` order, e.g. iris.target_names.

    Every panel uses the same ten contour levels from 0 to 1 and a colour ramp
    that runs from white (0) to that species' colour (1), so the darkness of a
    patch can be compared across panels. The dashed line marks P = 0.5.
    """
    axes = np.atleast_1d(np.ravel(axes))
    levels = np.linspace(0.0, 1.0, 11)
    n = min(len(axes), probabilities.shape[-1])
    for k in range(n):
        ax = axes[k]
        name = str(class_names[k])
        p = probabilities[..., k]
        cmap = LinearSegmentedColormap.from_list(
            f"p_{name}", ["#FFFFFF", COLORS[SPECIES[k]]])
        filled = ax.contourf(xx, yy, p, levels=levels, cmap=cmap, vmin=0.0,
                             vmax=1.0, extend="neither")
        # The coin-flip contour makes the tie line visible without a tracer.
        ax.contour(xx, yy, p, levels=[0.5], colors=INK, linewidths=0.9,
                   linestyles="--")
        cb = ax.figure.colorbar(filled, ax=ax, ticks=[0, 0.25, 0.5, 0.75, 1],
                                fraction=0.045, pad=0.02)
        cb.set_label(f"P({name})", fontsize=9)
        cb.ax.tick_params(labelsize=8)
        cb.outline.set_linewidth(0.6)
        ax.set_title(f"P({name})", fontsize=10.5)
        ax.set_xlabel(r"$x_3$ · petal length (cm)", fontsize=9)
        ax.set_ylabel(r"$x_4$ · petal width (cm)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
    axes[0].figure.suptitle(
        "Class probability maps · one panel per species, same 0–1 scale "
        "(dashed: P = 0.5)", fontsize=12)

    rows = []
    for k in range(n):
        p = probabilities[..., k]
        rows.append((str(class_names[k]), float(p.min()), float(p.max()),
                     float(p.mean())))
    return rows


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Observed flowers plus the plane where P(virginica) = 0.5.

    Parameters
    ----------
    model : fitted binary LogisticRegression in *raw centimetres*.
    X : (100, 3) columns [sepal width x2, petal length x3, petal width x4] in cm.
    y : (100,) species ids 1 (versicolor) and 2 (virginica).

    The linear score is  s = w2·x2 + w3·x3 + w4·x4 + b  and the tie set s = 0 is
    a plane. Solving it for x4 gives the surface that is drawn here, so every
    point of the plane has q = P(virginica) = 0.5.
    """
    w2, w3, w4 = (float(v) for v in np.ravel(model.coef_)[:3])
    b = float(np.ravel(model.intercept_)[0])

    # Plot limits: the measured ranges plus a small margin.
    x2_lo, x2_hi = X[:, 0].min() - 0.05, X[:, 0].max() + 0.05
    x3_lo, x3_hi = X[:, 1].min() - 0.10, X[:, 1].max() + 0.10
    x4_lo, x4_hi = X[:, 2].min() - 0.20, X[:, 2].max() + 0.20

    # Build the plane on a coordinate grid and solve for x4 at every vertex.
    gx2, gx3 = np.meshgrid(np.linspace(x2_lo, x2_hi, 61),
                           np.linspace(x3_lo, x3_hi, 61))
    gx4 = -(w2 * gx2 + w3 * gx3 + b) / w4
    # Hide the part of the plane that leaves the measured petal-width box.
    gx4_plot = np.where((gx4 >= x4_lo) & (gx4 <= x4_hi), gx4, np.nan)

    # Draw in a fixed painter order: the translucent plane never hides flowers.
    ax.computed_zorder = False
    ax.plot_surface(gx2, gx3, gx4_plot, color="#8595AA", alpha=0.26,
                    linewidth=0.2, rstride=2, cstride=2, edgecolor="#5A6B80",
                    antialiased=True, shade=False, zorder=1)

    # Observed flowers, one marker per species, coloured by the measured label.
    styles = {1: dict(marker="o", label="versicolor"), 2: dict(marker="^",
              label="virginica")}
    for k, style in styles.items():
        m = np.ravel(y) == k
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=30, c=COLORS[SPECIES[k]],
                   edgecolors="white", linewidths=0.45,
                   depthshade=False, alpha=0.95, zorder=4, **style)

    ax.set_xlabel(r"$x_2$ · sepal width (cm)", labelpad=4, fontsize=9)
    ax.set_ylabel(r"$x_3$ · petal length (cm)", labelpad=4, fontsize=9)
    ax.set_zlabel(r"$x_4$ · petal width (cm)", labelpad=4, fontsize=9)
    ax.tick_params(labelsize=7.5, pad=0)
    ax.set_title("Decision plane where P(virginica) = 0.5", fontsize=11, pad=0)
    ax.set_xlim(x2_lo, x2_hi)
    ax.set_ylim(x3_lo, x3_hi)
    ax.set_zlim(x4_lo, x4_hi)
    ax.view_init(elev=16, azim=-66)
    ax.set_box_aspect((1.35, 1.0, 0.9), zoom=1.15)

    handles = [Line2D([], [], marker=st["marker"], linestyle="", markersize=6.5,
                      markerfacecolor=COLORS[SPECIES[k]], markeredgecolor="white",
                      label=f"measured {st['label']}") for k, st in styles.items()]
    handles.append(Patch(facecolor="#8595AA", alpha=0.28, edgecolor="#5A6B80",
                         label=r"$s = 0$ plane (tie, $q = 0.5$)"))
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=1.0)

    # The fitted score equation, and the tie value at a fixed (x2, x3).
    probe_x2, probe_x3 = 3.00, 5.00
    probe_x4 = -(w2 * probe_x2 + w3 * probe_x3 + b) / w4
    terms = " ".join(f"{v:+.2f}·{n}" for v, n in
                     zip((w2, w3, w4, b), ("x₂", "x₃", "x₄", "")))
    ax.figure.text(
        0.5, 0.012,
        f"fitted score  s = {terms.strip()}   →   s = 0 is the tie plane\n"
        f"check: at x₂ = {probe_x2:.2f} cm, x₃ = {probe_x3:.2f} cm the plane is "
        f"x₄ ≈ {probe_x4:.2f} cm",
        ha="center", va="bottom", fontsize=7.8, color=INK)
    return dict(w2=w2, w3=w3, w4=w4, b=b, probe_x4=probe_x4,
                plane_z=(float(np.nanmin(gx4_plot)), float(np.nanmax(gx4_plot))))


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Colour every 3D probe by q = P(virginica | x2, x3, x4).

    Parameters
    ----------
    model : the same raw-centimetre binary LogisticRegression as in Task #2;
            ``model.classes_`` is [1, 2], so column 1 is P(virginica).
    X, y : the 100 measured non-setosa flowers.

    An 11 × 15 × 11 probe grid fills the measured box. Each probe is a synthetic
    input, not a flower: it is a location where we ask the fitted model what it
    would say. The colour scale is fixed at 0–1 and shared by the whole cloud;
    open black squares mark the probes within 0.025 of the 0.5 tie, i.e. the
    decision plane seen through the probability field.
    """
    classes = np.asarray(model.classes_)
    idx = int(np.where(classes == 2)[0][0]) if 2 in classes else len(classes) - 1

    n2, n3, n4 = 11, 15, 11
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), n2)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), n3)
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), n4)
    gx2, gx3, gx4 = np.meshgrid(x2, x3, x4, indexing="ij")
    probes = np.c_[gx2.ravel(), gx3.ravel(), gx4.ravel()]
    q = model.predict_proba(probes)[:, idx]

    cloud = ax.scatter(gx2.ravel(), gx3.ravel(), gx4.ravel(), c=q, cmap="viridis",
                       vmin=0.0, vmax=1.0, s=13, alpha=0.55, linewidths=0,
                       depthshade=False, zorder=1)
    ties = np.abs(q - 0.5) < 0.025
    if ties.any():
        ax.scatter(gx2.ravel()[ties], gx3.ravel()[ties], gx4.ravel()[ties],
                   s=13, marker="s", facecolors="none", edgecolors=INK,
                   linewidths=0.55, depthshade=False, zorder=2,
                   label="q ≈ 0.5 (tie)")

    # Measured flowers as outlined markers: shape = species, fill = white.
    for k, marker in ((1, "o"), (2, "^")):
        m = np.ravel(y) == k
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=46, marker=marker,
                   facecolors="white", edgecolors=INK, linewidths=0.9,
                   depthshade=False, zorder=5,
                   label=f"measured {SPECIES[k]}")

    ax.set_xlabel(r"$x_2$ · sepal width (cm)", labelpad=4, fontsize=9)
    ax.set_ylabel(r"$x_3$ · petal length (cm)", labelpad=4, fontsize=9)
    ax.set_zlabel(r"$x_4$ · petal width (cm)", labelpad=4, fontsize=9)
    ax.tick_params(labelsize=7.5, pad=0)
    ax.set_title("Probability of virginica across the 3D feature space",
                 fontsize=11, pad=0)
    ax.set_xlim(x2.min(), x2.max())
    ax.set_ylim(x3.min(), x3.max())
    ax.set_zlim(x4.min(), x4.max())
    ax.view_init(elev=18, azim=-66)
    ax.set_box_aspect((1.35, 1.0, 0.9), zoom=1.10)

    cb = ax.figure.colorbar(cloud, ax=ax, shrink=0.55, pad=0.13,
                            ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.set_label(r"$q = P(\mathrm{virginica}\,|\,x_2, x_3, x_4)$", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_linewidth(0.6)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=1.0)
    ax.figure.text(0.5, 0.012,
                   f"{int(probes.shape[0])} synthetic probes ({n2} × {n3} × {n4}); "
                   "colour scale fixed at 0–1; column 1 of predict_proba = "
                   "P(virginica) because classes_ = [1, 2]",
                   ha="center", va="bottom", fontsize=7.5, color=INK)
    return dict(n_probes=int(probes.shape[0]), q_min=float(q.min()),
                q_max=float(q.max()), q_mean=float(q.mean()),
                frac_q_above_half=float((q > 0.5).mean()))


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y, scaler=None):
    """Draw one saved classifier state on the petal-length / petal-width plane.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    state : (W, b) pair taken from ``learning_states.npz``; W has shape (2, 3)
            and b shape (3,), so the model is a 3-class softmax over 2 features.
    grid : (rows * cols, 2) probe coordinates, ravel of the meshgrid, in cm.
    shape : ``xx.shape`` of that probe grid.
    X, y : measured flowers (150, 2) and species ids (150,), in cm.
    scaler : optional; the StandardScaler fitted on the supplied training split.
             The saved states expect standardised petal measurements in the
             order [petal length, petal width], so when it is given the probes
             are standardised here and the plot stays in raw centimetres.

    Nothing is retrained: the saved (W, b) is used as-is.
    """
    W, b = state
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)
    probes = scaler.transform(grid) if scaler is not None else np.asarray(grid, float)
    region = (probes @ W + b).argmax(axis=1).reshape(shape)

    gx = np.asarray(grid, float)[:, 0].reshape(shape)
    gy = np.asarray(grid, float)[:, 1].reshape(shape)
    levels = _region_bands(region)
    colors = [COLORS[SPECIES[k]] for k in range(len(levels) - 1)]
    ax.contourf(gx, gy, region, levels=levels, colors=colors,
                alpha=REGION_ALPHA, zorder=0, antialiased=False)
    if len(levels) > 2:
        ax.contour(gx, gy, region, levels=levels[1:-1], colors=INK,
                   linewidths=0.8, zorder=1)
    ax.scatter(X[:, 0], X[:, 1], c=_flower_colors(y), s=7, marker="o",
               edgecolors="none", alpha=0.85, zorder=3)
    ax.set_xlim(gx.min(), gx.max())
    ax.set_ylim(gy.min(), gy.max())
    ax.tick_params(labelsize=7)
    return region
