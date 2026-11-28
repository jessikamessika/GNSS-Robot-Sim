"""Check plot of the scene in UTM. Run: uv run python -m api.scene.plot_scene"""
import matplotlib.pyplot as plt

from api.scene.build_scene import load_scene
from api.scene.cities import ROOT


def main() -> None:
    scene = load_scene("sf")
    fig, ax = plt.subplots(figsize=(10, 5))
    x, y = scene["closure"].exterior.xy
    ax.fill(x, y, color="tab:red", alpha=0.4, label="Closed south bore")
    x, y = scene["no_return"].exterior.xy
    ax.fill(x, y, color="tab:orange", alpha=0.4, label="No-return zone")
    x, y = scene["route"].xy
    ax.plot(x, y, color="tab:green", lw=2, label="Planned eastbound detour")
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m), EPSG:32610")
    ax.set_ylabel("Northing (m)")
    ax.legend()
    out = ROOT / "app" / "public" / "media" / "scene_check.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()