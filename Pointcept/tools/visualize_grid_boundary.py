import argparse
from pathlib import Path

import numpy as np


CLASSES = (
    "ceiling",
    "floor",
    "wall",
    "beam",
    "column",
    "window",
    "door",
    "table",
    "chair",
    "sofa",
    "bookcase",
    "board",
    "clutter",
)

NEIGHBOR_OFFSETS = np.array(
    [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
    ],
    dtype=np.int64,
)


def parse_args():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Visualize BoundaryLoss grid_coord hash boundaries on one S3DIS room. "
            "Boundary points are red; non-boundary points are gray."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=repo_root / "data" / "s3dis",
        help="Pointcept-style S3DIS root containing Area_x/room/coord.npy.",
    )
    parser.add_argument(
        "--room",
        default="Area_5/office_15",
        help="Room relative to data root, for example Area_5/office_15.",
    )
    parser.add_argument(
        "--grid-size",
        type=float,
        default=0.05,
        help="Voxel size used to build grid_coord.",
    )
    parser.add_argument(
        "--boundary-weight",
        type=float,
        default=3.0,
        help="BoundaryLoss weight shown in the console explanation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "exp" / "s3dis" / "boundary_vis",
        help="Directory for PLY/screenshot outputs.",
    )
    parser.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        help="Optional boundary PNG path. If omitted, a name is created under output-dir.",
    )
    parser.add_argument(
        "--original-screenshot",
        type=Path,
        default=None,
        help="Optional original-color PNG path. If omitted, a name is created under output-dir.",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Render one frame and save outputs without keeping an interactive window.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=3.0,
        help="Open3D point size for the visualizer.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1400,
        help="Open3D render window width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=900,
        help="Open3D render window height in pixels.",
    )
    parser.add_argument(
        "--zoom",
        type=float,
        default=0.68,
        help="Open3D camera zoom. Smaller values leave more margin around the room.",
    )
    parser.add_argument(
        "--cc-enhanced",
        action="store_true",
        help="Also write a CloudCompare-friendly PLY with thicker red boundary markers.",
    )
    parser.add_argument(
        "--marker-radius",
        type=float,
        default=None,
        help="Radius for CloudCompare marker duplication. Default is 0.4 * grid-size.",
    )
    return parser.parse_args()


def load_room(data_root, room):
    room_dir = data_root / Path(room)
    coord_path = room_dir / "coord.npy"
    segment_path = room_dir / "segment.npy"
    color_path = room_dir / "color.npy"
    if not coord_path.exists() or not segment_path.exists():
        raise FileNotFoundError(
            f"Missing coord.npy/segment.npy under {room_dir}. "
            "Run S3DIS preprocessing first or pass --data-root/--room."
        )

    coord = np.load(coord_path).astype(np.float32)
    segment = np.load(segment_path).reshape(-1).astype(np.int64)
    if coord.shape[0] != segment.shape[0]:
        raise ValueError(
            f"coord and segment length mismatch: {coord.shape[0]} vs {segment.shape[0]}"
        )
    color = None
    if color_path.exists():
        color = np.load(color_path).astype(np.float32) / 255.0
        if color.shape[0] != coord.shape[0]:
            raise ValueError(
                f"coord and color length mismatch: {coord.shape[0]} vs {color.shape[0]}"
            )
    return room_dir, coord, segment, color


def grid_sample_first(coord, segment, grid_size):
    coord_min = coord.min(axis=0)
    grid_coord_all = np.floor((coord - coord_min) / grid_size).astype(np.int64)

    _, first_indices = np.unique(grid_coord_all, axis=0, return_index=True)
    first_indices.sort()

    sampled_coord = coord[first_indices]
    sampled_segment = segment[first_indices]
    sampled_grid_coord = grid_coord_all[first_indices]
    return sampled_coord, sampled_segment, sampled_grid_coord, first_indices


def find_boundary_mask(grid_coord, segment, ignore_index=-1):
    voxel_to_label = {tuple(gc.tolist()): int(label) for gc, label in zip(grid_coord, segment)}
    boundary = np.zeros(grid_coord.shape[0], dtype=bool)

    for idx, (gc, label) in enumerate(zip(grid_coord, segment)):
        label = int(label)
        if label == ignore_index:
            continue
        for offset in NEIGHBOR_OFFSETS:
            neighbor_label = voxel_to_label.get(tuple((gc + offset).tolist()))
            if neighbor_label is not None and neighbor_label != ignore_index and neighbor_label != label:
                boundary[idx] = True
                break

    return boundary


def build_colors(boundary_mask):
    colors = np.full((boundary_mask.shape[0], 3), 0.70, dtype=np.float32)
    colors[boundary_mask] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return colors


def build_cloudcompare_enhanced(points, boundary_mask, marker_radius):
    gray_points = points[~boundary_mask]
    boundary_points = points[boundary_mask]

    marker_offsets = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.7, 0.7, 0.0],
            [-0.7, -0.7, 0.0],
            [0.7, -0.7, 0.0],
            [-0.7, 0.7, 0.0],
        ],
        dtype=np.float32,
    ) * marker_radius

    red_points = (boundary_points[:, None, :] + marker_offsets[None, :, :]).reshape(-1, 3)
    enhanced_points = np.vstack([gray_points, red_points]).astype(np.float32)

    gray_colors = np.full((gray_points.shape[0], 3), 0.82, dtype=np.float32)
    red_colors = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (red_points.shape[0], 1))
    enhanced_colors = np.vstack([gray_colors, red_colors])
    return enhanced_points, enhanced_colors


def make_point_cloud(o3d, points, colors):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    return pcd


def save_and_render(
    points,
    colors,
    output_ply,
    screenshot,
    no_window,
    point_size,
    window_name,
    width,
    height,
    zoom,
):
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError(
            "Open3D is required for rendering/writing PLY. "
            "In this workspace, try: conda run -n open3d_env python tools/visualize_grid_boundary.py"
        ) from exc

    pcd = make_point_cloud(o3d, points, colors)
    o3d.io.write_point_cloud(str(output_ply), pcd, write_ascii=False)

    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name=window_name,
        width=width,
        height=height,
        visible=not no_window,
    )
    vis.add_geometry(pcd)
    opt = vis.get_render_option()
    opt.background_color = np.asarray([1.0, 1.0, 1.0])
    opt.point_size = point_size

    ctr = vis.get_view_control()
    ctr.set_front([0.45, -0.65, 0.62])
    ctr.set_lookat(points.mean(axis=0).tolist())
    ctr.set_up([0.0, 0.0, 1.0])
    ctr.set_zoom(zoom)

    vis.poll_events()
    vis.update_renderer()
    if screenshot is not None:
        vis.capture_screen_image(str(screenshot), do_render=True)

    if no_window:
        vis.destroy_window()
    else:
        print("Close the Open3D window to finish.")
        vis.run()
        vis.destroy_window()


def summarize_segments(segment, boundary_mask):
    lines = []
    for label in sorted(np.unique(segment).tolist()):
        if label < 0:
            continue
        name = CLASSES[label] if label < len(CLASSES) else f"class_{label}"
        total = int((segment == label).sum())
        boundary = int(((segment == label) & boundary_mask).sum())
        if boundary > 0:
            lines.append(f"  {name:9s}: boundary {boundary:6d} / {total:6d}")
    return "\n".join(lines)


def main():
    args = parse_args()
    room_dir, coord, segment, color = load_room(args.data_root, args.room)
    points, sampled_segment, grid_coord, first_indices = grid_sample_first(
        coord, segment, args.grid_size
    )
    boundary_mask = find_boundary_mask(grid_coord, sampled_segment)
    boundary_colors = build_colors(boundary_mask)
    if color is None:
        original_colors = np.full_like(boundary_colors, 0.55)
    else:
        original_colors = color[first_indices]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    safe_room = args.room.replace("/", "_").replace("\\", "_")
    boundary_ply = args.output_dir / f"{safe_room}_grid{args.grid_size:g}_boundary.ply"
    boundary_cc_ply = (
        args.output_dir / f"{safe_room}_grid{args.grid_size:g}_boundary_cloudcompare_enhanced.ply"
    )
    original_ply = args.output_dir / f"{safe_room}_grid{args.grid_size:g}_original_color.ply"
    boundary_screenshot = args.screenshot
    if boundary_screenshot is None:
        boundary_screenshot = args.output_dir / f"{safe_room}_grid{args.grid_size:g}_boundary.png"
    original_screenshot = args.original_screenshot
    if original_screenshot is None:
        original_screenshot = args.output_dir / f"{safe_room}_grid{args.grid_size:g}_original_color.png"
    boundary_screenshot.parent.mkdir(parents=True, exist_ok=True)
    original_screenshot.parent.mkdir(parents=True, exist_ok=True)

    print(f"Room: {room_dir}")
    print(f"Raw points: {coord.shape[0]:,}")
    print(f"Voxel/grid_coord points: {points.shape[0]:,}  (grid_size={args.grid_size})")
    print(
        f"Boundary points: {int(boundary_mask.sum()):,} "
        f"({boundary_mask.mean() * 100:.2f}%)"
    )
    print(
        "BoundaryLoss intuition: red points touch a different semantic label in the "
        f"6-neighbor grid, so their CE loss would be weighted by {args.boundary_weight:g}x."
    )
    print(summarize_segments(sampled_segment, boundary_mask))

    save_and_render(
        points=points,
        colors=original_colors,
        output_ply=original_ply,
        screenshot=original_screenshot,
        no_window=args.no_window,
        point_size=args.point_size,
        window_name="S3DIS original color",
        width=args.width,
        height=args.height,
        zoom=args.zoom,
    )
    save_and_render(
        points=points,
        colors=boundary_colors,
        output_ply=boundary_ply,
        screenshot=boundary_screenshot,
        no_window=args.no_window,
        point_size=args.point_size,
        window_name="S3DIS grid_coord boundary points",
        width=args.width,
        height=args.height,
        zoom=args.zoom,
    )
    if args.cc_enhanced:
        marker_radius = args.marker_radius
        if marker_radius is None:
            marker_radius = args.grid_size * 0.4
        cc_points, cc_colors = build_cloudcompare_enhanced(
            points, boundary_mask, marker_radius
        )
        try:
            import open3d as o3d
        except ImportError as exc:
            raise ImportError(
                "Open3D is required for writing the CloudCompare-enhanced PLY."
            ) from exc
        cc_pcd = make_point_cloud(o3d, cc_points, cc_colors)
        o3d.io.write_point_cloud(str(boundary_cc_ply), cc_pcd, write_ascii=False)
        print(
            f"Saved CloudCompare-enhanced boundary PLY: {boundary_cc_ply} "
            f"(marker_radius={marker_radius:g}, points={cc_points.shape[0]:,})"
        )
    print(f"Saved original PLY: {original_ply}")
    print(f"Saved original screenshot: {original_screenshot}")
    print(f"Saved boundary PLY: {boundary_ply}")
    print(f"Saved boundary screenshot: {boundary_screenshot}")


if __name__ == "__main__":
    main()
