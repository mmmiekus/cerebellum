import h5py
import matplotlib.pyplot as plt
import h5py
import numpy as np
from scipy.spatial import KDTree
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import ConvexHull, cKDTree
from scipy.stats import chisquare
from scipy.stats import kruskal
from matplotlib.path import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

def tree(filename):
    def print_hdf5_obj(obj, lvl=1):
        # print(lvl*"  " + "Object: ", obj.name, type(obj))
        if isinstance(obj, h5py.Dataset):
            print('\033[94m' + lvl*"-"+">" + " Dataset:", f'"{obj.name.split('/')[-1]}"  ', obj.dtype, " ", obj.shape)
            # print(lvl*" ", obj.dtype, "of shape", obj.shape)#, "" if len(obj.shape) != 1 else obj[()][:min(5, obj.shape[0])])
        elif isinstance(obj, h5py._hl.group.Group):
            color = '\033[92m' if lvl == 1 else '\033[93m'
            print(color + lvl*str(lvl)+"v" + " Group:", f'"{obj.name.split('/')[-1]}"')
            for k in obj.keys():
                # print(lvl*"  " + f"{k}: {obj[k]}, Type: {type(obj[k])}")
                print_hdf5_obj(obj[k], lvl=lvl+1)
        else:
            raise TypeError("Unknown object type: {}".format(type(obj)))

    with h5py.File(filename, "r") as f:
        # print_hdf5_obj(f)
        for k in f.keys():
            print_hdf5_obj(f[k])
            print('\033[94m' + "Attributes:", f[k].attrs.keys())

def find_dataset_paths(file_path: str, target_name: str) -> list[str]:
    paths = []
    with h5py.File(file_path, 'r') as f:
        f.visititems(lambda _, obj: paths.append(obj.name) if isinstance(obj, h5py.Dataset) and obj.name.split('/')[-1] == target_name else None)
    return paths

def filter_by_planes(points, planes, verbose=False):
    """
    Filters points based on 2D or 3D line inequalities.
    
    Parameters:
    - points: numpy array of shape (N, 3) or (N, 2)
    - planes: list of tuples in format:
        - 2 points (Z-parallel): ((x1, y1), (x2, y2), op)
        - 3 points (3D plane):   ((x1, y1, z1), (x2, y2, z2), (x3, y3, z3), op)
        where op is '>', '<', '>=', or '<='
    """
    points = np.asarray(points)
    if points.shape[1] == 2:
        # Pad with zeros if 2D points are passed
        points = np.hstack([points, np.zeros((len(points), 1))])
        
    x, y, z = points[:, 0], points[:, 1], points[:,2]
    mask = np.ones(len(points), dtype=bool)
    ops = {'>': np.greater, '<': np.less, '>=': np.greater_equal, '<=': np.less_equal}
    
    for plane in planes:
        # Pad points to 3D and extract definition points
        p = [np.pad(np.atleast_1d(pt), (0, max(0, 3 - len(pt)))) for pt in plane[:-1]]
        if len(p) == 2: p.append(p[0] + [0, 0, 1])  # Treat 2-point line as Z-parallel plane
        
        # Normal vector via cross product
        nx, ny, nz = np.cross(p[1] - p[0], p[2] - p[0])
        
        # Plane inequality evaluation
        val = nx * (x - p[0][0]) + ny * (y - p[0][1]) + nz * (z - p[0][2])
        mask &= ops[plane[-1]](val, 0)
            
    if verbose:
        print("Selected", len(points[mask]), "out of", len(points), "points.")
    return points[mask]


def get_vertex_points_from_file(filename, planes=None):
    """Get 3D points from the .ims file and filter them based on given planes

    Args:
        filename (str)
        points_dataset (str): The h5 location of the points dataset
        vertices_dataset (str): The h5 location of the graph vertices (point positions)
        planes (plane-tuple, optional): planes for the filter_by_planes function.

    Returns:
        (N x 3) array of 3D point coordinates
    """
    
    ppath = find_dataset_paths(filename, "Point")
    if len(ppath) != 1:
        raise KeyError("Multiple paths for Point in",filename, ppath)
    vpath = find_dataset_paths(filename, "Vertices")
    if len(vpath) != 1:
        raise KeyError("Multiple paths for Vertices in",filename, vpath)
    ppath = ppath[0]
    vpath = vpath[0]
    
    with h5py.File(filename, "r") as f:
        # 1. Access the Point dataset and Graph Vertices
        # (adjust path to Step4 if working inside a specific workflow step)
        points = f[ppath][:]
        vertices = f[vpath][:]  # shape: (299612, 5)
        
        # 2. Extract IndexVertex values for the points
        index_vertices = points["IndexVertex"]
        
        # 3. Get 3D coordinates (X, Y, Z are columns 0, 1, 2)
        point_coords = vertices[index_vertices, :3]
        
        if planes is not None:
            # 4. Filter the points based on the planes
            point_coords = filter_by_planes(point_coords, planes)
    return point_coords


def get_nn_distances(points=None, **kwargs):
    """Nearest Neighbor Distance Stat function for points.

    Args:
        points (N, 3): Points to analyse. If None, prints the stat name.

    Returns:
        array (N floats): Nearest Neighbour Distance for all points
    """
    if points is None:
        return "Nearest Neighbor Distance"
    
    # 1. Compute Nearest Neighbor Distances using a KDTree
    k_tree = KDTree(points)  # Technically I used to compute the tree from all points, now I compute them only from a subset
    
    # k=2 because the nearest neighbor to a point is itself (distance = 0); we want the 2nd nearest
    distances, _ = k_tree.query(points, k=2)
    nn_distances = distances[:, 1]
    return nn_distances


def shift_plane(plane, distance=100.0):
    """
    Shifts a single plane by a distance in the direction of its inequality operator.
    - plane: ((x1, y1), (x2, y2), op) or ((x1, y1, z1), (x2, y2, z2), (x3, y3, z3), op)
    Always returns a 2D plane
    """
    # print(plane)
    op, pts = plane[-1], plane[:-1]
    # print("pts:", pts)
    p = [np.pad(np.atleast_1d(pt), (0, max(0, 3 - len(pt)))) for pt in pts]
    # print("p:  ", p)
    if len(p) == 2: p.append(p[0] + [0, 0, 1])
    # print("p:  ", p)
    n = np.cross(p[1] - p[0], p[2] - p[0])
    shift = (1.0 if '>' in op else -1.0) * distance * (n / np.linalg.norm(n))
    # print(shift)
    # print(*zip(p[:len(pts)], pts))
    # print((*[tuple(pt+shift) for pt in p], op))
    # print((*[tuple(pt + shift) for pt, orig in zip(p[:len(pts)], pts)], op))
    return (*[tuple(pt+shift) for pt in p], op)


def flip_plane(plane):
    """
    Flips a plane by changing its inequality operator to the opposite.
    - plane: ((x1, y1), (x2, y2), op) or ((x1, y1, z1), (x2, y2, z2), (x3, y3, z3), op)
    """
    *pts, op = plane
    return (*pts, {'>': '<=', '<': '>=', '>=': '<', '<=': '>'}[op])


def count_points_in_balls(reference_points=None, stat_points=None, radius=0, plot=False):
    """
    Counts how many points from stat_points are within a radius r 
    of each point in reference_points.
    
    Parameters:
    - reference_points: ndarray of shape (N, 3)
    - stat_points: ndarray of shape (M, 3 or more)
    - r: float, radius of the ball
    
    Returns:
    - 1D numpy array of shape (N,) containing the counts.
    """

    if reference_points is None:
        return f"Number of points in a ball of radius {radius}"

    # Build tree using only x, y, z coordinates of stat_points
    tree = KDTree(stat_points[:, :3])
    
    # Query the tree for each reference point, returning direct counts
    counts = tree.query_ball_point(reference_points, radius, return_length=True, workers=-1) - 1

    if plot and reference_points is not None:
        neighbours = tree.query_ball_point(reference_points[0], radius, workers=-1)
        fig, ax = plt.subplots()
        ax.add_patch(plt.Circle(reference_points[0,:2], radius, color='green', alpha=0.3))
        ax.scatter(stat_points[:,0], stat_points[:,1], c='grey', s=10, label="_All points")
        ax.scatter(reference_points[:,0], reference_points[:,1], c='k', s=10, label="Other reference points")
        ax.scatter(stat_points[neighbours][:,0], stat_points[neighbours][:,1], c='green', s=20, label="Neighbouring points")
        ax.scatter(reference_points[0,0], reference_points[0,1], c='red', s=20, label="Sample reference point")
        ax.set_aspect('equal')
        handles, labels = plt.gca().get_legend_handles_labels()
        order = [2,1,0]
        ax.legend([handles[idx] for idx in order],[labels[idx] for idx in order])
        ax.set_title("Vessel brainching points")

    return counts


def test_point_filtering(filename, planes):
    ppath = find_dataset_paths(filename, "Point")
    if len(ppath) != 1:
        raise KeyError("Multiple paths for Point in",filename, ppath)
    vpath = find_dataset_paths(filename, "Vertices")
    if len(vpath) != 1:
        raise KeyError("Multiple paths for Vertices in",filename, vpath)
    
    ppath = ppath[0]
    vpath = vpath[0]
    
    shaft_plane = [shift_plane(planes[-1], 100)]
    base_plane = [flip_plane(shaft_plane[0])]
    
    all_points = get_vertex_points_from_file(filename)
    filtered_points = filter_by_planes(all_points, planes=planes, verbose=True)
    shaft_points = filter_by_planes(filtered_points, shaft_plane, verbose=True)
    base_points = filter_by_planes(filtered_points, base_plane, verbose=True)
    plt.figure()
    plt.scatter(all_points[:,0], all_points[:,1], c='grey', s=10)
    plt.scatter(filtered_points[:,0], filtered_points[:,1], c=filtered_points[:,2])
    plt.scatter(shaft_points[:,0], shaft_points[:,1], c='skyblue', s=10)
    plt.scatter(base_points[:,0], base_points[:,1], c='orange', s=10)
    # if plot_xlim is not None:
    #     plt.xlim(plot_xlim)
    # if plot_ylim is not None:
    #     plt.ylim(plot_ylim)
    plt.show()
    
    # def plot_plane_edge_on(points, plane):
    #     """
    #     Plots a 3D scatterplot of points rotated so that the specified plane 
    #     is perpendicular to the view (appearing edge-on as a line).
    #     """
    #     # 1. Prepare points (N, 3)
    #     pts = np.asarray(points, dtype=float)
    #     if pts.shape[1] == 2: 
    #         pts = np.hstack([pts, np.zeros((len(pts), 1))])
        
    #     # 2. Extract plane normal vector using the established lifting logic
    #     p = [np.pad(np.atleast_1d(pt), (0, max(0, 3 - len(pt)))) for pt in plane[:-1]]
    #     if len(p) == 2: 
    #         p.append(p[0] + [0, 0, 1])
        
    #     n = np.cross(p[1] - p[0], p[2] - p[0])
    #     n = n / np.linalg.norm(n)
        
    #     # 3. Build rotation matrix to align normal 'n' with the X-axis [1, 0, 0]
    #     temp = np.array([0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([0, 1.0, 0])
    #     v2 = np.cross(n, temp)
    #     v2 /= np.linalg.norm(v2)
    #     v3 = np.cross(n, v2)
    #     R = np.vstack([n, v2, v3])  # n becomes the new X-axis (depth/normal axis)
        
    #     # 4. Rotate points relative to a point on the plane
    #     rotated_pts = (pts - p[0]) @ R.T + p[0]
        
    #     # 5. Plot 3D scatter
    #     fig = plt.figure(figsize=(8, 6))
    #     ax = fig.add_subplot(projection='3d')
    #     ax.scatter(rotated_pts[:, 0], rotated_pts[:, 1], rotated_pts[:, 2], alpha=0.7)
        
    #     # Set view angle to look edge-on (e.g., looking down the Y or Z axis)
    #     ax.view_init(elev=0, azim=90)
        
    #     ax.set_title("Plane Viewed Edge-On")
    #     ax.set_xlabel("Normal Axis (X)")
    #     ax.set_ylabel("Plane Axis Y")
    #     ax.set_zlabel("Plane Axis Z")
    #     plt.show()
    # plot_plane_edge_on(filtered_points, base_plane[0])

def base_shaft_branch_points_analysis(filename, roi_planes, base_length, stats_function,
                                      plot_xlim=None, plot_ylim=None, **kwargs):
    """The function performing analysis on base-vs-shaft vessel branch points

    Args:
        filename (str)
        points_dataset (str): The h5 location of the points dataset
        vertices_dataset (str): The h5 location of the graph vertices (point positions)
        roi_planes (planes-list): planes cutting the middle vessels
        base_plane (planes-list): plane cutting base from shaft
        shaft_plane (planes-list): plane cutting shaft from base
        plot_xlim (int-tuple): xlim for plotting
        plot_ylim (int-tuple): ylim for plotting
    """
    # 1. Get all points
    all_points = get_vertex_points_from_file(filename)
    
    # 2. Find points in ROI
    filtered_points = filter_by_planes(all_points, planes=roi_planes)
    
    # 3. Split points in groups
    shaft_plane = [shift_plane(roi_planes[-1], base_length)]
    base_plane = [flip_plane(shaft_plane[0])]
    shaft_points = filter_by_planes(filtered_points, shaft_plane)
    base_points = filter_by_planes(filtered_points, base_plane)
    # print("Found", len(filtered_points), " matching of", len(branch_coords), "points")

    # 4. Compute the statistic for both groups
    shaft_stats = stats_function(shaft_points, **kwargs)
    base_stats = stats_function(base_points, **kwargs)

    # 5. Evaluate distribution metrics
    mean_dist_shaft = np.mean(shaft_stats)
    std_dist_shaft = np.std(shaft_stats)
    cv_shaft = std_dist_shaft / mean_dist_shaft  # Coefficient of Variation
    mean_dist_base = np.mean(base_stats)
    std_dist_base = np.std(base_stats)
    cv_base = std_dist_base / mean_dist_base  # Coefficient of Variation

    print(f"Total points Shaft: {len(shaft_points)}")
    print(f"Total points Base: {len(base_points)}")
    print(f"Mean {stats_function(None, **kwargs)} Shaft: {mean_dist_shaft:.2f}")
    print(f"Mean {stats_function(None, **kwargs)} Base: {mean_dist_base:.2f}")
    print(f"Standard Deviation Shaft: {std_dist_shaft:.2f}")
    print(f"Standard Deviation Base: {std_dist_base:.2f}")
    print(f"Coefficient of Variation (CV) Shaft: {cv_shaft:.2f}")
    print(f"Coefficient of Variation (CV) Base: {cv_base:.2f}")

    # Interpretation guide:
    # - CV close to 0 (< 0.5) suggests a regular/even grid-like spacing.
    # - CV around 1.0 suggests a random (Poisson) spatial distribution.
    # - CV significantly > 1.0 suggests clustering.
    
    # 6. Run Statistical Tests to compare the two groups
    # Mann-Whitney U test (non-parametric test for difference in distributions/medians)
    mwu_stat, mwu_pvalue = stats.mannwhitneyu(shaft_stats, base_stats, alternative='two-sided')

    # Kolmogorov-Smirnov test (tests if the two full distance distributions differ)
    ks_stat, ks_pvalue = stats.ks_2samp(shaft_stats, base_stats)

    print("\n--- Statistical Comparison of Nearest Neighbor Distances ---")
    print(f"Mann-Whitney U test: statistic = {mwu_stat:.2f}, p-value = {mwu_pvalue:.4e}")
    print(f"Kolmogorov-Smirnov test: statistic = {ks_stat:.4f}, p-value = {ks_pvalue:.4e}")
    
    fig, ax = plt.subplots()
    ax.scatter(all_points[:,0], all_points[:,1], c='grey', s=10)
    # plt.scatter(filtered_points[:,0], filtered_points[:,1], c=filtered_points[:,2])
    ax.scatter(shaft_points[:,0], shaft_points[:,1], c='limegreen', s=10)
    ax.scatter(base_points[:,0], base_points[:,1], c='orange', s=10)
    ax.set_xlabel("X (um)")
    ax.set_ylabel("Y (um)")
    ax.set_title("Vessel branching points")
    ax.set_aspect('equal')
    
    if plot_xlim is not None:
        plt.xlim(plot_xlim)
    if plot_ylim is not None:
        plt.ylim(plot_ylim)
    plt.show()
    
    return (base_points, shaft_points), (base_stats, shaft_stats)
    

def unwind_ribbon_xy(filtered_pcs, k=15, num_segments=10):
    """
    Projects points to XY and unwinds the curved ribbon into a 1D coordinate.
    
    Parameters:
    - filtered_pcs: numpy array of shape (N, 3) containing X, Y, Z.
    - k: number of neighbors for the 2D graph.
    - num_segments: number of discrete segments along the unwound line.
    """
    # 1. Drop Z and work purely in the XY plane
    xy_points = filtered_pcs[:, :2]
    N = xy_points.shape[0]
    
    # 2. Build k-NN graph in 2D space
    print("Building 2D k-NN graph on XY plane...")
    graph = kneighbors_graph(xy_points, n_neighbors=k, mode='distance', include_self=False)
    
    # 3. Automatically find the two extreme tips of the ribbon
    print("Finding ribbon endpoints...")
    dist_from_start = shortest_path(graph, indices=0, directed=False, return_predecessors=False)
    end1 = np.argmax(dist_from_start)
    
    dist_from_end1 = shortest_path(graph, indices=end1, directed=False, return_predecessors=False)
    end2 = np.argmax(dist_from_end1)
    
    # 4. Compute geodesic distance (arc-length) from end1 along the 2D curve
    print("Computing 1D unwound coordinates...")
    coordinate_1d = shortest_path(graph, indices=end1, directed=False, return_predecessors=False)
    
    # Handle any disconnected points
    valid_mask = np.isfinite(coordinate_1d)
    if disconnected := len(valid_mask)-np.sum(valid_mask):
        print(f"WARNING: There are {disconnected} disconnected points!")
    # 5. Segment the 1D coordinate
    max_pos = np.max(coordinate_1d[valid_mask])
    bin_edges = np.linspace(0, max_pos, num_segments + 1)
    segment_ids = np.digitize(coordinate_1d, bin_edges) - 1
    segment_ids[~valid_mask] = -1
    
    return xy_points, coordinate_1d, segment_ids


def compute_segment_densities(xy_points, coordinate_1d, segment_ids, num_segments):
    """
    Computes count, area, and density metrics for each ribbon segment.
    """
    max_coord = np.max(coordinate_1d[segment_ids != -1])
    segment_length = max_coord / num_segments  # Uniform length of each segment along 1D
    
    stats = []
    
    for i in range(1,num_segments+1):
        # Extract points belonging to segment i
        mask = (segment_ids == i)
        pts_in_seg = xy_points[mask]
        count = np.sum(mask)
        
        # Calculate 2D surface area using ConvexHull (if enough points exist)
        if count >= 3:
            try:
                hull = ConvexHull(pts_in_seg)
                area = hull.volume  # In 2D scipy ConvexHull, 'volume' represents the 2D area
            except Exception:
                area = 0.0
        else:
            area = 0.0
            
        # Compute densities
        linear_density = count / segment_length if segment_length > 0 else 0
        surface_density = count / area if area > 0 else 0
        
        stats.append({
            'segment': i,
            'count': count,
            'length': segment_length,
            'area': area,
            'linear_density': linear_density,
            'surface_density': surface_density
        })
        
    return stats


def plot_segment_convex_hulls(xy_points, segment_ids, num_segments):
    """
    Plots the XY points of each ribbon segment and outlines them with their Convex Hulls.
    """
    plt.figure(figsize=(10, 8))
    
    # Use a discrete colormap to distinguish segments clearly
    cmap = plt.get_cmap('rainbow', num_segments)
    
    for i in range(1,num_segments+1):
        mask = (segment_ids == i)
        pts_in_seg = xy_points[mask]
        
        # Skip if there are too few points to form a polygon
        if len(pts_in_seg) < 3:
            if len(pts_in_seg) > 0:
                plt.scatter(pts_in_seg[:, 0], pts_in_seg[:, 1], color=cmap(i), s=10, alpha=0.4)
            continue
            
        # 1. Plot the points for this segment
        plt.scatter(pts_in_seg[:, 0], pts_in_seg[:, 1], color=cmap(i), s=10, alpha=0.6, label=f'Segment {i}')
        
        # 2. Compute and plot the Convex Hull boundaries
        try:
            hull = ConvexHull(pts_in_seg)
            for simplex in hull.simplices:
                plt.plot(
                    pts_in_seg[simplex, 0], 
                    pts_in_seg[simplex, 1], 
                    color=cmap(i), 
                    linewidth=2, 
                    linestyle='-'
                )
        except Exception as e:
            print(f"Skipping segment {i} hull due to error: {e}")

    plt.title("Ribbon Segments and Their Convex Hulls on XY Plane", fontsize=14)
    plt.xlabel("X Coordinate", fontsize=12)
    plt.ylabel("Y Coordinate", fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()
    

def test_density_chisquare(stats):
    """
    Performs a Chi-Square goodness-of-fit test comparing observed cell counts 
    against expected counts proportional to segment area.
    """
    observed_counts = np.array([s['count'] for s in stats])
    areas = np.array([s['area'] for s in stats])
    
    # Handle any segments with zero area/count to avoid division errors
    valid = areas > 0
    obs = observed_counts[valid]
    seg_areas = areas[valid]
    
    # Calculate expected counts proportional to area
    total_cells = np.sum(obs)
    expected_counts = total_cells * (seg_areas / np.sum(seg_areas))
    
    # Run Chi-Square test
    chi2_stat, p_value = chisquare(f_obs=obs, f_exp=expected_counts)
    
    print(f"Chi2 Statistic: {chi2_stat:.4f}")
    print(f"P-value: {p_value:.4e}")
    
    if p_value < 0.05:
        print("Conclusion: Cell densities differ significantly across segments (p < 0.05).")
    else:
        print("Conclusion: No significant difference in cell densities across segments.")
        
    return chi2_stat, p_value


def test_density_kruskal(xy_points, coordinate_1d, segment_ids, num_segments, sub_bins_per_segment=5):
    """
    Sub-divides each segment into smaller windows, calculates local densities, 
    and runs a Kruskal-Wallis test across segments.
    """
    max_coord = np.max(coordinate_1d[segment_ids != -1])
    segment_length = max_coord / num_segments
    
    segment_density_distributions = []
    
    for i in range(1, num_segments+1):
        seg_mask = (segment_ids == i)
        seg_coords = coordinate_1d[seg_mask]
        seg_pts = xy_points[seg_mask]
        
        if len(seg_coords) == 0:
            continue
            
        # Break this segment down into smaller sub-bins
        sub_bin_size = segment_length / sub_bins_per_segment
        seg_start = i * segment_length
        
        local_densities = []
        for b in range(sub_bins_per_segment):
            b_start = seg_start + b * sub_bin_size
            b_end = b_start + sub_bin_size
            
            # Count points in this micro-bin
            in_bin = (seg_coords >= b_start) & (seg_coords < b_end)
            count = np.sum(in_bin)
            
            # Local density (count per sub-bin area/length)
            local_densities.append(count) # or count / sub_bin_area
            
        segment_density_distributions.append(local_densities)
        
    # Run Kruskal-Wallis test across the segments
    stat, p_value = kruskal(*segment_density_distributions)
    
    print(f"Kruskal-Wallis H-statistic: {stat:.4f}")
    print(f"P-value: {p_value:.4e}")
    
    if p_value < 0.05:
        print("Conclusion: Significant variation in local densities between segments (p < 0.05).")
    else:
        print("Conclusion: No statistically significant difference found across segments.")
        
    return stat, p_value


def count_branching_pts_in_hulls(xy_points, segment_ids, num_segments, vessel_branching_pts):
    """
    Computes the number and density of vessel branching points inside 
    the convex hull of each ribbon segment.
    
    Parameters:
    - xy_points: (N, 2) array of cell XY coordinates.
    - segment_ids: (N,) array of segment indices for each cell.
    - num_segments: int, total number of segments.
    - vessel_branching_pts: (M, 2) or (M, 3) array of vessel branching point coordinates.
    
    Returns:
    - hull_vessel_stats: List of dicts containing segment stats, vessel counts, and vessel densities.
    """
    # Ensure branching points are in 2D (XY plane)
    vessels_xy = vessel_branching_pts[:, :2]
    
    hull_vessel_stats = []
    
    for i in range(1,num_segments+1):
        mask = (segment_ids == i)
        pts_in_seg = xy_points[mask]
        
        # Need at least 3 points to form a 2D convex hull
        if len(pts_in_seg) < 3:
            hull_vessel_stats.append({
                'segment': i,
                'vessel_count': 0,
                'area': 0.0,
                'vessel_density': 0.0
            })
            continue
            
        try:
            hull = ConvexHull(pts_in_seg)
            hull_vertices = pts_in_seg[hull.vertices]
            area = hull.volume  # 2D area of the hull
            
            # Create a Matplotlib Path polygon representing the hull boundary
            hull_path = Path(hull_vertices)
            
            # Check which vessel branching points are inside the hull boundary
            is_inside = hull_path.contains_points(vessels_xy)
            vessel_count = np.sum(is_inside)
            
            # Calculate vessel density (vessel branching points per unit area)
            vessel_density = vessel_count / area if area > 0 else 0.0
            
            hull_vessel_stats.append({
                'segment': i,
                'vessel_count': vessel_count,
                'area': area,
                'vessel_density': vessel_density,
                'inside_mask': is_inside  # Boolean mask for plotting/filtering
            })
            
        except Exception as e:
            print(f"Error computing hull for segment {i}: {e}")
            hull_vessel_stats.append({
                'segment': i,
                'vessel_count': 0,
                'area': 0.0,
                'vessel_density': 0.0
            })
            
    return hull_vessel_stats


def analyze_density_correlation(stats, vessel_stats):
    """
    Extracts cell and vessel densities from segment statistics and computes 
    Pearson and Spearman correlations.
    
    Parameters:
    - stats: List of dicts from your cell density step (must contain 'surface_density').
    - vessel_stats: List of dicts from your vessel counting step (must contain 'vessel_density').
    """
    # Extract densities, aligning by segment index
    segments = []
    cell_dens = []
    vessel_dens = []
    
    # Create a quick lookup for vessel stats
    vessel_dict = {v['segment']: v['vessel_density'] for v in vessel_stats}
    
    for s in stats:
        seg_id = s['segment']
        if seg_id in vessel_dict and s['area'] > 0:
            segments.append(seg_id)
            cell_dens.append(s['linear_density'])
            vessel_dens.append(vessel_dict[seg_id])
            
    cell_dens = np.array(cell_dens)
    vessel_dens = np.array(vessel_dens)
    
    # 1. Compute Pearson Correlation (linear)
    pearson_r, pearson_p = pearsonr(cell_dens, branch_point_linear_densities)
    
    # 2. Compute Spearman Correlation (rank-based / monotonic)
    spearman_rho, spearman_p = spearmanr(cell_dens, branch_point_linear_densities)
    
    print(f"--- Correlation Results ---")
    print(f"Pearson r:  {pearson_r:.4f} (p-value: {pearson_p:.4f})")
    print(f"Spearman ρ: {spearman_rho:.4f} (p-value: {spearman_p:.4f})")
    
    # 3. Plotting the correlation
    plt.figure(figsize=(7, 6))
    plt.scatter(cell_dens, vessel_dens, color='purple', s=60, edgecolors='k', alpha=0.8, label='Segments')
    
    # Add a linear trendline (Best fit line)
    m, b = np.polyfit(cell_dens, vessel_dens, 1)
    plt.plot(cell_dens, m * cell_dens + b, color='blue', linestyle='--', label=f'Trendline (r = {pearson_r:.2f})')
    
    plt.title("Purkinje Cell Density vs. Vessel Branching Density", fontsize=13)
    plt.xlabel("Purkinje Cell Surface Density (Cells / Area)", fontsize=11)
    plt.ylabel("Vessel Branching Density (Branches / Area)", fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.show()
    
    return pearson_r, pearson_p, spearman_rho, spearman_p


def aggregate_imaris_vessel_volumes(csv_path, ims_path, xy_points, coordinate_1d, segment_ids, num_segments):
    """
    Loads Imaris segment volumes, maps them to 3D midpoints using the .ims file,
    and aggregates total vessel volume per ribbon segment.
    """
    # 1. Load the Imaris segment volume CSV
    # (Skip the first metadata line if present, or read with header=1)
    df_vol = pd.read_csv(csv_path, skiprows=1, sep=';')
    # Clean up column names / data types
    df_vol['Segment Volume'] = df_vol['Segment Volume'].astype(str).str.replace(',', '.').astype(float)
    
    # 2. Extract vessel segment positions from the .ims file
    with h5py.File(ims_path, 'r') as f:
        vertices = f['Scene8/Content/Filaments0/Vertex'][:] # Contains PositionX, PositionY, PositionZ, Radius
        dendrite_segments = f['Scene8/Content/Filaments0/DendriteSegment'][:] # Links segments to vertices
        
    # Compute a 3D midpoint for each vessel segment
    vessel_segment_midpoints = []
    for seg in dendrite_segments:
        v_begin = vertices[seg['IndexDendriteSegmentVertexBegin']]['PositionX'], vertices[seg['IndexDendriteSegmentVertexBegin']]['PositionY']
        v_end = vertices[seg['IndexDendriteSegmentVertexEnd']]['PositionX'], vertices[seg['IndexDendriteSegmentVertexEnd']]['PositionY']
        midpoint_xy = np.array([(v_begin[0] + v_end[0]) / 2.0, (v_begin[1] + v_end[1]) / 2.0])
        vessel_segment_midpoints.append(midpoint_xy)
        
    vessel_segment_midpoints = np.array(vessel_segment_midpoints)
    
    # 3. Map vessel segments to your ribbon segments using a spatial nearest-neighbor 
    # or by checking which convex hull / coordinate bin they fall into
    # (For simplicity, we can find the closest Purkinje cell or map via coordinate range)
    
    max_coord = np.max(coordinate_1d[segment_ids != -1])
    seg_length = max_coord / num_segments
    
    ribbon_vessel_volumes = {i: 0.0 for i in range(num_segments)}
    
    # Iterate through each vessel segment and assign it to a ribbon segment
    # (Assuming the order in dendrite_segments matches the rows in segment-value.csv)
    for idx, row in df_vol.iterrows():
        if idx >= len(vessel_segment_midpoints):
            break
        v_xy = vessel_segment_midpoints[idx]
        
        # Find the closest Purkinje cell in XY to map it to the 1D ribbon coordinate
        distances = np.linalg.norm(xy_points - v_xy, axis=1)
        nearest_cell_idx = np.argmin(distances)
        
        # Get the ribbon segment ID of that nearest cell
        ribbon_seg = segment_ids[nearest_cell_idx]
        
        if ribbon_seg != -1:
            ribbon_vessel_volumes[ribbon_seg] += row['Segment Volume']
            
    return ribbon_vessel_volumes