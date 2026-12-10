from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from simple_parsing import field

from spaghetti.args import DENSITY_PEAK_ALPHA, SpaghettiArgs


@dataclass(kw_only=True)
class HairArgs(SpaghettiArgs):
    """Arguments of train_hair.py."""

    head_mesh_file: str = ""               # head mesh (OBJ) in the scene frame: one head primitive per triangle at the start; "" = <src>/head_normalized.obj
    mask_dir: str = ""                     # hair/ and head/ masks (16-bit PNG); a head_guard_grid_v1.pt here replaces the computed head grid; "" = <src>/masks
    start_points_file: str = ""            # torch file of the strand start points: "tri" and "bary" on head_mesh_file; "" = computed into cache_dir
    guide_strands_file: str = ""           # torch file of the guide strands ("vertices", "offsets"); the strands start as their children; "" = computed into cache_dir
    orientation: str = field(default="on", choices=["on", "off"])  # orientation loss on the Gabor orientation maps
    orientation_maps: str = ""             # folder of the Gabor orientation maps (angles/, vars/) of the training views; "" = computed into cache_dir
    cache_dir: str = ""                    # folder of the derived files; "" = cache/<dataset>/<scene name> under the repository root
    start_point_count: int = 30000         # number of strand start points that the scalp cut samples
    guide_start: str = field(default="segment_field", choices=["segment_field", "mvs"])  # computed guides: from a general reconstruction, or from a raw mesh of COLMAP (Dr.Hair)
    colmap: str = "colmap"                 # COLMAP executable of guide_start mvs (COLMAP 3.12.3 with CUDA)
    turning_angle_loss: str = field(default="on", choices=["on", "off"])  # turning angle loss of the strands
    direction_loss: str = field(default="on", choices=["on", "off"])  # direction loss of nearby strands
    head_projection: str = field(default="on", choices=["on", "off"])  # projection of the strand vertices out of the head
    lambda_turning_angle: float = 0.00195  # weight of the turning angle loss, over the strand count
    lambda_direction: float = 0.0047       # weight of the direction loss, over the strand count
    lambda_distance: float = 10.0          # weight of the distance of the strand vertices to the hair mask; 0 = off
    lambda_coverage: float = 10.0          # weight of the hair-mask coverage loss of the strands; 0 = off
    lr_strand_width: float = 0.01          # Adam LR of the logit of the strand width
    polyline_merge: bool = False           # off: the strands are polylines from the start, and the hair loop has no merge events
    polyline_attraction: str = field(default="off", choices=["on", "off"])  # "off": the hair loop has no endpoint attraction loss


# Units.
# Frame of the hair data: one millimetre in scene units (8.969 units per metre, from hairstyle 380).
UNITS_PER_MM = 0.008969097229361594

# Training schedule.
STRAND_TOPOLOGY_EVERY = 200          # iterations between two growth events of the strands
STRAND_TOPOLOGY_END_FRACTION = 0.8   # the growth events stop at this fraction of the iterations
HEAD_WARMUP = 1000                   # the head primitives train alone before this iteration
HEAD_DENSIFY_FROM = 500              # the densification of the head primitives starts after this iteration
HEAD_DENSIFY_UNTIL = 15_000          # the densification of the head primitives stops before this iteration
HEAD_DENSIFY_EVERY = 100             # iterations between two densification steps
HEAD_SIZE_LIMIT_FROM = 3_000         # the world-size prune acts after this iteration

# Coverage and orientation losses.
LAMBDA_HEAD_COVERAGE = 0.1           # weight of the head-mask coverage loss of the head primitives
COVERAGE_EXCESS_WEIGHT = 0.5         # weight of the strand coverage outside the hair mask
LAMBDA_ORIENTATION = 0.1             # weight of the orientation loss
ORIENTATION_COVERAGE_MIN = 1.0 / 255.0  # a pixel of the orientation loss needs at least this strand coverage
ORIENTATION_COHERENCE_MIN = 0.1      # a pixel of the orientation loss needs at least this coherence

# Distance to the hair mask.
HAIR_MASK_THRESHOLD = 0.05           # a pixel is hair when the 3 x 3 maximum of the hair mask is at least this value
GROWTH_DISTANCE_VIEWS = 3            # a new tip over non-hair pixels in front of the head in this many views does not extend

# Strands.
# Strand segments: shared vertices, a frozen opacity and one learned round kernel width.
STRAND_KERNEL_WIDTH = 0.0024         # largest 1/e width W_MAX of the strand kernel
STRAND_LENGTH_SCALE = 0.0024         # length scale of the split, joint and head distance thresholds
STRAND_OPACITY = 0.99                # frozen opacity theta of a strand segment
STRAND_EXTEND_STEP = 0.1             # length of one tip extension
STRAND_EXTEND_MAXLEN = 5.0           # a strand with this active arclength does not extend
STRAND_HULL_CARVE_VIEWS = 3          # a new tip on background in this many views is not added
STRAND_HULL_RETRACT_VIEWS = 4        # a tip on background in this many views retracts
STRAND_HULL_BG_THRESH = 0.05         # a pixel with mean |GT - background| below this value is background
STRAND_SPLIT_GRAD_THRESH = 1e-4      # lower bound of the two lateral EMA gradients of a split
STRAND_SPLIT_COS = -0.5              # a split needs a lateral EMA cosine below this value
STRAND_EMA_DECAY = 0.95              # decay of the EMA of the strand vertex gradient
STRAND_LOG_SCALE = math.log(STRAND_KERNEL_WIDTH)
STRAND_OPACITY_LOGIT = math.log(STRAND_OPACITY / (1.0 - STRAND_OPACITY))
# Learned strand width w = W_MIN + (W_MAX - W_MIN) sigmoid(theta), one theta for all strands.
W_MIN = 0.0001                       # smallest strand width
W_MAX = STRAND_KERNEL_WIDTH          # largest strand width
THETA_START = 4.0                    # start logit
THETA_CLAMP = 7.0                    # theta stays in [-THETA_CLAMP, THETA_CLAMP] after each Adam step

# Guide strands.
# Children of the guide strands (the initialization of Dr.Hair).
GUIDE_COUNT = 4                      # guides of one child: the four with the nearest start points
GUIDE_WEIGHT_FLOOR = 1.0 * UNITS_PER_MM      # the weight of a guide is proportional to 1 / max(d, 1 mm)
GUIDE_SAMPLE_STEP = 1.0 * UNITS_PER_MM       # arclength step of the child samples on the longest guide
GUIDE_SEGMENT_LENGTH = 11.0 * UNITS_PER_MM   # a child of length L takes max(1, round(L / 11 mm)) segments
GUIDE_CHUNK = 1024                           # children of one chunk of the hierarchy build

# Head primitives.
# Head primitives: one zero-length segment per triangle of the head mesh at the start, bound to that triangle.
HEAD_START_OPACITY = 0.1             # theta of a head primitive at the start
HEAD_START_RGB = 0.5                 # base colour of a head primitive at the start
HEAD_PEAK_K_MIN = 1e-12              # the amplitude divides by max(K, this value)
# Position and scale regularizers of GaussianAvatars in the frame of the triangle.
HEAD_XYZ_REG = 0.01                  # weight of the position regularizer
HEAD_XYZ_THRESHOLD = 1.0             # free distance, in units of the triangle scale k
HEAD_SCALE_REG = 1.0                 # weight of the scale regularizer
HEAD_SCALE_THRESHOLD = 0.6           # free standard deviation, in units of k
# Adaptive density control of the head primitives (3DGS values), with no opacity reset.
HEAD_DENSIFY_GRAD = 0.0002           # densification threshold of the mean NDC gradient norm
HEAD_PERCENT_DENSE = 0.01            # clone below, split above this fraction of the scene extent
HEAD_SPLIT_COUNT = 2                 # children of one split
HEAD_SPLIT_SCALE_DIVISOR = 0.8 * HEAD_SPLIT_COUNT  # a child takes sigma / (0.8 N)
HEAD_PRUNE_THETA = 0.005 / DENSITY_PEAK_ALPHA      # prune below this theta
HEAD_WORLD_LIMIT = 0.1               # prune above this fraction of the scene extent
HEAD_CAP = 100_000                   # the active head primitives stop growing here

# Head projection.
# Projection of the strand vertices out of the head, on the signed distance grid of the head.
HEAD_GRID_NAME = "head_guard_grid_v1.pt"          # file of the grid in mask_dir
HEAD_PROJECTION_MARGIN = STRAND_LENGTH_SCALE      # a projected vertex keeps d >= margin - epsilon
HEAD_PROJECTION_EPS = 1e-6                        # epsilon, in scene units
HEAD_PROJECTION_STEPS = 10                        # largest number of steps of one projection
HEAD_PROJECTION_STEP_LENGTH = 0.5 * UNITS_PER_MM  # largest length of one step
HEAD_PROJECTION_GRAD_FLOOR = 0.01                 # a step divides by max(|grad d|^2, this value)
HEAD_PROJECTION_GRAD_MIN = 0.1                    # the projection fails at a step with |grad d| below this value
HEAD_PROJECTION_PATH_LIMIT = 3.0 * UNITS_PER_MM   # the projection fails above this path length
HEAD_PROJECTION_PIN_BAND = 0.05 * UNITS_PER_MM    # a vertex with d < margin + this value is pinned

# Strand regularizers.
ORIENTATION_VAR_FLOOR = 1e-7         # confidence w = 1 / ((var / pi^2)^2 + this value), as in Gaussian Haircut
DIRECTION_EPS = 0.25                 # epsilon of the direction colour, in px^2
JOINT_ANGLE_GUARD = 1e-12            # added to |t x t'|^2 in the turning angle
JOINT_MIN_LENGTH = 2.0 * STRAND_LENGTH_SCALE  # a vertex with a shorter segment takes no turning angle loss
# Direction loss of nearby strands: a field of the directions of the well-seen segments of other strands.
DIRECTION_MIN_LENGTH = 2.0 * STRAND_LENGTH_SCALE  # a shorter segment takes no part in the field or the loss
DIRECTION_SOURCE_PERCENT = 30        # the sources are this share of the segments, by exposure
DIRECTION_RADIUS = 5.0 * UNITS_PER_MM  # a neighbour midpoint lies nearer than this radius R
DIRECTION_NEIGHBOURS = 256           # largest number of neighbours of one segment
DIRECTION_SUPPORT_MIN = 1.0          # a target needs the support W >= this value
DIRECTION_COHERENCE_MIN = 0.25       # a target needs the coherence c >= this value
DIRECTION_QUERY_START = 64           # first number of nearest sources of a k-d tree query
DIRECTION_QUERY_ENTRIES = 1 << 21    # largest number of listed sources in one query
DIRECTION_EIGH_BATCH = 1 << 16       # matrices of one batched eigen-solve

# Strand evaluation.
# Match rule of Dr.Hair: a sample matches when a sample of the other set lies within the distance and the angle.
THRESHOLDS = ((2.0, 20.0), (3.0, 30.0), (4.0, 40.0))  # (millimetres, degrees); the angle is undirected
RESAMPLE_MM = 0.5                    # both strand sets take one sample per 0.5 mm of arclength
NEIGHBOURS = 32                      # nearest samples of the first query
NEIGHBOUR_BUDGET = 16_000_000        # neighbour entries of one query block
STRAND_CHUNK = 4096                  # strands of one resampling block
# Strays: a vertex in front of the head over a pixel outside the hair mask in STRAY_VIEWS training views or more.
STRAY_HAIR = 0.05                    # a pixel is outside the hair when the 3 x 3 maximum of the hair mask is below this value
STRAY_FACE = 0.5                     # a stray pixel is on the face when the head mask is at least this value
STRAY_DEPTH_MM = 1.0                 # a vertex counts when it lies at least this distance in front of the head mesh
STRAY_VIEWS = 3                      # a vertex is a stray in this many training views or more

# Inputs.
# Inputs of a hair run: the given files of the scene folder, and the derived files of the cache folder.
REPOSITORY = Path(__file__).resolve().parents[2]  # root of the repository
GENERAL_CONFIG = REPOSITORY / "configs" / "hair" / "general.yml"  # config of the general reconstruction of the guides
HEAD_MESH_NAME = "head_normalized.obj"   # head mesh of the scene folder
MASK_FOLDER = "masks"                    # mask folder of the scene folder
SCALP_FOLDER = "scalp"                   # scalp patch, optional FLAME head and FLAME regions of the scene folder
FLAME_MASKS_NAME = "FLAME_masks.pkl"     # vertex ids of the FLAME regions, in the scalp folder
START_POINTS_NAME = "start_points.pt"    # derived files of the cache folder
ORIENTATION_NAME = "orientation"
GENERAL_NAME = "general"
GUIDES_NAME = "guides.pt"
MVS_NAME = "mvs"
GUIDES_MVS_NAME = "guides_mvs.pt"
# Arguments of calc_orients: the argparse defaults of calc_orientation_maps.py of Gaussian Haircut.
ORIENTATION_ARGUMENTS = (0.4, 10, 1, 180, 1, 1, 1, 64)  # DoG sigmas, frequencies, filters, sigmas x, y, offsets, patch

# Start points.
# Scalp cut of Gaussian Haircut (extract_non_visible_head_scalp.py) on the scalp patch of Neural Haircut.
SCALP_PATCH_VERTICES = "new_scalp_vertex_idx.pth"  # FLAME vertex ids of the scalp patch, in the scalp folder
SCALP_PATCH_FACES = "new_scalp_faces.pth"          # faces of the scalp patch in patch vertex ids, in the scalp folder
CUT_MESH_NAME = "flame_head.obj"     # optional FLAME head of the scalp folder; the cut runs on it when it exists
HAIR_PROBABILITY_MIN = 0.5           # a patch vertex stays when its hair probability is above this value
SEEN_FRACTION_MIN = 0.1              # or when fewer than this fraction of the training views see it
MASK_DILATION = 5                    # side of the square that dilates the hair and body masks, in pixels
TRANSFER_DISTANCE = 3.0 * UNITS_PER_MM  # a head face takes a kept face of the cut mesh at most this far from its centroid
TIE_TOLERANCE = 1e-9                 # two faces tie when their distances differ by at most this value
SAMPLER_SEED = 0                     # seed of the sampling by area

# Head grid.
# Signed distance grid of the head: d < 0 inside the head component, closed by a fan at each boundary loop.
GRID_SIZE = 256                      # samples of the grid on each axis
GRID_MARGIN = 0.1                    # margin of the grid box on each side, as a fraction of the head extent
GRID_DELTA = 0.0359                  # 4 mm in scene units, stored in the grid file
FLAME_VERTEX_COUNT = 5023            # vertices of a FLAME head mesh
FLAME_COMPONENT_SIZES = [3931, 546, 546]  # vertices of the FLAME head component and of the two eyeballs
NECK_LOOP_EDGES = 30                 # edges of the neck loop of the FLAME head component
MOUTH_LOOP_EDGES = 32                # edges of the mouth loop of the FLAME head component
QUERY_CHUNK = 4_000_000              # points of one Warp launch

# Computed guide strands.
# Guide strands of Dr.Hair from a general reconstruction: hair segments, oriented points, then a direction field.
MASK_THRESHOLD = 0.5                 # a pixel is hair (or foreground, for the sum of the masks) at this mask value or more
HAIR_VOTE_SHARE = 0.5                # a hair segment is over hair in at least this share of the views that see it
LENGTH_FLOOR_MM = 2.0                # a shorter hair segment gives no oriented point
# Oriented points: smoothing, then the global sign of Dr.Hair on a voxel graph.
SMOOTH_SIGMA_MM = 2.0                # standard deviation s of the smoothing kernel
SMOOTH_RADIUS_SIGMAS = 3.0           # the smoothing reads the points nearer than this many s
SMOOTH_PASSES = 2                    # passes of the smoothing
SMOOTH_BLOCK = 20_000                # query points of one block of the smoothing
VOXEL_MM = 3.0                       # voxel size of the global sign
GRAPH_K = 8                          # nearest voxels of each voxel in the graph
SIGN_TRIALS = 100                    # spanning trees of the global sign
XI_MAX = 0.2                         # each tree scales the edge weights by 1 + xi, xi uniform in [0, XI_MAX]
SIGN_SEED = 0                        # seed of xi
KEEP_COS = math.cos(math.radians(30.0))  # a point leaves when its line is more than 30 deg from the line of its voxel
DOWN = (0.0, -1.0, 0.0)              # down direction of the scene frame
# Direction field on a grid: the Laplace equation between the oriented points and the scalp, then traces from the roots.
CELL_MM = 2.0                        # cell size of the field grid
SOR_OMEGA = 1.8                      # relaxation factor of the red-black SOR
SOR_TOLERANCE = 1e-5                 # a component stops when the largest change of one sweep is below this value
SOR_MAX_SWEEPS = 5000                # largest number of sweeps of one component
NORM_GUARD = 1e-3                    # a cell with |f| below this value has no field
SCALP_TIE = 1e-6                     # two faces tie as the closest face when their distances differ by at most this value
GUIDE_STRANDS = 653                  # roots of the guide strands, by farthest-point sampling (Dr.Hair)
FPS_SEED = 0                         # seed of the first root of the farthest-point sampling
STEP_MM = 1.0                        # step of the traces (RK2)
MAX_LENGTH_MM = 600.0                # a trace stops at this length
MIN_LENGTH_MM = 1.0                  # a shorter trace gives no guide strand
SEGMENT_MM = 11.0                    # a guide strand of length L takes max(1, round(L / 11 mm)) segments
LOOKUP_CHUNK = 2_000_000             # cell centres of one lookup in the head grid

# MVS start.
# MVS start of Dr.Hair: a raw mesh of COLMAP from the known cameras, its hair vote, then oriented points of the Gabor maps.
SIFT_MAX_IMAGE_SIZE = 1200           # SIFT at the full image width
AUTO_SOURCE_COUNT = 20               # source views of a view, as "__auto__, 20" of COLMAP; also the fallback count
AUTO_MIN_TRIANGULATION_ANGLE_DEG = 1.0  # PatchMatchStereo.min_triangulation_angle of COLMAP
AUTO_ANGLE_PERCENTILE = 75.0         # percentile of the triangulation angles of two views in COLMAP
FALLBACK_DEPTH_RANGE = (6.0, 11.0)   # depth range of a view without source views: camera distance 8.5 -+ scene radius 2.5
PMVS_OPTION = "option-all"           # option file of the PMVS workspace of image_undistorter
DEPTH_TOL_MM = 2.0                   # a view sees a point within this distance of the depth of the raw mesh
MERGE_VOXEL_MM = 1.0                 # the hair pixels of all views merge in voxels of this size
N_EFF_MIN = 3.0                      # an oriented point needs this effective number of views
RAW_MESH_NAME = "raw_mesh.ply"       # raw mesh in the MVS folder
HAIR_VOTE_NAME = "raw_mesh_hair_vote.npz"  # hair flags of the raw-mesh vertices in the MVS folder

# Scene folders.
# Frame of the scene: each hairstyle takes the centre (metres) and the scale (units per metre) of GeomHair model 380.
SCENE_CENTER = np.array([-0.006382197141647339, 1.6876536011695862, -0.03693801909685135])
SCENE_SCALE = 8.969097229361594
POINTS_PER_STRAND = 100              # points of one strand in the PLY file, strand after strand
HAIR_RADIUS_M = 0.00013333           # radius of a strand, in metres
# Cameras on a spherical cap that look at the origin; view i is a test view when i % TEST_EVERY == TEST_EVERY - 1.
NUM_VIEWS = 100
TEST_EVERY = 8
WIDTH, HEIGHT = 1200, 800            # image size, in pixels
FOVX = 0.889                         # horizontal field of view, in radians
CAMERA_DISTANCE = 8.5                # distance of each camera from the origin
ELEVATION_DEG = (-15.0, 75.0)        # sin(elevation) is uniform between these limits
NEAR, FAR = 0.1, 100.0               # clip planes of the projection
# Soft masks: an ID pass at SUPERSAMPLE x the image size, a Gaussian pixel filter, then a box downsample.
SUPERSAMPLE = 8
PIXEL_SIGMA = 0.5                    # sigma of the pixel filter, in output pixels
TUBE_SIDES = 6                       # a strand segment is a hexagonal tube
MAX_BUFFER_BYTES = 1 << 30           # largest vertex buffer of one draw call

# Yuksel hair models.
# (x, y, z) of head_prior.obj = (y, z, x) of woman.obj. The rotation has no fit: the hair keeps its gravity direction.
WOMAN_TO_PRIOR = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
HEAD_GROUP, EYE_GROUP = "Hatun_Kafa", "Goz_Sol"  # name prefixes of the head group and the eye groups of woman.obj
CRANIUM_FRACTION = 0.3               # the cranium is the head above eye level + this fraction of (top - eye level)
ICP_START_SCALE = 0.00325            # metres per unit of woman.obj at the start of the ICP
ICP_MAX_ITERATIONS = 5000
ICP_TOLERANCE = 1e-9                 # the ICP stops when the RMS move of the cranium in one iteration is below this (m)
STIFFNESS_WEIGHTS = (100.0, 50.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5)  # weights of the non-rigid ICP, in this order
NICP_MAX_ITERATIONS = 10             # largest number of iterations for one stiffness weight
NICP_TOLERANCE = 1e-5                # the iterations of one stiffness weight stop below this RMS move (m)
NICP_GAMMA = 1.0                     # weight of the translation in the stiffness term
MAX_NORMAL_ANGLE_DEG = 60.0          # the non-rigid ICP rejects a correspondence above this normal angle
MAX_DISTANCE_M = 0.020               # the non-rigid ICP rejects a correspondence above this distance (m)
