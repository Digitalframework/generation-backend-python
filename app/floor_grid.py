"""A perspective-correct checkerboard on the room's floor, for checking the room.

The grid lives on the reconstructed floor in metres, not in image pixels:

    P(i, j) = O + i·s·u + j·s·v

    s   cell size, 0.80 m by default
    u   along the back wall, pointing to the right of the photo
    v   from the camera toward the back wall
    O   front-left origin: A1 is the near-left cell, letters grow to the
        right (A, B, C ...), numbers grow toward the back wall (1, 2, 3 ...)

The grid covers the floor the photo shows. A1 is the near-left corner of that
floor; the last column and row are cut by the right and back walls. A wall
plane only sharpens an edge when it agrees with the floor (within SNAP_M), so
a false "wall" such as an open door leaf cannot shift the grid. Every cell is
projected through the VGGT camera (pixel ~ K·P), clipped to the floor below
the wall line, and cut where VGGT sees something standing on the floor.

Every cell is 80 cm on the floor however it looks in the photo. A board whose
squares do not look square, or whose lines do not run parallel to the walls,
shows the reconstruction (or the camera-height guess) is off before any
tokens are spent on a generation.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CELL_M = 0.80
MAX_CELLS_PER_AXIS = 40  # a 32 m room; beyond that the floor fit is wrong anyway
NEAR_CLIP_M = 0.15  # cells are cut off this close in front of the camera
SNAP_M = 0.35  # a wall this close to the floor's edge becomes the grid's edge
# How far (share of photo height) a baseboard line may sit below the floor edge
# VGGT sees. More than this and floor continues past the line: not a wall.
BASEBOARD_BELOW_FLOOR = 0.03
# What counts as furniture standing on the floor, to cut out of the board.
# A wide-angle photo bends the reconstructed floor up by 10 cm and more toward
# the edges and the back, so "above the plane" alone cuts holes into bare
# floor. An object must be a solid blob that rises to OBJECT_PEAK_M somewhere.
OBJECT_MIN_M = 0.15  # pixels at least this high can belong to an object
# The floor layer (`_floor_layer`): grown from pixels this close to the floor,
FLOOR_SEED_M = 0.05
# across neighbours whose height differs by less than this (a desk edge does not),
FLOOR_STEP_M = 0.05
# and closing enclosed gaps up to this share of the photo (glare, specks).
FLOOR_GAP_MAX_AREA = 0.01
OBJECT_PEAK_M = 0.30  # ... and the blob must reach this height (seat height)
OBJECT_MIN_AREA = 0.004  # ... and cover this share of the photo

# Eight strong colours, drawn half transparent so the floor shows through.
# Cell (i, j) takes PALETTE[(i + 3j) % 8]: the step is 1 to the side, 3 to
# the front or back and 4 or 2 diagonally, none of them a multiple of 8, so no
# cell touches another of its colour - not even at a corner.
PALETTE = (
    (231, 76, 60),  # red
    (52, 120, 220),  # blue
    (241, 196, 15),  # yellow
    (26, 188, 196),  # teal
    (243, 130, 40),  # orange
    (155, 89, 182),  # purple
    (46, 170, 90),  # green
    (225, 80, 150),  # pink
)
FILL_ALPHA = 140
LINE = (255, 255, 255, 150)
LABEL_SIDE_M = 0.5  # labels are painted on the floor in a 50 cm square


def cell_colour(i, j):
    return PALETTE[(i + 3 * j) % len(PALETTE)] + (FILL_ALPHA,)


@dataclass
class FloorGrid:
    origin: np.ndarray  # metres, camera frame, on the floor
    u: np.ndarray  # unit, along the back wall, to the right of the photo
    v: np.ndarray  # unit, toward the back wall
    cell_m: float
    columns: int
    rows: int
    aligned_to: str  # "back wall" or "camera"

    def corner(self, i, j):
        return self.origin + self.u * (i * self.cell_m) + self.v * (j * self.cell_m)

    def area(self, points):
        """Bounding cell range of the visible part of a metric footprint."""
        local = np.asarray(points) - self.origin
        coords = np.column_stack((local @ self.u, local @ self.v)) / self.cell_m
        lo = np.floor(coords.min(axis=0) + 1e-8).astype(int)
        hi = np.maximum(lo, np.ceil(coords.max(axis=0) - 1e-8).astype(int) - 1)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [self.columns - 1, self.rows - 1])
        if np.any(lo > hi):
            return None
        start, end = self.label(*lo), self.label(*hi)
        return start if start == end else f"{start} to {end}"

    def label(self, i, j):
        return f"{column_name(i)}{j + 1}"


def column_name(index):
    """0 -> A, 25 -> Z, 26 -> AA."""
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(ord("A") + rest) + name
    return name


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _room_edges(geometry, photo, *, recover_wall=False):
    """Find long baseboard runs near the reconstructed floor/wall junction."""
    import cv2

    width, height = geometry.size
    scale = min(1., 900 / max(width, height))
    gray = np.asarray(photo.convert("L").resize((max(1, round(width * scale)),
                                                max(1, round(height * scale)))))
    if min(gray.shape) < 16:
        return geometry, None
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return geometry, None
    segments = []
    for x1, y1, x2, y2 in detected[:, 0] / scale:
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if x2 - x1 < .035 * width:
            continue
        slope = (y2 - y1) / (x2 - x1)
        offset = y1 - slope * x1
        xs = np.linspace(x1, x2, 11).astype(int).clip(0, width - 1)
        ys = slope * xs + offset
        # Signed: positive = the line is lower in the photo (closer) than where
        # VGGT sees the floor end. A baseboard can sit above that edge (the
        # wall's foot hidden behind furniture) but never below it: floor seen
        # beyond a line means the line is a mat, a step or a sofa edge.
        below = np.nanmedian(ys - geometry.floor_v[xs])
        if (-.16 * height < below < BASEBOARD_BELOW_FLOOR * height
                and y1 > geometry.horizon_y(x1) and y2 > geometry.horizon_y(x2)):
            segments.append((x1, x2, slope, offset))

    runs = []
    for x1, x2, slope, offset in segments:
        # Join fragments of the same baseboard, including its two narrow edges.
        covered = np.zeros(width, bool)
        offsets = []
        for left, right, m, c in segments:
            residuals = (m - slope) * np.array([left, right]) + c - offset
            if max(abs(residuals)) < .014 * height and abs(m - slope) < .08:
                covered[int(left):int(right) + 1] = True
                offsets.append(min(residuals))
        xs = np.flatnonzero(covered)
        if len(xs) < .09 * width:
            continue
        bottom = offset + max(offsets)
        y = slope * xs + bottom
        if np.nanmedian(y - geometry.floor_v[xs]) > BASEBOARD_BELOW_FLOOR * height:
            continue  # joined run ended up in front of the visible floor
        error = np.nanmedian(np.abs(y - geometry.floor_v[xs])) / height
        if (y[0] <= geometry.horizon_y(xs[0]) + 1
                or y[-1] <= geometry.horizon_y(xs[-1]) + 1):
            continue
        runs.append((len(xs) / (1 + 5 * error), slope, bottom, xs[0], xs[-1]))

    # The back wall spans the image laterally. Side walls must meet its end,
    # then descend toward the corresponding outside edge of the photograph.
    backs = [r for r in runs if abs(r[1]) < .35 and r[4] - r[3] > .21 * width]
    if not backs:
        return geometry, None

    def transverse_support(run):
        score, m, c, lo, hi = run
        direction = _unit(geometry.floor_point(hi, m * hi + c)
                          - geometry.floor_point(lo, m * lo + c))
        return score * abs(direction[0]) ** 2

    _, slope, offset, left, right = max(backs, key=transverse_support)
    xs = np.arange(width)
    profile = slope * xs + offset
    supported = (xs >= left - .035 * width) & (xs <= right + .035 * width)
    corner_pixels = []
    for side, end in [(-1, left), (1, right)]:
        matches = []
        for score, m, c, lo, hi in runs:
            if side * (m - slope) < .18:
                continue
            corner = (offset - c) / (m - slope)
            tip = hi if side == -1 else lo
            if abs(corner - end) < .1 * width and abs(corner - tip) < .1 * width:
                matches.append((score, m, c, lo, hi))
        if matches:
            _, m, c, lo, hi = max(matches)
            corner_x = (offset - c) / (m - slope)
            corner_pixels.append(corner_x)
            profile = np.maximum(profile, m * xs + c)
            supported |= (xs >= min(lo, end) - .035 * width) & (xs <= max(hi, end) + .035 * width)

    profile = np.where(supported, np.clip(profile, 0, height), geometry.floor_v)
    p = geometry.floor_point(left, slope * left + offset)
    q = geometry.floor_point(right, slope * right + offset)
    direction = _unit(q - p)
    refined = replace(geometry, floor_v=profile)
    if recover_wall and corner_pixels:
        from .placement_plan import Wall

        inward = _unit(np.cross(direction, geometry.normal))
        if inward @ p > 0:
            inward = -inward
        walls = geometry.walls
        # Only recover a missing plane when a measured side wall supports
        # the same corner and the photo shows a joining baseboard.
        extended = list(walls)
        endpoints = []
        for x in corner_pixels:
            y = slope * x + offset
            if y <= geometry.horizon_y(x) + 1:
                continue
            point = geometry.floor_point(x, y) / geometry.units_per_metre
            for i, side in enumerate(extended):
                level = float((point - side.origin) @ side.right)
                if (abs(side.inward @ inward) < .2
                        and abs((point - side.origin) @ side.inward) < .45
                        and side.start_m - 1. <= level <= side.end_m + 1.):
                    endpoints.append(point)
                    extended[i] = replace(side, start_m=min(level, side.start_m),
                                          end_m=max(level, side.end_m))
        if endpoints and not any(w.inward @ inward > .9 for w in walls):
            origin = p / geometry.units_per_metre
            right_axis = _unit(np.cross(geometry.normal, inward))
            levels = [(pt - origin) @ right_axis for pt in
                      (origin, q / geometry.units_per_metre, *endpoints)]
            wall = Wall("back_baseboard", origin, right_axis, inward, min(levels), max(levels))
            refined = replace(refined, walls=[*extended, wall])
    return refined, direction


def recover_corner_geometry(geometry, photo):
    """Supplement sparse plane fits with a floor-level wall seen in photo one."""
    return _room_edges(geometry, photo, recover_wall=True)[0]


def _visible_floor(geometry):
    """A column's extreme floor coordinates occur at its top or bottom pixel."""
    width, height = geometry.size
    xs = np.arange(width)
    top = np.ceil(geometry.floor_v)
    visible = np.isfinite(top) & (top < height)
    xs, top = xs[visible], top[visible]
    pixels = np.stack((np.tile(xs, 2), np.r_[top, np.full_like(top, height - 1)],
                       np.ones(2 * len(xs))))
    rays = (np.linalg.solve(geometry.K, pixels)).T
    denom = rays @ geometry.normal
    valid = denom < -1e-9
    if valid.sum() < 4:
        raise ValueError("too little visible floor to lay a grid on")
    return rays[valid] * (-geometry.camera_height_m / denom[valid, None])


def build_grid(geometry, cell_m=CELL_M, wall_direction=None):
    """The grid's origin, axes and size, from the walls and the visible floor."""
    up = _unit(np.asarray(geometry.normal, dtype=float))
    forward = np.array([0., 0., 1.]) - up[2] * up  # camera's view, flattened onto the floor
    forward = _unit(forward)

    walls = list(getattr(geometry, "walls", None) or [])
    facing = [w for w in walls if float(w.inward @ forward) < -.5]
    back = min(facing, key=lambda w: (round(float(w.inward @ forward), 1),
                                      -(w.end_m - w.start_m)), default=None)
    if wall_direction is not None:
        v = _unit(np.cross(up, wall_direction))
        aligned_to = "back wall"
    elif back is not None:
        v = -back.inward + (back.inward @ up) * up
        v = _unit(v)
        aligned_to = "back wall"
    else:
        v = forward
        aligned_to = "camera"
    u = _unit(np.cross(v, up))  # right of the photo when looking along v

    floor_below_camera = -geometry.camera_height_m * up
    floor = _visible_floor(geometry)
    a = (floor - floor_below_camera) @ u
    b = (floor - floor_below_camera) @ v
    # The grid covers the floor the photo shows. Extents come from the floor
    # itself, so a false "wall" - an open door leaf, a wardrobe front - cannot
    # push the grid away from the real edge.
    a_min, a_max = (a.min(), a.max())
    b_min, b_max = (b.min(), b.max())

    def wall_level(wall, axis):
        return float((wall.origin - floor_below_camera) @ axis)

    def snap(edge, candidates):
        """A wall plane is more exact than the floor's ragged edge - if it agrees."""
        close = [level for level in candidates if abs(level - edge) <= SNAP_M]
        return min(close, key=lambda level: abs(level - edge)) if close else edge

    a0 = snap(a_min, [wall_level(w, u) for w in walls if float(w.inward @ u) > .7])
    a_end = snap(a_max, [wall_level(w, u) for w in walls if float(w.inward @ u) < -.7])
    b_end = snap(b_max, [wall_level(back, v)] if back is not None else [])
    # A1 is the near-left corner of the visible floor: rows start at the bottom
    # of the photo and the last row is cut by the back wall.
    a0, a_end = min(a0, a_min), max(a_end, a_max)
    b0, b_end = b_min, max(b_end, b_max)

    columns = max(1, math.ceil((a_end - a0) / cell_m - 1e-6))
    rows = max(1, math.ceil((b_end - b0) / cell_m - 1e-6))
    if columns > MAX_CELLS_PER_AXIS or rows > MAX_CELLS_PER_AXIS:
        raise ValueError(f"the floor looks {columns * cell_m:.0f} × {rows * cell_m:.0f} m, "
                         "too large to be one room; check the photos and user_height")
    origin = floor_below_camera + u * a0 + v * b0
    return FloorGrid(origin, u, v, cell_m, columns, rows, aligned_to)


def _clip_near(polygon, z_min=NEAR_CLIP_M):
    """Sutherland–Hodgman against the plane z = z_min (in front of the camera)."""
    out = []
    for k, current in enumerate(polygon):
        previous = polygon[k - 1]
        inside_now, inside_before = current[2] >= z_min, previous[2] >= z_min
        if inside_now != inside_before:
            t = (z_min - previous[2]) / (current[2] - previous[2])
            out.append(previous + t * (current - previous))
        if inside_now:
            out.append(current)
    return out


def _area(polygon):
    return .5 * abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1)
                        in zip(polygon, polygon[1:] + polygon[:1])))


def _centroid(polygon):
    xs, ys = zip(*polygon)
    signed = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1)
                 in zip(polygon, polygon[1:] + polygon[:1])) / 2
    if abs(signed) < 1e-9:
        return sum(xs) / len(xs), sum(ys) / len(ys)
    cx = sum((x0 + x1) * (x0 * y1 - x1 * y0) for (x0, y0), (x1, y1)
             in zip(polygon, polygon[1:] + polygon[:1])) / (6 * signed)
    cy = sum((y0 + y1) * (x0 * y1 - x1 * y0) for (x0, y0), (x1, y1)
             in zip(polygon, polygon[1:] + polygon[:1])) / (6 * signed)
    return cx, cy


def _clip_to_frame(polygon, width, height):
    """Sutherland–Hodgman against the photo's rectangle, in pixels."""
    edges = ((0, 0., 1), (0, width - 1., -1), (1, 0., 1), (1, height - 1., -1))
    for axis, limit, sign in edges:
        out = []
        for k, current in enumerate(polygon):
            previous = polygon[k - 1]
            inside_now = sign * (current[axis] - limit) >= 0
            inside_before = sign * (previous[axis] - limit) >= 0
            if inside_now != inside_before:
                t = (limit - previous[axis]) / (current[axis] - previous[axis])
                out.append((previous[0] + t * (current[0] - previous[0]),
                            previous[1] + t * (current[1] - previous[1])))
            if inside_now:
                out.append(current)
        polygon = out
        if not polygon:
            break
    return polygon


def _project(geometry, point_m):
    p = geometry.K @ (point_m * geometry.units_per_metre)
    return float(p[0] / p[2]), float(p[1] / p[2])


def objects_mask(geometry):
    """Bool mask at full resolution of furniture standing on the floor.

    From VGGT's height-above-floor map: connected blobs higher than
    OBJECT_MIN_M that reach OBJECT_PEAK_M and are big enough. Gently bent
    floor never reaches seat height, so it stays covered; a sofa does.
    """
    import cv2

    width, height = geometry.size
    heights = getattr(geometry, "height_map_m", None)
    if heights is None:
        return np.zeros((height, width), bool)
    heights = np.asarray(heights, dtype=float)
    candidate = np.nan_to_num(heights, nan=0.) > OBJECT_MIN_M
    # Walls and furniture must not share a component at the baseboard. Wall
    # heights otherwise turn adjacent, gently curved floor into an occluder.
    h, w = heights.shape
    junction = np.interp(np.arange(w) * width / w, np.arange(width), geometry.floor_v)
    candidate &= np.arange(h)[:, None] * height / h >= junction
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN,
                                 np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate)
    keep = np.zeros(count, bool)
    min_area = OBJECT_MIN_AREA * heights.size
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] < min_area:
            continue
        peak = np.nanpercentile(heights[labels == index], 90)
        keep[index] = peak >= OBJECT_PEAK_M
    small = keep[labels].astype(np.uint8)
    large = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
    return cv2.dilate(large, np.ones((7, 7), np.uint8)) > 0


def floor_mask(geometry):
    """L-mode mask of the floor the board may cover: the floor layer only.

    The board goes only on floor the photo shows. Anything in front of the
    floor - a desk, a monitor, chairs, a sofa, a step board - gets none, and
    where the floor is hidden nothing is painted. See `_floor_layer`.
    """
    width, height = geometry.size
    rows = np.arange(height)[:, None]
    junction = np.nan_to_num(np.asarray(geometry.floor_v, dtype=float), nan=height)[None, :]
    below_wall = rows >= junction - 1
    heights = getattr(geometry, "height_map_m", None)
    layer = None if heights is None else _floor_layer(np.asarray(heights, dtype=float))
    if layer is None:
        # No usable height map: the floor/wall line is all there is to go on.
        mask = below_wall & ~objects_mask(geometry)
    else:
        import cv2

        layer = cv2.resize(layer.astype(np.uint8), (width, height),
                           interpolation=cv2.INTER_NEAREST) > 0
        mask = below_wall & layer
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    return image.filter(ImageFilter.GaussianBlur(1.5))


def _floor_layer(heights):
    """Bool mask (height-map resolution) of the floor layer, or None if unknown.

    Grown from pixels at floor height across neighbours whose height changes
    smoothly. Wide-angle bending raises VGGT's floor gradually, so all of it is
    reached; a desk, a sofa seat or a step board starts with a jump in height
    (or with depth VGGT is unsure of, like a black screen) and is never
    entered. Small gaps the floor encloses on every side - glare, a speck -
    are filled, so the board does not look sunk into the floor.
    """
    import cv2

    known = np.isfinite(heights)
    seeds = known & (np.abs(heights) < FLOOR_SEED_M)
    if seeds.mean() < .01:
        return None  # VGGT is unsure about nearly everything: keep the old rule
    filled = np.where(known, heights, 0.)
    smooth = known.copy()
    for axis in (0, 1):
        jump = np.abs(np.diff(filled, axis=axis)) > FLOOR_STEP_M
        if axis == 0:
            smooth[1:] &= ~jump
            smooth[:-1] &= ~jump
        else:
            smooth[:, 1:] &= ~jump
            smooth[:, :-1] &= ~jump
    count, labels = cv2.connectedComponents(smooth.astype(np.uint8), connectivity=4)
    seeded = np.unique(labels[seeds & smooth])
    layer = np.isin(labels, seeded[seeded > 0])

    # Close the one-pixel seams that the jump test leaves inside the floor, then
    # fill gaps the floor surrounds that hold nothing standing.
    layer = cv2.morphologyEx(layer.astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((3, 3), np.uint8)) > 0
    gaps = (~layer).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(gaps, connectivity=4)
    rows, cols = heights.shape
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if x == 0 or y == 0 or x + w == cols or y + h == rows:
            continue  # reaches the photo's edge: not enclosed by floor
        if area > FLOOR_GAP_MAX_AREA * heights.size:
            continue
        blob = labels == index
        if np.mean(np.nan_to_num(heights[blob], nan=0.) > OBJECT_PEAK_M) > .5:
            continue  # mostly something seat-high: keep it out
        layer[blob] = True
    return layer


def mark_footprint(canvas, geometry, item):
    """Draw the union of the projected seat runs so the open corner stays clear."""
    import cv2

    mask = np.zeros((canvas.height, canvas.width), np.uint8)
    for part in item.footprint_parts or (item.footprint,):
        if part is None:
            continue
        poly = _clip_near(part)
        if len(poly) < 3:
            continue
        pixels = _clip_to_frame([_project(geometry, p) for p in poly], *canvas.size)
        if len(pixels) >= 3:
            cv2.fillPoly(mask, [np.rint(pixels).astype(np.int32)], 255)
    if not mask.any():
        return
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    draw = ImageDraw.Draw(canvas)
    for contour in contours:
        pts = [tuple(map(int, p)) for p in contour[:, 0]]
        if len(pts) > 2:
            for colour, width in [("black", 5), ("white", 2)]:
                draw.line(pts + pts[:1], fill=colour, width=width)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, _, _, centre = cv2.minMaxLoc(dist)
    draw.text(centre, (item.kind or item.label).replace("_", " ").upper(),
              font=_font(max(12, canvas.width // 65)), anchor="mm",
              fill="white", stroke_width=2, stroke_fill="black")


def mark_selection(canvas, selection, label):
    """Outline the user's SAM selection and name the piece that replaces it.

    Furniture swap: the replacement goes where the user selected, so image 1
    shows that area - same black/white line and label as `mark_footprint`, but
    taken straight from the selection instead of VGGT's floor projection.
    """
    width, height = canvas.size
    draw = ImageDraw.Draw(canvas)
    for outline in selection["outlines"]:
        pts = [(int(round(x * width)), int(round(y * height))) for x, y in outline]
        if len(pts) > 2:
            for colour, line_width in [("black", 5), ("white", 2)]:
                draw.line(pts + pts[:1], fill=colour, width=line_width)
    cx, cy = selection["centre"]
    draw.text((cx * width, cy * height), str(label).replace("_", " ").upper(),
              font=_font(max(12, width // 65)), anchor="mm",
              fill="white", stroke_width=2, stroke_fill="black")


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow without FreeType sizes
        return ImageFont.load_default()


def _label_tile(text, side=256):
    tile = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tile)
    size = int(side * (.58 if len(text) <= 2 else .46))
    draw.text((side / 2, side / 2), text, font=_font(size), anchor="mm",
              fill=(255, 255, 255, 240), stroke_width=max(2, size // 22),
              stroke_fill=(0, 0, 0, 70))
    return tile


def _paint_label(board, geometry, grid, text, centre_px, scale):
    """Paint `text` flat on the floor around the image point `centre_px`.

    The label square lies in the floor plane, so it shrinks and leans with the
    perspective like the cells do. It sits on the visible part of its cell,
    which keeps A1 readable when the photo cuts that cell.
    """
    import cv2

    try:
        centre = geometry.floor_point(*centre_px) / geometry.units_per_metre
    except ValueError:
        return
    h = LABEL_SIDE_M / 2
    u, v = grid.u * h, grid.v * h
    corners = [centre - u + v, centre + u + v, centre + u - v, centre - u - v]  # TL TR BR BL
    if min(c[2] for c in corners) < NEAR_CLIP_M:
        return
    target = np.float32([[x * scale, y * scale] for x, y in
                         (_project(geometry, c) for c in corners)])
    tile = _label_tile(text)
    side = tile.width
    source = np.float32([[0, 0], [side, 0], [side, side], [0, side]])
    matrix = cv2.getPerspectiveTransform(source, target)
    x0, y0 = np.floor(target.min(0)).astype(int)
    x1, y1 = np.ceil(target.max(0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, board.width), min(y1, board.height)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)
    warped = cv2.warpPerspective(np.asarray(tile), shift @ matrix, (x1 - x0, y1 - y0),
                                 flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    board.alpha_composite(Image.fromarray(warped), (int(x0), int(y0)))


def render_grid(geometry, grid=None, *, photo=None):
    """Transparent RGBA overlay the size of the photo, plus the grid it shows.

    Each cell is filled with one of eight colours (`cell_colour`), and its name
    is painted on the floor in perspective.
    """
    direction = None
    if photo is not None:
        geometry, direction = _room_edges(geometry, photo)
    grid = grid or build_grid(geometry, wall_direction=direction)
    width, height = geometry.size
    scale = 2  # drawn at twice the size, then reduced: smooth edges
    board = Image.new("RGBA", (width * scale, height * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(board)
    labels = []

    for j in range(grid.rows):
        for i in range(grid.columns):
            corners = [grid.corner(i, j), grid.corner(i + 1, j),
                       grid.corner(i + 1, j + 1), grid.corner(i, j + 1)]
            clipped = _clip_near(corners)
            if len(clipped) < 3:
                continue
            pixels = [_project(geometry, p) for p in clipped]
            if not all(math.isfinite(c) for p in pixels for c in p):
                continue
            xs, ys = zip(*pixels)
            if max(xs) < 0 or min(xs) >= width or max(ys) < 0 or min(ys) >= height:
                continue
            draw.polygon([(x * scale, y * scale) for x, y in pixels],
                         fill=cell_colour(i, j), outline=LINE, width=scale)
            visible = _clip_to_frame(pixels, width, height)
            if len(visible) >= 3:
                area = _area(visible)
                if area >= .2 * _area(pixels) or area > 4000:
                    labels.append((grid.label(i, j), _centroid(visible)))

    mask = floor_mask(geometry)
    mask_pixels = np.asarray(mask)
    for text, (x, y) in labels:
        # Only where the cell's visible middle is floor: a label over a sofa
        # says nothing about the floor under it.
        if 0 <= x < width and 0 <= y < height and mask_pixels[int(y), int(x)] >= 128:
            _paint_label(board, geometry, grid, text, (x, y), scale)

    board = board.resize((width, height), Image.LANCZOS)
    alpha = np.asarray(board.split()[-1], dtype=np.float32) * (mask_pixels / 255.0)
    board.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    return board, grid
