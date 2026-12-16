"""Resolve nuclear positions after same-slide registration."""
import numpy as np
import pandas as pd

def parameters(cfg):
    value = cfg['nuclear_position_routing']
    if not 0 < value['minimum_iou'] <= 1 or not 0 < value['maximum_shift_um'] < np.inf:
        raise ValueError('Invalid nuclear position candidate gates')
    if any(type(value[key]) is not int or value[key] <= 0 for key in ('tile_px', 'halo_px')):
        raise ValueError('Nuclear position tile and halo must be positive pixel counts')
    if value['halo_px'] * cfg['parameters']['pixel_size_um'] <= value['maximum_shift_um']:
        raise ValueError('Position search cannot extend beyond the processing halo')
    return value


def read_window(reader, valid, tissue, x0, y0, x1, y1):
    extent = np.s_[int(y0):int(y1), int(x0):int(x1)]
    image = np.asarray(reader[extent])
    support = valid[extent] & tissue[extent] & np.isfinite(image) & (image >= 0)
    return image, support


def foreground_threshold(reader, valid, tissue, occupied, tile, floor):
    from skimage.filters import threshold_otsu

    values = []
    for idx in np.unique(np.linspace(0, len(occupied)-1, min(64, len(occupied)), dtype=int)):
        x0, y0 = occupied[idx]*tile
        x1, y1 = np.minimum([x0+tile, y0+tile], reader.shape[::-1])
        image, support = read_window(reader, valid, tissue, x0, y0, x1, y1)
        values.append(image[::4, ::4][support[::4, ::4]])
    if not values:
        return float(floor)
    signal = np.concatenate(values)
    if not len(signal) or signal.max() == signal.min():
        return float(max(floor, signal.max())) if len(signal) else float(floor)
    # Float representation bounds the histogram memory for native 32-bit images.
    return float(max(floor, threshold_otsu(signal.astype(np.float64))))


def tile_observations(image, support, contours, origin, threshold, p, gates, image_shape):
    import cv2
    from skimage.draw import polygon

    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(support & (image > threshold), dtype=np.uint8), connectivity=8)
    height, width = image.shape
    competitors = np.zeros(count, dtype=np.int32)
    overlaps = {}
    for idx, contour in contours.items():
        local = contour-origin
        ys, xs = polygon(local[:, 1], local[:, 0], image.shape)
        components, pixels = np.unique(labels[ys, xs], return_counts=True)
        foreground = components > 0
        competitors[components[foreground]] += 1
        overlaps[idx] = (components[foreground], pixels[foreground], len(ys))
    for idx, (components, pixels, area) in overlaps.items():
        candidate = dict(component_count=len(components), component_he_competitors=0,
                         component_iou=np.nan, dapi_x_px=np.nan, dapi_y_px=np.nan,
                         component_area_um2=np.nan, component_touches_window_edge=False,
                         position_reason='no_DAPI_component_overlap')
        truncated = False
        if len(components) > 1:
            candidate['position_reason'] = 'multiple_DAPI_components_overlap'
        elif len(components) == 1:
            component = int(components[0])
            x, y, w, h, size = stats[component]
            truncated = bool(
                (x == 0 and origin[0] > 0) or (y == 0 and origin[1] > 0)
                or (x+w == width and origin[0]+width < image_shape[1])
                or (y+h == height and origin[1]+height < image_shape[0]))
            iou = float(pixels[0] / (area+size-pixels[0]))
            cx, cy = centers[component]+origin
            candidate.update(component_he_competitors=int(competitors[component]), component_iou=iou,
                             dapi_x_px=float(cx), dapi_y_px=float(cy),
                             component_area_um2=float(size*p['pixel_size_um']**2),
                             component_touches_window_edge=bool(x == 0 or y == 0 or x+w == width or y+h == height))
            if competitors[component] != 1:
                candidate['position_reason'] = 'DAPI_component_shared_by_HE_nuclei'
            elif x == 0 or y == 0 or x+w == width or y+h == height:
                candidate['position_reason'] = 'DAPI_component_touches_window_edge'
            elif not p['minimum_area_um2'] <= size*p['pixel_size_um']**2 <= p['maximum_area_um2']:
                candidate['position_reason'] = 'DAPI_component_area_outside_nuclear_range'
            elif iou < gates['minimum_iou']:
                candidate['position_reason'] = 'DAPI_component_low_IoU'
            else:
                candidate['position_reason'] = 'unique_DAPI_component'
        candidate['criterion_2_dapi_foreground'] = len(components) > 0
        candidate['criterion_3_one_to_one_nonedge'] = False
        candidate['criterion_4_area'] = False
        candidate['criterion_5_iou'] = False
        if len(components) == 1:
            component = int(components[0])
            x, y, w, h, size = stats[component]
            candidate['criterion_3_one_to_one_nonedge'] = (
                competitors[component] == 1 and not candidate['component_touches_window_edge'])
            candidate['criterion_4_area'] = (
                p['minimum_area_um2'] <= size*p['pixel_size_um']**2 <= p['maximum_area_um2'])
            candidate['criterion_5_iou'] = candidate['component_iou'] >= gates['minimum_iou']
        candidate['observation_reason'] = candidate['position_reason']
        candidate['truncated'] = truncated
        yield idx, candidate


def positions(reader, valid, tissue, table, vertices, offsets, p, gates, threshold=None, target_tile=None):
    parameters(dict(parameters=p, nuclear_position_routing=gates))
    tile, halo = gates['tile_px'], gates['halo_px']
    xy = table[['mapped_x_px', 'mapped_y_px']].to_numpy(float)
    eligible = np.flatnonzero(table.mapping_status.eq('mapped').to_numpy() & np.isfinite(xy).all(axis=1)
                              & (xy >= 0).all(axis=1) & (xy < np.asarray(reader.shape[::-1])).all(axis=1)
                              & (np.diff(offsets) >= 3))
    ids = table.he_geometry_id.to_numpy()
    audit = pd.DataFrame(dict(he_geometry_id=ids, mapped_x_px=xy[:, 0], mapped_y_px=xy[:, 1],
                              observation_reason='not_evaluated', position_source='unresolved', position_reason='HE_mapping_not_usable',
                              output_x_px=np.nan, output_y_px=np.nan, shift_x_px=0.0, shift_y_px=0.0,
                              component_count=0, component_he_competitors=0,
                              component_iou=np.nan, dapi_x_px=np.nan, dapi_y_px=np.nan,
                              component_area_um2=np.nan, component_touches_window_edge=False,
                              criterion_1_valid_mapping=False, criterion_2_dapi_foreground=False,
                              criterion_3_one_to_one_nonedge=False, criterion_4_area=False,
                              criterion_5_iou=False, criterion_6_shift=False,
                              criterion_7_translated_contour_in_bounds=False,
                              criterion_pass_count=0, other_criteria_pass_count=0, candidate_shift_um=np.nan))
    bounds = np.full((len(table), 4), np.nan)
    for idx in eligible:
        shape = vertices[offsets[idx]:offsets[idx+1]]
        lo, hi = shape.min(axis=0), shape.max(axis=0)
        if (lo < 0).any() or (hi >= np.asarray(reader.shape[::-1])).any():
            audit.at[idx, 'position_reason'] = 'mapped_contour_out_of_bounds'
            continue
        if (xy[idx] < lo).any() or (xy[idx] > hi).any():
            audit.at[idx, 'position_reason'] = 'center_outside_contour_bounds'
            continue
        bounds[idx] = np.r_[lo, hi]
    eligible = np.flatnonzero(np.isfinite(bounds[:, 0]))
    grid = np.floor(xy[eligible]/tile).astype(int)
    occupied, inverse = np.unique(grid, axis=0, return_inverse=True)
    if threshold is None:
        # Keep threshold sampling independent of the processing tile size.
        sample_grid = np.unique((xy[eligible] // 1024).astype(int), axis=0)
        threshold = foreground_threshold(reader, valid, tissue, sample_grid, 1024, p['signal_threshold'])
    for group, tile_xy in enumerate(occupied):
        if target_tile is not None and not np.array_equal(tile_xy, target_tile):
            continue
        owners = eligible[inverse == group]
        # Include full owner contours, then expand only for incomplete components.
        margin = halo
        lo = np.minimum(tile_xy*tile, np.floor(bounds[owners, :2].min(axis=0)).astype(int))
        hi = np.maximum((tile_xy+1)*tile, np.ceil(bounds[owners, 2:].max(axis=0)).astype(int)+1)
        while True:
            origin = np.maximum(lo-margin, 0)
            end = np.minimum(hi+margin, reader.shape[::-1])
            overlaps_tile = (bounds[:, :2] < end).all(axis=1) & (bounds[:, 2:] >= origin).all(axis=1)
            contours = {idx: vertices[offsets[idx]:offsets[idx+1]] for idx in np.flatnonzero(overlaps_tile)}
            image, support = read_window(reader, valid, tissue, *origin, *end)
            observations = dict(tile_observations(
                image, support, contours, origin, threshold, p, gates, reader.shape))
            if not any(observations[i]['truncated'] for i in owners):
                break
            margin *= 2
        for idx in owners:
            if idx not in observations:
                continue
            row = observations[idx]
            row.pop('truncated')
            candidate_xy = np.array([row['dapi_x_px'], row['dapi_y_px']])
            shift = candidate_xy-xy[idx]
            candidate_available = np.isfinite(candidate_xy).all()
            row['criterion_1_valid_mapping'] = True
            row['criterion_6_shift'] = False
            row['criterion_7_translated_contour_in_bounds'] = False
            if candidate_available:
                distance = np.linalg.norm(shift)*p['pixel_size_um']
                maximum = gates['maximum_shift_um']
                moved = contours[idx]+shift
                row['candidate_shift_um'] = distance
                row['criterion_6_shift'] = distance <= maximum
                row['criterion_7_translated_contour_in_bounds'] = not (
                    (moved < 0).any() or (moved >= np.asarray(reader.shape[::-1])).any())
            other = sum((row['criterion_1_valid_mapping'], row['criterion_2_dapi_foreground'],
                         row['criterion_3_one_to_one_nonedge'], row['criterion_4_area'],
                         row['criterion_5_iou'], row['criterion_7_translated_contour_in_bounds']))
            row['other_criteria_pass_count'] = int(other)
            # Retain the historical seven-flag total for audit only.
            row['criterion_pass_count'] = int(other + row['criterion_6_shift'])
            use_dapi = False
            if not candidate_available:
                row['position_reason'] = 'no_single_dapi_center_candidate'
            elif not row['criterion_6_shift']:
                row['position_reason'] = 'DAPI_shift_limit_exceeded'
            elif not row['criterion_7_translated_contour_in_bounds']:
                row['position_reason'] = 'translated_contour_out_of_bounds'
            elif not row['criterion_4_area'] or not row['criterion_5_iou']:
                row['position_reason'] = 'insufficient_component_area_or_overlap'
            elif not support[tuple((np.rint(candidate_xy).astype(int)-origin)[::-1])]:
                row['position_reason'] = 'unsupported_DAPI_center'
            else:
                use_dapi = True
                row['position_reason'] = 'accepted_supported_shift'
            source = 'CODEX_DAPI_center' if use_dapi else 'registered_HE_center'
            if source == 'registered_HE_center':
                shift = np.zeros(2)
            output = xy[idx]+shift
            row.update(position_source=source, output_x_px=output[0], output_y_px=output[1],
                       shift_x_px=shift[0], shift_y_px=shift[1])
            audit.loc[idx, list(row)] = list(row.values())
    return audit, threshold


def resolve_position_conflicts(audit, vertices, offsets):
    """Use registered H&E centres to prevent overlapping DAPI placements."""
    from collections import defaultdict

    from shapely import Polygon, STRtree, relate_pattern

    resolved = np.flatnonzero(audit.position_source.ne('unresolved').to_numpy())
    dapi = np.flatnonzero(audit.position_source.iloc[resolved].eq('CODEX_DAPI_center').to_numpy())
    if not len(dapi):
        return {}

    contours = [vertices[offsets[i]:offsets[i+1]] for i in resolved]
    originals = np.array([Polygon(contour) for contour in contours], dtype=object)
    candidate_rows = resolved[dapi]
    shifts = audit[['shift_x_px', 'shift_y_px']].to_numpy()[candidate_rows]
    shifted = np.array([Polygon(contours[i]+shift) for i, shift in zip(dapi, shifts)], dtype=object)
    distance = np.sum(shifts**2, axis=1)
    xy = audit[['dapi_x_px', 'dapi_y_px']].to_numpy()[candidate_rows]
    centres, group = np.unique(xy, axis=0, return_inverse=True)
    group = group.ravel()
    minimum = np.full(len(centres), np.inf)
    np.minimum.at(minimum, group, distance)
    ties = np.bincount(group[distance == minimum[group]], minlength=len(centres)) > 1

    left, right = STRtree(shifted).query(shifted, predicate='intersects')
    pairs = left < right
    left, right = left[pairs], right[pairs]
    interior = relate_pattern(shifted[left], shifted[right], 'T********')
    left, right = left[interior], right[interior]
    neighbours = defaultdict(list)
    for i, j in zip(left, right):
        neighbours[i].append(j)
        neighbours[j].append(i)

    reasons = np.full(len(dapi), '', dtype=object)
    reasons[ties[group]] = 'overlap_HE_centres_equidistant'
    equal = distance[left] == distance[right]
    reasons[left[equal]] = reasons[right[equal]] = 'overlap_HE_centres_equidistant'
    claimed = np.zeros(len(centres), dtype=bool)
    blocked = np.zeros(len(dapi), dtype=bool)
    for i in np.argsort(distance, kind='stable'):
        if reasons[i]:
            continue
        if claimed[group[i]] or blocked[i]:
            reasons[i] = 'overlap_nearer_HE_centre_owns_DAPI'
            continue
        claimed[group[i]] = True
        blocked[neighbours.get(i, [])] = True

    keep = np.flatnonzero(reasons == '')
    moving, stationary = STRtree(originals).query(shifted[keep], predicate='intersects')
    moving = keep[moving]
    neighbours_only = stationary != dapi[moving]
    moving, stationary = moving[neighbours_only], stationary[neighbours_only]
    interior = relate_pattern(shifted[moving], originals[stationary], 'T********')
    moving, stationary = moving[interior], stationary[interior]
    using_dapi = np.zeros(len(resolved), dtype=bool)
    using_dapi[dapi[keep]] = True
    while True:
        collision = using_dapi[dapi[moving]] & ~using_dapi[stationary]
        fallback_candidates = np.unique(moving[collision])
        if not len(fallback_candidates):
            break
        reasons[fallback_candidates] = 'overlap_with_HE_position'
        using_dapi[dapi[fallback_candidates]] = False

    fallback = reasons != ''
    rows = candidate_rows[fallback]
    audit.loc[rows, 'position_source'] = 'registered_HE_center'
    audit.loc[rows, 'position_reason'] = reasons[fallback]
    audit.loc[rows, ['output_x_px', 'output_y_px']] = audit.loc[rows, ['mapped_x_px', 'mapped_y_px']].to_numpy()
    audit.loc[rows, ['shift_x_px', 'shift_y_px']] = 0.0
    return pd.Series(reasons[fallback]).value_counts().to_dict()


def translated_vertices(vertices, offsets, audit):
    return vertices + np.repeat(audit[['shift_x_px', 'shift_y_px']].to_numpy(), np.diff(offsets), axis=0)


def route(dapi, table, polygons, *, mpp, min_area, max_area, min_iou,
          valid=None, tissue=None, threshold=None, tile=1024, halo=128):
    """Return audit, translated XY polygons and the applied DAPI threshold."""
    if any(np.ma.isMaskedArray(a) for a in (dapi, valid, tissue)):
        raise ValueError("Use explicit boolean support masks")
    dapi = np.asarray(dapi)
    ids = table.he_geometry_id
    if ids.empty or ids.isna().any() or ids.duplicated().any() or set(ids) != set(polygons):
        raise ValueError("Provide unique IDs matching polygon keys")
    if dapi.ndim != 2 or not (0 < mpp < np.inf and 0 < min_area <= max_area < np.inf):
        raise ValueError("Invalid image or scale")
    if threshold is not None and not 0 <= threshold < np.inf:
        raise ValueError("Invalid threshold")
    def mask(value):
        if value is None:
            return np.ones(dapi.shape, dtype=bool)
        value = np.asarray(value)
        if value.shape != dapi.shape or value.dtype != bool:
            raise ValueError("Expected boolean mask of image shape")
        return value
    from shapely import Polygon
    shapes = [np.asarray(polygons[key], float) for key in ids]
    for v in shapes:
        if v.ndim != 2 or v.shape[1] != 2 or len(v)<3 or not np.isfinite(v).all() or not Polygon(v).is_valid:
            raise ValueError("Invalid XY polygon")
    offsets = np.cumsum([0]+[len(v) for v in shapes])
    vertices = np.concatenate(shapes)
    p = dict(pixel_size_um=mpp, minimum_area_um2=min_area, maximum_area_um2=max_area, signal_threshold=0)
    gates = dict(maximum_shift_um=4.,
                 tile_px=tile, halo_px=halo, minimum_iou=min_iou)
    audit, level = positions(dapi, mask(valid), mask(tissue), table.reset_index(drop=True),
                             vertices, offsets, p, gates, threshold)
    resolve_position_conflicts(audit, vertices, offsets)
    moved = translated_vertices(vertices, offsets, audit)
    return audit, {k:moved[offsets[i]:offsets[i+1]] for i,k in enumerate(ids)
                   if audit.position_source.iloc[i] != 'unresolved'}, level
