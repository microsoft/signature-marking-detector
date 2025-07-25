# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import itertools
import json
import math
import os
import re
import shapely
import string

import numpy as np
import pandas as pd
import networkx as nx

from PIL import Image

from collections import Counter
from collections import defaultdict


def process_predictions(preds, img_path, inferencer):
    """
    This is likely the only function called by the user. It runs all the processing of the
    raw predictions from the grounding-dino inferencer.

    The de-duping is run twice, which removes some edge cases in which the first pass
    leaves a pair of overlapping bounding boxes.

    Parameters:
    preds (dict): The raw output from the mmdetection inferencer
    img_path (str): path to the input image.
    inferencer (DetInferencer): the inferencer object

    Returns:
    extractions (list): A list of shapely polygons representing the bounding boxes.
    """

    # transform into polygons
    predicted_polygons = preds_to_boxes(preds)

    # De-dupe 1
    prediction_groups = group_prediction_boxes(predicted_polygons)

    deduped_predictions = flatten(
        dedupe_boxes(
            prediction_groups, img_path, inferencer, iteration=0, method="interior"
        )
    )

    # De-dupe 2
    prediction_groups = group_prediction_boxes(deduped_predictions)

    deduped_predictions = flatten(
        dedupe_boxes(
            prediction_groups, img_path, inferencer, iteration=0, method="interior"
        )
    )

    # Look for markings that should be merged
    to_merge = propose_marking_merges(deduped_predictions)

    # Perform merge operation
    extractions = merge_markings(deduped_predictions, to_merge)

    return extractions


def box_from_list(l):
    """
    Parameters:
    l (list): list of exactly 4 elements representing the bounds of a shapely box.
    Returns:
    box (shapely.geometry.box)
    """

    if len(l) != 4:
        raise ValueError("bbox list much have exactly 4 elements")

    return shapely.geometry.box(l[0], l[1], l[2], l[3])


def preds_to_boxes(preds, SCORE_CUTOFF=0.3):

    conf = np.array(preds["predictions"][0]["scores"])
    pos_pred_scores = conf[np.where(conf > SCORE_CUTOFF)]

    bboxes = np.array(preds["predictions"][0]["bboxes"])
    pos_pred_bboxes = bboxes[np.where(conf > SCORE_CUTOFF)]

    polygon_list = []
    for l in pos_pred_bboxes:
        polygon_list += [shapely.geometry.box(l[0], l[1], l[2], l[3])]

    return polygon_list


def group_prediction_boxes(polygon_list):
    """
    Prediction boxes often overlap. We are going to de-duplicate them.
    First, we need to create groups of all the bounding boxes that are
    at all connected.

    Paramters:
    polygon_list (list of shapely polygons)

    Returns:
    polygon_groups (list): list of lists, where each sub-list is a fully-connected group of polygons.
    """

    # If there is only one polygon, there is no overlap and we can return the 1-item list
    if len(polygon_list) == 1:
        return polygon_list

    # Otherwise, we'll check for overlap
    found_overlap = False
    ix, jx, ox = [], [], []

    for i, j in itertools.combinations(range(len(polygon_list)), 2):

        overlap = shapely.intersection(polygon_list[i], polygon_list[j]).area
        ix += [i]
        jx += [j]

        if overlap > 0:

            found_overlap = True

            ox += [1]

        else:

            ox += [0]

    # If there is no overlap between any pairs of polygons, we can return the full list
    if not found_overlap:

        return [[i] for i in polygon_list]

    # Otherwise, we are going to create an 'overlap group' for each chain of overlapping
    # pairs, and then de-dupe intelligently later
    overlap_df = pd.DataFrame({"i": ix, "j": jx, "overlap": ox})

    # Filter only overlapping pairs
    edges = overlap_df[overlap_df["overlap"] == 1][["i", "j"]].values.tolist()

    # Build graph
    G = nx.Graph()
    G.add_edges_from(edges)

    # Extract connected components
    overlap_groups = [sorted(list(comp)) for comp in nx.connected_components(G)]

    index_included = []
    polygon_groups = []
    for o in overlap_groups:
        sub_list = [polygon_list[i] for i in o]
        polygon_groups += [sub_list]
        index_included += [i for i in o]

    for i in range(len(polygon_list)):
        if i not in index_included:
            polygon_groups += [[polygon_list[i]]]

    return polygon_groups


def dedupe_boxes(
    prediction_group_list, full_image_path, inferencer, iteration, method="interior"
):
    """
    De-duplicate groups of overlapping boxes by removing the box whose removal
    reduces total overlap the most, with a fallback to re-inferencing on crops.

    Parameters:
    prediction_group_list (list of list of Polygons):
        Each sub-list is a group of overlapping boxes.
    full_image_path (str):
        Path to the original image file.
    inferencer (DetInferencer):
        An inferencer to rerun detection if a group can’t be deduped directly.
    iteration (int):
        Current recursion depth (0 for first pass, >0 for crop fallback).
    method (str):
        Strategy for choosing which box to keep: "interior" or "exterior".

    Returns:
    list of Polygons: de-duplicated boxes (possibly re-centered if re-inferenced).
    """
    result_list = []

    for overlap_group in prediction_group_list:
        try:
            # Try the direct overlap-based reduction
            r = dedupe_overlap_group(overlap_group, method=method)
            # Normalize to a flat list
            if type(r) == list:
                result_list += r
            else:
                result_list += [r]

        except Exception:
            # If first pass fails, crop & re-infer on that region
            if iteration == 0:
                # Compute the union bounds of the group
                exterior = shapely.unary_union(overlap_group).bounds
                full_image = Image.open(full_image_path)
                cropped = full_image.crop(exterior)
                cropped.save("temp_cropped_image.jpg")

                # Rerun inferencer on the cropped region
                crop_preds = inferencer(
                    "temp_cropped_image.jpg",
                    texts="handwriting",
                    print_result=False,
                )
                crop_predicted_polygons = preds_to_boxes(crop_preds)
                crop_prediction_groups = group_prediction_boxes(crop_predicted_polygons)

                try:
                    # Recursive call: now on cropped groups, iteration=1
                    r2 = dedupe_boxes(
                        groups,
                        "temp_cropped_image.jpg",
                        inferencer,
                        iteration=1,
                        method=method,
                    )
                    # Re-center each returned polygon into full-image coords
                    if tyoe(r2) == list:
                        result_list += [recenter(pgon, exterior) for pgon in r]
                    else:
                        result_list += [recenter(r, exterior)]

                except Exception:
                    # If that fails, give up and keep the original group as-is
                    result_list += overlap_group
            else:
                # On second iteration, don’t try cropping again
                result_list += overlap_group

    return result_list


def recenter(pgon, cropped_bounds):
    """
    Translate a polygon from cropped-image coordinates back to original-image coordinates.

    Parameters:
    pgon (Polygon): polygon in the cropped frame
    cropped_bounds (tuple): (minx, miny, maxx, maxy) of the crop

    Returns:
    Polygon: the same shape shifted by the crop’s top-left offsets
    """
    x1, y1, x2, y2 = pgon.bounds
    # shift coordinates back by crop origin
    x1 += cropped_bounds[0]
    x2 += cropped_bounds[0]
    y1 += cropped_bounds[1]
    y2 += cropped_bounds[1]

    return shapely.geometry.box(x1, y1, x2, y2)


def get_must_keep_boxes(polygon_list):
    """
    In a polygon_list, we must keep any box
    that is at least 60% unique.
    """
    must_keep_list = []
    for idx, box in enumerate(polygon_list):
        box_list = polygon_list.copy()
        box_list.pop(idx)
        remaining_area = shapely.unary_union(box_list)
        overlap_area = remaining_area.intersection(box).area
        if (overlap_area / box.area) <= 0.5:
            must_keep_list += [idx]
    return must_keep_list


def dedupe_overlap_group(polygon_list, method="interior"):
    """
    Remove one polygon from a group to minimize total pairwise overlap.

    Parameters:
    polygon_list (list of Polygons): group of overlapping boxes
    method (str): "interior" keeps the interior-most, "exterior" keeps the largest

    Returns:
    list of Polygons or single Polygon: deduped result
    """
    # Single polygon needs no deduplication
    if len(polygon_list) == 1:
        return polygon_list

    # Validate method argument
    if method not in ("interior", "exterior"):
        raise ValueError("Method must be 'interior' or 'exterior'.")

    # For just two polygons, delegate to pair logic
    if len(polygon_list) == 2:
        return dedupe_overlap_pair(polygon_list, method)

    must_keep_list = get_must_keep_boxes(polygon_list)
    if len(must_keep_list) == len(polygon_list):
        return polygon_list

    # Compute total overlap area of the full group
    overlap_area = total_overlap_area(polygon_list)

    # Track the polygon whose removal reduces overlap the most
    max_reduction = 0
    max_reduction_index = 0

    max_area = 0
    max_area_index = 0

    for idx, poly in enumerate(polygon_list):

        if idx not in must_keep_list:
            remaining = [p for j, p in enumerate(polygon_list) if j != idx]
            area = poly.area

            # Remember the largest polygon by area
            if area > max_area:
                max_area = area
                max_area_index = idx

            # Compute how much overlap would drop if we remove this one
            reduction = overlap_area - total_overlap_area(remaining)
            if reduction > max_reduction:
                max_reduction = reduction
                max_reduction_index = idx

    # If the best removal polygon is the largest, apply method logic
    if max_reduction_index == max_area_index:
        if method == "interior":
            # drop the largest poly
            return [p for j, p in enumerate(polygon_list) if j != max_area_index]
        else:
            # keep only the largest
            return [polygon_list[max_area_index]]
    else:
        raise ValueError("Cannot dedupe intelligently; please inspect the image.")


def dedupe_overlap_pair(polygon_list, method):
    """
    Smartly remove or keep one of two overlapping polygons based on overlap ratios.

    Parameters:
    polygon_list (list of 2 Polygons)
    method (str): "interior" returns the smaller covering one, "exterior" the larger

    Returns:
    Polygon or list of Polygons: deduped result
    """
    p1, p2 = polygon_list
    overlap = shapely.intersection(p1, p2).area

    # If p1 fully covers p2, keep exterior so as not to lose markings
    if overlap == p1.area and overlap < p2.area:
        return p2

    # If p2 fully covers p1
    if overlap == p2.area and overlap < p1.area:
        return p1

    # If both overlap is small, keep both
    if overlap / p1.area < 0.5 and overlap / p2.area < 0.5:
        return polygon_list

    # If one covers most of the other, use method
    if overlap / p1.area < 0.75 < overlap / p2.area:
        return p2 if method == "interior" else p1
    if overlap / p2.area < 0.75 < overlap / p1.area:
        return p1 if method == "interior" else p2

    raise ValueError("Cannot dedupe intelligently; please inspect the image.")


def flatten(two_level_list):

    l = []
    for lt in two_level_list:

        if type(lt) == list:
            l += [i for i in lt]
        else:
            l += [lt]
    return l


def total_overlap_area(polygon_list):

    pair_overlap_regions = []
    for i in range(len(polygon_list) - 1):
        for j in range(i + 1, len(polygon_list)):
            pair_overlap_regions += [
                shapely.intersection(polygon_list[i], polygon_list[j])
            ]

    return shapely.unary_union(pair_overlap_regions).area


def merge_markings(extractions, to_merge):
    """
    This function takes the list of extractions (shapely polygons)
    and a list of lists of indeces to merge (i.e. [[1,2], [3,5]]).

    For each sub-list, the extractions are merged, leaving only the union of the shapes,
    and the corresponding items are removed to the raw list.
    """

    if len(to_merge) == 0:
        return extractions

    extraction_dict = {i: extractions[i] for i in range(len(extractions))}

    added_extractions = []
    for merge_list in to_merge:

        e_list = [extractions[int(i)] for i in merge_list]
        # Here we merge the extractions
        added_extractions += [box_from_list(shapely.unary_union(e_list).bounds)]

        for i in merge_list:
            extraction_dict.pop(i)

    extractions = added_extractions + list(extraction_dict.values())
    return extractions


def propose_marking_merges(extractions):
    """
    Identify markings to merge based on size and proximity.

    Parameters:
    extractions (list): A list of shapely polygons representing the bounding boxes.

    Returns:
    extractions (list): A list of shapely polygons representing the bounding boxes.
    """

    if len(extractions) == 1:
        return extractions

    extraction_dict = {i: extractions[i] for i in range(len(extractions))}
    extraction_df = pd.DataFrame(
        {"extraction_index": [i for i in range(len(extractions))]}
    )

    # Calculate the sqrt of the area of each bounding box as approximate side length
    area_list = []
    for i in range(len(extractions)):
        area_list += [math.sqrt(extraction_dict[i].area)]

    extraction_df["approx_side_len"] = area_list

    # Iterate through every pair-wise combinations of bounding boxes, comparing
    # the ratio of the side lengths and the distance between the centroids
    first_iter = True
    for index_1, index_2 in list(
        itertools.combinations(extraction_df["extraction_index"].tolist(), 2)
    ):

        s1 = extraction_df.loc[
            extraction_df["extraction_index"] == index_1, "approx_side_len"
        ].iloc[0]
        s2 = extraction_df.loc[
            extraction_df["extraction_index"] == index_2, "approx_side_len"
        ].iloc[0]

        b1 = extraction_dict[index_1]
        b2 = extraction_dict[index_2]

        centroid_distance = shapely.distance(b1.centroid, b2.centroid)
        int_ratio = shapely.intersection(b1, b2).area / np.min([s1, s2])
        side_len_ratio = np.max([s1, s2]) / np.min([s1, s2])

        # We use a scaled distance because - due the varying resolution of images -
        # the raw distance isn't meaningful.
        scaled_distance = centroid_distance / np.max([s1, s2])

        if first_iter:
            proximity_df = pd.DataFrame(
                {
                    "i1": [index_1],
                    "i2": [index_2],
                    "scaled_distance": [scaled_distance],
                    "side_len_ratio": [side_len_ratio],
                    "int_ratio": [int_ratio],
                }
            )
            first_iter = False
        else:
            proximity_df = pd.concat(
                [
                    proximity_df,
                    pd.DataFrame(
                        {
                            "i1": [index_1],
                            "i2": [index_2],
                            "scaled_distance": [scaled_distance],
                            "side_len_ratio": [side_len_ratio],
                            "int_ratio": [int_ratio],
                        }
                    ),
                ]
            )

    # This is our heuristic for merging markings.
    candidates = proximity_df.loc[
        (proximity_df["int_ratio"] <= 0.25)
        & (proximity_df["scaled_distance"] <= 1.35)
        & (proximity_df["side_len_ratio"] <= 1.35)
    ].copy()

    # If there is 1 or 0 candidate markings, we can simply return
    # that set and not worry about conflicting groups
    if len(candidates) < 2:
        merge_list = []
        for index, row in candidates.iterrows():
            merge_list += [(row["i1"], row["i2"])]
        return merge_list

    # Otherwise, there may be conflicting proposals for merged markings
    # I.e. if one row proposes merging markings 1 and 2 and the next
    # proposes merging markings 2 and 3

    # We split out the candidates into rows that contain conflicts and
    # those rows that do not.
    non_conf, candidates = separate_conflicting_candidates(candidates)

    # Rows with no conflicting items can be added
    merge_list = []
    for index, row in non_conf.iterrows():
        merge_list += [(row["i1"], row["i2"])]

    # If there are no conflicts, we're done.
    if len(candidates) == 0:
        return merge_list

    # If we still have conflicts, try to find 3-way merges
    candidates_3w = threeway_candidates(candidates, extraction_dict)

    # For the conflicting rows, we score their aggregate proximity.
    # Then we take the row with the lowest (best) proximity and add
    # it to our final list of proposals. We remove all conflicting
    # rows, and keep iterating until the candidates dataframe is empty

    if len(candidates_3w) > 0:

        while len(candidates_3w) > 0:

            m3 = candidates_3w["index_list"].iloc[0]
            merge_list += [m3]

            candidates = candidates.loc[
                (~candidates["i1"].isin(m3)) & (~candidates["i2"].isin(m3))
            ].copy()

            candidates_3w = (
                candidates_3w.loc[
                    (~candidates_3w["i1"].isin(m3))
                    & (~candidates_3w["i2"].isin(m3))
                    & (~candidates_3w["i3"].isin(m3))
                ]
                .sort_values("agg_score")
                .copy()
            )

    if len(candidates) == 0:
        return merge_list

    else:

        candidates["agg_score"] = (
            candidates["scaled_distance"] * candidates["side_len_ratio"]
        )
        candidates.sort_values("agg_score", inplace=True)

        while len(candidates) > 0:
            i1 = candidates["i1"].iloc[0]
            i2 = candidates["i2"].iloc[0]
            merge_list += [(i1, i2)]
            candidates = (
                candidates.loc[
                    (~candidates["i1"].isin([i1, i2]))
                    & (~candidates["i2"].isin([i1, i2]))
                ]
                .sort_values("agg_score")
                .copy()
            )

    return merge_list


def separate_conflicting_candidates(df):

    # For each row in our dataframe of candidates, look to see
    # if either of the identified markings appears in any other row.
    # If so, that row has a conflict and is added to the conflict DF.
    # Otherwise, it's added to a non-conflict DF. Both are returned.

    conf = []
    for index, row in df.iterrows():

        other_rows = df.loc[(df["i1"] != row["i1"]) | (df["i2"] != row["i2"])].copy()

        if (row["i1"] in other_rows["i1"].tolist()) or (
            row["i2"] in other_rows["i2"].tolist()
        ):
            conf += [True]
        elif (row["i1"] in other_rows["i2"].tolist()) or (
            row["i2"] in other_rows["i1"].tolist()
        ):
            conf += [True]
        else:
            conf += [False]

    df["conflict"] = conf

    return (
        df.loc[~df["conflict"]].drop(columns="conflict"),
        df.loc[df["conflict"]].drop(columns="conflict"),
    )


def threeway_candidates(candidates, extraction_dict):
    """
    This method looks for three-way merge candidates.
    The major difference between this and the function that finds
    two-way candidates is that this method takes into account the
    angle formed by the markings in the three-way merge.


    """

    all_extractions = (
        pd.Series(
            candidates["i1"].unique().tolist() + candidates["i2"].unique().tolist()
        )
        .unique()
        .tolist()
    )
    proposal_df = pd.DataFrame({"index_list": [], "agg_score": []})

    for index_1, index_2, index_3 in list(itertools.combinations(all_extractions, 3)):

        b1 = extraction_dict[index_1]
        b2 = extraction_dict[index_2]
        b3 = extraction_dict[index_3]

        d1 = np.max(
            [
                shapely.distance(b1.centroid, b2.centroid),
                shapely.distance(b1.centroid, b3.centroid),
            ]
        )
        d2 = np.max(
            [
                shapely.distance(b1.centroid, b2.centroid),
                shapely.distance(b2.centroid, b3.centroid),
            ]
        )
        d3 = np.max(
            [
                shapely.distance(b1.centroid, b3.centroid),
                shapely.distance(b3.centroid, b2.centroid),
            ]
        )

        area_ratio = np.max([b1.area, b2.area, b3.area]) / np.min(
            [b1.area, b2.area, b3.area]
        )

        if (d1 < d2) & (d1 < d3):
            p1 = b1.centroid
            p2 = b2.centroid
            p3 = b3.centroid

        elif (d2 < d1) & (d2 < d3):
            p1 = b2.centroid
            p2 = b1.centroid
            p3 = b3.centroid

        else:
            p1 = b3.centroid
            p2 = b1.centroid
            p3 = b2.centroid

        angle_dist = reformat_angle(angle(p1, p2) - angle(p1, p3))
        dist_consistency = abs(
            shapely.distance(p1, p2) - shapely.distance(p1, p3)
        ) / np.max([shapely.distance(p1, p2), shapely.distance(p1, p3)])

        if (angle_dist < 15) & (dist_consistency <= 0.2) & (area_ratio <= 2):
            proposal_df = pd.concat(
                [
                    proposal_df,
                    pd.DataFrame(
                        {
                            "index_list": [(index_1, index_2, index_3)],
                            "agg_score": [angle_dist * dist_consistency * area_ratio],
                        }
                    ),
                ]
            )

    proposal_df["i1"] = proposal_df["index_list"].apply(lambda x: x[0])
    proposal_df["i2"] = proposal_df["index_list"].apply(lambda x: x[1])
    proposal_df["i3"] = proposal_df["index_list"].apply(lambda x: x[2])

    if len(proposal_df) > 1:
        return proposal_df.sort_values("agg_score")
    else:
        return proposal_df


def reformat_angle(a):
    """
    Normalize an angle in radians to the range [0, 90] degrees.

    Parameters:
    a (float): angle in radians

    Returns:
    float: absolute deviation from closest cardinal axis (0° or 90°)
    """
    deg = math.degrees(a) % 360
    # fold into [0, 180]
    if deg < 180:
        d = deg
    else:
        d = 360 - deg
    # fold into [0, 90]
    return d if d <= 90 else 180 - d


def angle(p1, p2, t="point"):
    """
    Compute the bearing angle from p1 to p2 in image coordinates.

    Parameters:
    p1, p2 (shapely Point or tuple): points to measure between
    t (str): "point" if p1/p2 are shapely Point; else assume raw (x,y) tuples

    Returns:
    float: angle in radians, where positive is clockwise
    """
    if t == "point":
        x1, y1 = p1.coords[0]
        x2, y2 = p2.coords[0]
    else:
        x1, y1 = p1
        x2, y2 = p2

    # note: flip y because image origin is top‐left
    return math.atan2((-y2) - (-y1), x2 - x1)
