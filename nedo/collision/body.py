# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

import numpy as np
import torch
import warp as wp
from trimesh.geometry import faces_to_edges
from trimesh.graph import connected_component_labels

from ..state import BodyContact, ContactPlanes
from ..warp_utils import KernelLauncher, device_from_torch, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.func
def triangle_closest_point(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    ab = b - a
    ac = c - a
    normal = wp.cross(ab, ac)
    area_sq = wp.length_sq(normal)
    if area_sq > 0.0:
        v = wp.dot(wp.cross(p - a, ac), normal) / area_sq
        w = wp.dot(wp.cross(ab, p - a), normal) / area_sq
        u = 1.0 - v - w
        if wp.min(wp.vec3(u, v, w)) >= 0.0:
            return a + v * ab + w * ac, wp.vec3(u, v, w)

    vertices = wp.matrix_from_rows(a, b, c)
    closest = a
    bary = wp.vec3(1.0, 0.0, 0.0)
    best = wp.length_sq(p - a)
    for i in range(3):
        j = (i + 1) % 3
        edge = vertices[j] - vertices[i]
        length_sq = wp.length_sq(edge)
        if length_sq > 0.0:
            t = wp.clamp(wp.dot(p - vertices[i], edge) / length_sq, 0.0, 1.0)
            point = vertices[i] + t * edge
            distance = wp.length_sq(p - point)
            if distance < best:
                best = distance
                closest = point
                bary = wp.vec3(0.0)
                bary[i] = 1.0 - t
                bary[j] = t
    return closest, bary


def _is_closed_component(faces: torch.Tensor) -> bool:
    """True iff every undirected edge has even incidence (no open boundary loops)."""
    if not len(faces):
        return True
    f = faces.detach().cpu().numpy().astype(np.int64, copy=False)
    e0 = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    e1 = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    u = np.minimum(e0, e1)
    v = np.maximum(e0, e1)
    stride = int(v.max()) + 1
    keys = np.sort(u * stride + v)
    first = np.empty(len(keys), dtype=bool)
    first[0] = True
    first[1:] = keys[1:] != keys[:-1]
    starts = np.flatnonzero(first)
    counts = np.diff(np.append(starts, len(keys)))
    return bool(np.all((counts & 1) == 0))


def _components(faces):
    triangles = faces.detach().cpu().numpy()
    vertex_labels = connected_component_labels(faces_to_edges(triangles))
    groups = {}
    for index, label in enumerate(vertex_labels[triangles[:, 0]]):
        groups.setdefault(label, []).append(index)
    if len(groups) == 1:
        return [faces]
    return [torch.as_tensor(triangles[indices], device=faces.device) for indices in groups.values()]


@wp.struct
class BodyShape:
    mesh: wp.uint64
    faces: wp.array2d[wp.int32]


@wp.func
def _outside_bounds(point: wp.vec3, lo: wp.array2d[float], hi: wp.array2d[float],
                    comp: int, radius: float) -> bool:
    if radius <= 0.0 or lo.shape[0] == 0:
        return False
    return (point[0] < lo[comp, 0] - radius or point[0] > hi[comp, 0] + radius
            or point[1] < lo[comp, 1] - radius or point[1] > hi[comp, 1] + radius
            or point[2] < lo[comp, 2] - radius or point[2] > hi[comp, 2] + radius)


@wp.kernel
def _reset_bounds(lo: wp.array2d[float], hi: wp.array2d[float], comp_disp: wp.array[float]):
    c = wp.tid()
    for axis in range(3):
        lo[c, axis] = 1.0e30
        hi[c, axis] = -1.0e30
    comp_disp[c] = 0.0


@wp.kernel
def _add_body_accum(body_accum: wp.array[float], comp_disp: wp.array[float]):
    c = wp.tid()
    body_accum[c] = body_accum[c] + comp_disp[c]


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    int c = -1;
    float px = 0.0f, py = 0.0f, pz = 0.0f, disp = 0.0f;
    if (i < n) {
        c = comp_ids.data[i];
        int v = vert_ids.data[i];
        wp::vec3 p = body.data[v];
        px = p[0]; py = p[1]; pz = p[2];
        if (track_disp) {
            wp::vec3 q = prev_body.data[v];
            float dx = px - q[0], dy = py - q[1], dz = pz - q[2];
            disp = sqrtf(dx * dx + dy * dy + dz * dz);
        }
    }
    int c0 = __shfl_sync(0xFFFFFFFFu, c, 0);
    bool same = (__all_sync(0xFFFFFFFFu, c == c0) != 0) && (c0 >= 0);
    if (same) {
        float lox = px, loy = py, loz = pz;
        float hix = px, hiy = py, hiz = pz;
        float md = disp;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lox = fminf(lox, __shfl_xor_sync(0xFFFFFFFFu, lox, off));
            loy = fminf(loy, __shfl_xor_sync(0xFFFFFFFFu, loy, off));
            loz = fminf(loz, __shfl_xor_sync(0xFFFFFFFFu, loz, off));
            hix = fmaxf(hix, __shfl_xor_sync(0xFFFFFFFFu, hix, off));
            hiy = fmaxf(hiy, __shfl_xor_sync(0xFFFFFFFFu, hiy, off));
            hiz = fmaxf(hiz, __shfl_xor_sync(0xFFFFFFFFu, hiz, off));
            md = fmaxf(md, __shfl_xor_sync(0xFFFFFFFFu, md, off));
        }
        if ((threadIdx.x & 31) == 0) {
            wp::atomic_min(lo, c0, 0, lox);
            wp::atomic_min(lo, c0, 1, loy);
            wp::atomic_min(lo, c0, 2, loz);
            wp::atomic_max(hi, c0, 0, hix);
            wp::atomic_max(hi, c0, 1, hiy);
            wp::atomic_max(hi, c0, 2, hiz);
            if (track_disp && md > 0.0f) wp::atomic_max(comp_disp, c0, md);
        }
    } else if (c >= 0) {
        wp::atomic_min(lo, c, 0, px);
        wp::atomic_min(lo, c, 1, py);
        wp::atomic_min(lo, c, 2, pz);
        wp::atomic_max(hi, c, 0, px);
        wp::atomic_max(hi, c, 1, py);
        wp::atomic_max(hi, c, 2, pz);
        if (track_disp && disp > 0.0f) wp::atomic_max(comp_disp, c, disp);
    }
#else
    if (i < n) {
        int c = comp_ids.data[i];
        int v = vert_ids.data[i];
        wp::vec3 p = body.data[v];
        wp::atomic_min(lo, c, 0, p[0]);
        wp::atomic_min(lo, c, 1, p[1]);
        wp::atomic_min(lo, c, 2, p[2]);
        wp::atomic_max(hi, c, 0, p[0]);
        wp::atomic_max(hi, c, 1, p[1]);
        wp::atomic_max(hi, c, 2, p[2]);
        if (track_disp) {
            wp::vec3 q = prev_body.data[v];
            float dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
            float disp = sqrtf(dx * dx + dy * dy + dz * dz);
            if (disp > 0.0f) wp::atomic_max(comp_disp, c, disp);
        }
    }
#endif
""")
def _accumulate_bounds_impl(i: wp.int32, n: wp.int32, track_disp: wp.int32,
                            body: wp.array[wp.vec3], prev_body: wp.array[wp.vec3],
                            vert_ids: wp.array[wp.int32], comp_ids: wp.array[wp.int32],
                            lo: wp.array2d[float], hi: wp.array2d[float],
                            comp_disp: wp.array[float]): ...


@wp.kernel(grid_stride=False)
def _accumulate_bounds(body: wp.array[wp.vec3], prev_body: wp.array[wp.vec3],
                       vert_ids: wp.array[wp.int32], comp_ids: wp.array[wp.int32],
                       lo: wp.array2d[float], hi: wp.array2d[float],
                       comp_disp: wp.array[float], track_disp: int, n: int):
    _accumulate_bounds_impl(wp.tid(), n, track_disp, body, prev_body, vert_ids, comp_ids, lo, hi, comp_disp)


@wp.func_native(r"""
    return wp::mesh_query_inside_parity(mesh, point, wp::vec3(1.0f, 1.0f, 1.0f), 1, 0.1f);
""")
def _query_inside_parity(mesh: wp.uint64, point: wp.vec3) -> float: ...


@wp.func_native(r"""
    wp::Mesh m = wp::mesh_get(mesh_ids.data[c]);
    sizes.data[c * 3 + 0] = m.num_tris;
    sizes.data[c * 3 + 1] = m.bvh.max_nodes;
    sizes.data[c * 3 + 2] = m.bvh.num_leaf_nodes;
""")
def _read_bvh_sizes_impl(c: wp.int32, mesh_ids: wp.array[wp.uint64], sizes: wp.array[wp.int32]): ...


@wp.kernel
def _read_bvh_sizes(mesh_ids: wp.array[wp.uint64], sizes: wp.array[wp.int32]):
    _read_bvh_sizes_impl(wp.tid(), mesh_ids, sizes)


@wp.func_native(r"""
    int total_tris = tri_off.data[n_meshes];
    if (tid < total_tris) {
        int lo = 0, hi = n_meshes - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (tid < tri_off.data[mid + 1]) hi = mid;
            else lo = mid + 1;
        }
        int t = tid - tri_off.data[lo];
        wp::Mesh m = wp::mesh_get(mesh_ids.data[lo]);
        int i = m.indices.data[t * 3 + 0];
        int j = m.indices.data[t * 3 + 1];
        int k = m.indices.data[t * 3 + 2];
        wp::vec3 p = m.points.data[i];
        wp::vec3 q = m.points.data[j];
        wp::vec3 r = m.points.data[k];
        m.lowers[t] = wp::min(wp::min(p, q), r);
        m.uppers[t] = wp::max(wp::max(p, q), r);
    }
    int total_nodes = node_off.data[n_meshes];
    if (tid < total_nodes) {
        int lo = 0, hi = n_meshes - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (tid < node_off.data[mid + 1]) hi = mid;
            else lo = mid + 1;
        }
        int k = tid - node_off.data[lo];
        wp::Mesh m = wp::mesh_get(mesh_ids.data[lo]);
        if (m.bvh.node_counts) m.bvh.node_counts[k] = 0;
    }
""")
def _refit_prep_all_impl(tid: wp.int32, n_meshes: wp.int32,
                         mesh_ids: wp.array[wp.uint64],
                         tri_off: wp.array[wp.int32], node_off: wp.array[wp.int32]): ...


@wp.kernel
def _refit_prep_all(mesh_ids: wp.array[wp.uint64],
                    tri_off: wp.array[wp.int32], node_off: wp.array[wp.int32],
                    n_meshes: int):
    _refit_prep_all_impl(wp.tid(), n_meshes, mesh_ids, tri_off, node_off)


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    int total_leaves = leaf_off.data[n_meshes];
    if (tid >= total_leaves) return;
    int lo = 0, hi = n_meshes - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (tid < leaf_off.data[mid + 1]) hi = mid;
        else lo = mid + 1;
    }
    int index = tid - leaf_off.data[lo];
    wp::Mesh m = wp::mesh_get(mesh_ids.data[lo]);
    wp::BVH bvh = m.bvh;
    if (!bvh.node_lowers || !bvh.node_uppers || !bvh.node_parents || !bvh.node_counts
        || !bvh.primitive_indices || index >= bvh.num_leaf_nodes) {
        return;
    }
    const int* parents = bvh.node_parents;
    int* child_count = bvh.node_counts;
    const int* primitive_indices = bvh.primitive_indices;
    wp::BVHPackedNodeHalf* node_lowers = bvh.node_lowers;
    wp::BVHPackedNodeHalf* node_uppers = bvh.node_uppers;
    const wp::vec3* item_lowers = bvh.item_lowers;
    const wp::vec3* item_uppers = bvh.item_uppers;

    bool leaf = node_lowers[index].b;
    int parent = parents[index];
    if (leaf) {
        wp::BVHPackedNodeHalf& lower = node_lowers[index];
        wp::BVHPackedNodeHalf& upper = node_uppers[index];
        if (parent == -1 || !node_lowers[parent].b) {
            const int start = lower.i;
            const int end = upper.i;
            wp::bounds3 bound;
            for (int pc = start; pc < end; ++pc) {
                const int prim = primitive_indices[pc];
                bound.add_bounds(item_lowers[prim], item_uppers[prim]);
            }
            (wp::vec3&)lower = bound.lower;
            (wp::vec3&)upper = bound.upper;
        }
    } else {
        return;
    }

    for (;;) {
        parent = parents[index];
        if (parent == -1) return;
        __threadfence();
        int finished = atomicAdd(&child_count[parent], 1);
        if (finished == 1) {
            wp::BVHPackedNodeHalf& parent_lower = node_lowers[parent];
            wp::BVHPackedNodeHalf& parent_upper = node_uppers[parent];
            if (parent_lower.b) {
                int pp = parents[parent];
                if (pp == -1 || !node_lowers[pp].b) {
                    const int start = parent_lower.i;
                    const int end = parent_upper.i;
                    wp::bounds3 bound;
                    for (int pc = start; pc < end; ++pc) {
                        const int prim = primitive_indices[pc];
                        bound.add_bounds(item_lowers[prim], item_uppers[prim]);
                    }
                    (wp::vec3&)parent_lower = bound.lower;
                    (wp::vec3&)parent_upper = bound.upper;
                }
            } else {
                const int lc = parent_lower.i;
                const int rc = parent_upper.i;
                wp::vec3 ll = (wp::vec3&)(node_lowers[lc]);
                wp::vec3 lu = (wp::vec3&)(node_uppers[lc]);
                wp::vec3 rl = (wp::vec3&)(node_lowers[rc]);
                wp::vec3 ru = (wp::vec3&)(node_uppers[rc]);
                (wp::vec3&)parent_lower = wp::min(ll, rl);
                (wp::vec3&)parent_upper = wp::max(lu, ru);
            }
            index = parent;
        } else {
            return;
        }
    }
#endif
""")
def _refit_bvh_all_impl(tid: wp.int32, n_meshes: wp.int32,
                        mesh_ids: wp.array[wp.uint64], leaf_off: wp.array[wp.int32]): ...


@wp.kernel
def _refit_bvh_all(mesh_ids: wp.array[wp.uint64], leaf_off: wp.array[wp.int32], n_meshes: int):
    _refit_bvh_all_impl(wp.tid(), n_meshes, mesh_ids, leaf_off)


@wp.func
def contact_point(point: wp.vec3, current: wp.array[wp.vec3], next: wp.array[wp.vec3],
                  faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float):
    result = wp.mesh_query_point_sign_parity(mesh, point, max_dist)
    if not result.result:
        up = wp.vec3(0.0, 1.0, 0.0)
        return point - 1.0e8 * up, wp.vec3(0.0), wp.int64(-1), wp.vec3(0.0), up, max_dist
    face = result.face
    a, b, c = faces[face, 0], faces[face, 1], faces[face, 2]
    pa, pb, pc = next[a], next[b], next[c]
    u, v = result.u, result.v
    w = 1.0 - u - v
    closest = u * pa + v * pb + w * pc
    relative = point - closest
    length = wp.length(relative)
    if length > 1.0e-7:
        normal = result.sign * (relative / length)
    else:
        normal = wp.normalize(wp.cross(pb - pa, pc - pa))
    motion = (pa - current[a]) * u + (pb - current[b]) * v + (pc - current[c]) * w
    return closest, motion, wp.int64(face), wp.vec3(u, v, w), normal, result.sign * length


@wp.func
def _tighten_radius(point: wp.vec3, next: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                    prev_face: wp.int32, max_dist: float):
    if prev_face >= 0 and prev_face < faces.shape[0]:
        pa = next[faces[prev_face, 0]]
        pb = next[faces[prev_face, 1]]
        pc = next[faces[prev_face, 2]]
        cl, _ = triangle_closest_point(pa, pb, pc, point)
        d_hint = wp.length(point - cl)
        return wp.min(max_dist, d_hint * 1.001 + 1.0e-4)
    return max_dist


@wp.func
def _cached_plane_query(
    idx: int,
    pt: wp.vec3,
    current: wp.array[wp.vec3],
    next: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    mesh: wp.uint64,
    comp: int,
    max_dist: float,
    probe_margin: float,
    bounds_lo: wp.array2d[float],
    bounds_hi: wp.array2d[float],
    cull_radius: float,
    body_accum: wp.array[float],
    comp_closed: wp.array[wp.int32],
    prev_faces: wp.array[wp.int32],
    cache_pos: wp.array[wp.vec3],
    cache_bacc: wp.array[float],
    cache_val: wp.array[float],
    points: wp.array[wp.vec3],
    motion: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
):
    up = wp.vec3(0.0, 1.0, 0.0)
    pf = prev_faces[idx]
    if _outside_bounds(pt, bounds_lo, bounds_hi, comp, cull_radius):
        if pf != -2:
            points[idx] = pt - 1.0e8 * up
            motion[idx] = wp.vec3(0.0)
            normals[idx] = up
            prev_faces[idx] = wp.int32(-2)
        cache_val[idx] = 0.0
        return

    bacc = body_accum[comp]
    is_closed = comp_closed[comp] != 0
    sign_valid = False
    cached_sign = 1.0
    if pf != -1:
        cv = cache_val[idx]
        if cv != 0.0:
            bdiff = bacc - cache_bacc[idx]
            if bdiff >= 0.0:
                if bdiff > 0.0:
                    bdiff = bdiff * 1.0001 + 1.0e-5
                move = wp.length(pt - cache_pos[idx]) + bdiff
                if pf == -2:
                    if move < cv:
                        return
                elif is_closed:
                    if move < wp.abs(cv) * 0.995:
                        sign_valid = True
                        cached_sign = 1.0 if cv > 0.0 else -1.0

    if pf >= 0:
        search_r = _tighten_radius(pt, next, faces, pf, max_dist)
    else:
        search_r = max_dist + probe_margin
    res = wp.mesh_query_point_no_sign(mesh, pt, search_r)
    if not res.result:
        if pf != -2:
            points[idx] = pt - 1.0e8 * up
            motion[idx] = wp.vec3(0.0)
            normals[idx] = up
            prev_faces[idx] = wp.int32(-2)
        if pf < 0 and probe_margin > 0.0:
            cache_pos[idx] = pt
            cache_bacc[idx] = bacc
            cache_val[idx] = probe_margin * 0.995
        else:
            cache_val[idx] = 0.0
        return

    face = res.face
    a, b, d = faces[face, 0], faces[face, 1], faces[face, 2]
    pa, pb, pc = next[a], next[b], next[d]
    u, v = res.u, res.v
    w = 1.0 - u - v
    closest = u * pa + v * pb + w * pc
    rel = pt - closest
    length = wp.length(rel)
    if length >= max_dist:
        if pf != -2:
            points[idx] = pt - 1.0e8 * up
            motion[idx] = wp.vec3(0.0)
            normals[idx] = up
            prev_faces[idx] = wp.int32(-2)
        cache_pos[idx] = pt
        cache_bacc[idx] = bacc
        cache_val[idx] = (length - max_dist) * 0.995
        return

    prev_faces[idx] = wp.int32(face)
    points[idx] = closest
    motion[idx] = (pa - current[a]) * u + (pb - current[b]) * v + (pc - current[d]) * w
    if length > 1.0e-7:
        if sign_valid:
            sign = cached_sign
        else:
            sign = _query_inside_parity(mesh, pt)
        normals[idx] = sign * (rel / length)
        cache_pos[idx] = pt
        cache_bacc[idx] = bacc
        cache_val[idx] = sign * length
    else:
        normals[idx] = wp.normalize(wp.cross(pb - pa, pc - pa))
        cache_val[idx] = 0.0


@wp.kernel
def _closest_planes_cached(
    candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float, probe_margin: float,
    bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
    body_accum: wp.array[float], comp_closed: wp.array[wp.int32],
    prev_faces: wp.array[wp.int32], cache_pos: wp.array[wp.vec3],
    cache_bacc: wp.array[float], cache_val: wp.array[float],
    points: wp.array[wp.vec3], motion: wp.array[wp.vec3], normals: wp.array[wp.vec3],
):
    i = wp.tid()
    _cached_plane_query(
        i, candidate[i], current, next, faces, mesh, 0, max_dist, probe_margin,
        bounds_lo, bounds_hi, cull_radius, body_accum, comp_closed,
        prev_faces, cache_pos, cache_bacc, cache_val, points, motion, normals,
    )


@wp.kernel
def _component_contacts_cached(
    candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
    shapes: wp.array[BodyShape], n_comp: int, max_dist: float, probe_margin: float,
    bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
    body_accum: wp.array[float], comp_closed: wp.array[wp.int32],
    prev_faces: wp.array[wp.int32], cache_pos: wp.array[wp.vec3],
    cache_bacc: wp.array[float], cache_val: wp.array[float],
    points: wp.array[wp.vec3], motion: wp.array[wp.vec3], normals: wp.array[wp.vec3],
):
    i, c = wp.tid()
    idx = i * n_comp + c
    shape = shapes[c]
    _cached_plane_query(
        idx, candidate[i], current, next, shape.faces, shape.mesh, c, max_dist, probe_margin,
        bounds_lo, bounds_hi, cull_radius, body_accum, comp_closed,
        prev_faces, cache_pos, cache_bacc, cache_val, points, motion, normals,
    )


@wp.kernel
def _closest_planes(candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
                    faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float,
                    bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
                    prev_faces: wp.array[wp.int32],
                    points: wp.array[wp.vec3], motion: wp.array[wp.vec3], normals: wp.array[wp.vec3]):
    i = wp.tid()
    pt = candidate[i]
    if _outside_bounds(pt, bounds_lo, bounds_hi, 0, cull_radius):
        up = wp.vec3(0.0, 1.0, 0.0)
        points[i] = pt - 1.0e8 * up
        motion[i] = wp.vec3(0.0)
        normals[i] = up
        return
    search_r = max_dist
    has_cache = prev_faces.shape[0] > 0
    if has_cache:
        search_r = _tighten_radius(pt, next, faces, prev_faces[i], max_dist)
    p, d, face, _weights, n, _gap = contact_point(pt, current, next, faces, mesh, search_r)
    if has_cache:
        prev_faces[i] = wp.int32(face)
    points[i] = p
    motion[i] = d
    normals[i] = n


@wp.kernel
def _closest(candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
             faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float,
             points: wp.array[wp.vec3], motion: wp.array[wp.vec3], ids: wp.array[wp.int64],
             bary: wp.array[wp.vec3], normals: wp.array[wp.vec3], clearance: wp.array[float]):
    i = wp.tid()
    p, d, face, weights, n, gap = contact_point(candidate[i], current, next, faces, mesh, max_dist)
    points[i] = p
    motion[i] = d
    ids[i] = face
    bary[i] = weights
    normals[i] = n
    clearance[i] = gap


@wp.kernel
def _component_contacts(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3],
                        next: wp.array2d[wp.vec3], shapes: wp.array[BodyShape], shape_count: int, max_dist: float,
                        bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
                        prev_faces: wp.array3d[wp.int32],
                        points: wp.array3d[wp.vec3], motion: wp.array3d[wp.vec3],
                        normals: wp.array3d[wp.vec3]):
    row, i, component = wp.tid()
    pt = candidate[row, i]
    if _outside_bounds(pt, bounds_lo, bounds_hi, component, cull_radius):
        up = wp.vec3(0.0, 1.0, 0.0)
        points[row, i, component] = pt - 1.0e8 * up
        motion[row, i, component] = wp.vec3(0.0)
        normals[row, i, component] = up
        return
    shape = shapes[row * shape_count + component]
    search_r = max_dist
    has_cache = prev_faces.shape[0] > 0
    if has_cache:
        search_r = _tighten_radius(pt, next[row], shape.faces, prev_faces[row, i, component], max_dist)
    p, d, face, _weights, n, _gap = contact_point(pt, current[row], next[row],
                                                  shape.faces, shape.mesh, search_r)
    if has_cache:
        prev_faces[row, i, component] = wp.int32(face)
    points[row, i, component] = p
    motion[row, i, component] = d
    normals[row, i, component] = n


def allocate_contact_outputs(candidate):
    points = torch.empty_like(candidate)
    motion = torch.empty_like(candidate)
    bary = torch.empty_like(candidate)
    normals = torch.empty_like(candidate)
    ids = torch.empty(candidate.shape[:-1], dtype=torch.int64, device=candidate.device)
    clearance = candidate.new_empty(candidate.shape[:-1])
    tensors = (points, motion, ids, bary, normals, clearance)
    arrays = [
        from_torch(points, dtype=wp.vec3),
        from_torch(motion, dtype=wp.vec3),
        from_torch(ids),
        from_torch(bary, dtype=wp.vec3),
        from_torch(normals, dtype=wp.vec3),
        from_torch(clearance),
    ]
    return tensors, arrays


def query_components(candidate, body_next, body_current, shapes, shape_count, max_dist=1.0e8, *,
                     outputs=None, prev_faces=None, bounds=None, cull_radius=0.0, launcher=None):
    if outputs is None:
        outputs = [candidate.new_empty((*candidate.shape[:2], shape_count, 3)) for _ in range(3)]
    if prev_faces is None:
        prev_faces = candidate.new_empty((0, 0, 0), dtype=torch.int32)
    elif prev_faces.ndim == 2:
        prev_faces = prev_faces[None]
    if bounds is None:
        empty_bounds = candidate.new_empty((0, 3))
        lo_wp = from_torch(empty_bounds)
        hi_wp = lo_wp
    else:
        lo_wp, hi_wp = bounds
    dim = (*candidate.shape[:2], shape_count)
    dev = device_from_torch(candidate.device)
    if launcher is None:
        args = [
            from_torch(candidate, dtype=wp.vec3),
            from_torch(body_current, dtype=wp.vec3),
            from_torch(body_next, dtype=wp.vec3),
            shapes,
            shape_count,
            float(max_dist),
            lo_wp,
            hi_wp,
            float(cull_radius),
            from_torch(prev_faces),
            from_torch(outputs[0], dtype=wp.vec3),
            from_torch(outputs[1], dtype=wp.vec3),
            from_torch(outputs[2], dtype=wp.vec3),
        ]
        wp.launch(_component_contacts, dim, inputs=args, device=dev)
    else:
        args = [
            (candidate, wp.vec3),
            (body_current, wp.vec3),
            (body_next, wp.vec3),
            shapes,
            shape_count,
            float(max_dist),
            lo_wp,
            hi_wp,
            float(cull_radius),
            prev_faces,
            (outputs[0], wp.vec3),
            (outputs[1], wp.vec3),
            (outputs[2], wp.vec3),
        ]
        launcher.launch(_component_contacts, dim, inputs=args, device=dev)
    return outputs


class BodyContactQuery:
    """Closest-point signed-distance queries against a (possibly multi-component) collider mesh."""

    def __init__(self, faces):
        wp.init()
        device = faces.device
        self.faces = faces.to(dtype=torch.int32).contiguous().clone()
        self._faces_wp = from_torch(self.faces)
        self.launcher = KernelLauncher()
        self.indices = self.faces.flatten().contiguous()
        self.components = _components(self.faces)
        self.component_indices = [part.flatten().contiguous() for part in self.components]
        self.component_meshes = []
        self.shapes = []
        self.shape_array = None
        self.mesh = None
        self.points = None
        self._empty_prev_faces = faces.new_empty(0, dtype=torch.int32)
        self._empty_prev_faces_3d = faces.new_empty((0, 0, 0), dtype=torch.int32)

        comp_verts = []
        comp_ids = []
        for idx, part in enumerate(self.components):
            verts = part.unique().to(torch.int32)
            comp_verts.append(verts)
            comp_ids.append(torch.full_like(verts, idx))
        self._comp_verts = torch.cat(comp_verts).contiguous()
        self._comp_ids = torch.cat(comp_ids).contiguous()
        self._bounds_lo = torch.empty((len(self.components), 3), dtype=torch.float32, device=device)
        self._bounds_hi = torch.empty((len(self.components), 3), dtype=torch.float32, device=device)
        self._comp_disp = torch.zeros(len(self.components), dtype=torch.float32, device=device)
        self._body_accum = torch.zeros(len(self.components), dtype=torch.float32, device=device)
        closed_flags = [1 if _is_closed_component(part) else 0 for part in self.components]
        self.all_closed = all(closed_flags)
        self._comp_closed = torch.tensor(closed_flags, dtype=torch.int32, device=device)
        self._comp_verts_wp = from_torch(self._comp_verts)
        self._comp_ids_wp = from_torch(self._comp_ids)
        self._bounds_lo_wp = from_torch(self._bounds_lo)
        self._bounds_hi_wp = from_torch(self._bounds_hi)
        self._comp_disp_wp = from_torch(self._comp_disp)
        self._body_accum_wp = from_torch(self._body_accum)
        self._comp_closed_wp = from_torch(self._comp_closed)
        self._cache_total = 0
        self._cache_target_ptr = None
        self._cache_max_dist = None
        self._cache_pos = None
        self._cache_bacc = None
        self._cache_val = None
        self._refit_plan_key = None
        self._refit_plan = None

    def _get_refit_plan(self, meshes, device):
        key = tuple(m.id for m in meshes)
        if key == self._refit_plan_key:
            return self._refit_plan
        n = len(meshes)
        ids_wp = wp.array([m.id for m in meshes], dtype=wp.uint64, device=device)
        sizes_wp = wp.zeros(n * 3, dtype=wp.int32, device=device)
        wp.launch(_read_bvh_sizes, n, inputs=[ids_wp, sizes_wp], device=device)
        sizes = sizes_wp.numpy().reshape(n, 3)
        tri_off = [0]
        node_off = [0]
        leaf_off = [0]
        for t, nd, lf in sizes:
            tri_off.append(tri_off[-1] + int(t))
            node_off.append(node_off[-1] + int(nd))
            leaf_off.append(leaf_off[-1] + int(lf))
        plan = (
            ids_wp,
            wp.array(tri_off, dtype=wp.int32, device=device),
            wp.array(node_off, dtype=wp.int32, device=device),
            wp.array(leaf_off, dtype=wp.int32, device=device),
            n,
            max(tri_off[-1], node_off[-1]),
            leaf_off[-1],
        )
        self._refit_plan_key = key
        self._refit_plan = plan
        return plan

    def _refit_meshes_fast(self, meshes, dev):
        if not meshes:
            return
        if not dev.is_cuda:
            for mesh in meshes:
                mesh.refit()
            return
        ids_wp, tri_off_wp, node_off_wp, leaf_off_wp, n, prep_n, leaf_n = self._get_refit_plan(meshes, dev)
        if prep_n > 0:
            self.launcher.launch(_refit_prep_all, prep_n,
                                 inputs=[ids_wp, tri_off_wp, node_off_wp, n], device=dev)
        if leaf_n > 0:
            self.launcher.launch(_refit_bvh_all, leaf_n,
                                 inputs=[ids_wp, leaf_off_wp, n], device=dev)

    def invalidate_cache(self, prev_faces=None):
        """Reset temporal contact cache after target planes are overwritten externally."""
        if prev_faces is not None:
            prev_faces.fill_(-1)
        if self._cache_val is not None:
            self._cache_val.zero_()

    def _ensure_cache(self, total, device, target_ptr, max_dist, prev_faces):
        reset = False
        if self._cache_total != total or self._cache_pos is None or self._cache_pos.device != device:
            self._cache_total = total
            self._cache_pos = torch.zeros((total, 3), dtype=torch.float32, device=device)
            self._cache_bacc = torch.zeros(total, dtype=torch.float32, device=device)
            self._cache_val = torch.zeros(total, dtype=torch.float32, device=device)
            reset = True
        if self._cache_target_ptr != target_ptr or self._cache_max_dist != max_dist:
            self._cache_target_ptr = target_ptr
            self._cache_max_dist = max_dist
            reset = True
        if reset:
            prev_faces.fill_(-1)
            self._cache_val.zero_()

    def _update_bounds(self, body_wp, prev_wp, device, track_disp: int):
        n_comp = len(self.components)
        self.launcher.launch(_reset_bounds, n_comp,
                             inputs=[self._bounds_lo_wp, self._bounds_hi_wp, self._comp_disp_wp], device=device)
        n_cv = len(self._comp_verts)
        acc_dim = ((n_cv + 255) // 256) * 256
        self.launcher.launch(_accumulate_bounds, acc_dim,
                             inputs=[body_wp, prev_wp, self._comp_verts_wp, self._comp_ids_wp,
                                     self._bounds_lo_wp, self._bounds_hi_wp, self._comp_disp_wp,
                                     track_disp, n_cv], device=device)
        if track_disp:
            self.launcher.launch(_add_body_accum, n_comp,
                                 inputs=[self._body_accum_wp, self._comp_disp_wp], device=device)

    def reset_mesh(self):
        """Drop cached BVH meshes while preserving precomputed face components."""
        self.points = None
        self.mesh = None
        self.component_meshes.clear()
        self.shapes.clear()
        self.shape_array = None
        self._body_accum.zero_()
        self._cache_target_ptr = None
        self._refit_plan_key = None
        self._refit_plan = None

    def refit(self, body, *, merged=True, update_bounds=True):
        dev = wp.device_from_torch(body.device)
        if self.points is None:
            self.points = body.contiguous().clone()
            self._body_accum.zero_()
            points_wp = from_torch(self.points, dtype=wp.vec3)
            if merged or len(self.components) == 1:
                self.mesh = wp.Mesh(points=points_wp, indices=from_torch(self.indices))
            if len(self.components) > 1:
                for comp_faces, indices in zip(self.components, self.component_indices):
                    mesh = wp.Mesh(points=points_wp, indices=from_torch(indices))
                    self.component_meshes.append(mesh)
                    shape = BodyShape()
                    shape.mesh = mesh.id
                    shape.faces = from_torch(comp_faces)
                    self.shapes.append(shape)
                self.shape_array = wp.array(self.shapes, dtype=BodyShape, device=dev)
            if update_bounds:
                self._update_bounds(points_wp, points_wp, dev, 0)
            if dev.is_cuda:
                meshes_to_refit = []
                if merged and self.mesh is not None:
                    meshes_to_refit.append(self.mesh)
                elif len(self.components) == 1 and self.mesh is not None:
                    meshes_to_refit.append(self.mesh)
                meshes_to_refit.extend(self.component_meshes)
                self._get_refit_plan(meshes_to_refit, dev)
        else:
            prev_wp = from_torch(self.points, dtype=wp.vec3)
            if update_bounds:
                body_c = body if body.is_contiguous() else body.contiguous()
                self._update_bounds(from_torch(body_c, dtype=wp.vec3), prev_wp, dev, 1)
            self.points.copy_(body)
            points_wp = from_torch(self.points, dtype=wp.vec3)
            meshes_to_refit = []
            if merged:
                if self.mesh is None:
                    self.mesh = wp.Mesh(points=points_wp, indices=from_torch(self.indices))
                else:
                    meshes_to_refit.append(self.mesh)
            meshes_to_refit.extend(self.component_meshes)
            self._refit_meshes_fast(meshes_to_refit, dev)
        return self.mesh.id if self.mesh is not None else None

    def allocate_planes(self, n, device) -> ContactPlanes:
        shape = (n, len(self.components), 3)
        return ContactPlanes(
            torch.empty(shape, device=device),
            torch.empty(shape, device=device),
            torch.empty(shape, device=device),
        )

    @torch.no_grad()
    def query(self, candidate, body_next, body_current=None, *, max_dist=1.0e8):
        if body_current is None:
            body_current = body_next
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            mesh = self.refit(body_next, merged=True)
            tensors, outputs = allocate_contact_outputs(candidate)
            wp.launch(_closest, len(candidate), inputs=[
                from_torch(candidate, dtype=wp.vec3), from_torch(body_current, dtype=wp.vec3),
                from_torch(body_next, dtype=wp.vec3), from_torch(self.faces), wp.uint64(mesh), float(max_dist)],
                outputs=outputs, device=wp.device_from_torch(candidate.device))
            if len(self.components) == 1:
                return BodyContact.single(*tensors)
            collisions = query_components(candidate[None], body_next[None], body_current[None],
                                          self.shape_array, len(self.components), max_dist)
        return BodyContact(*tensors, *(tensor[0] for tensor in collisions))

    @torch.no_grad()
    def query_into(self, candidate, body_next, body_current, target, *,
                   max_dist=1.0e8, cull_radius=0.0, prev_faces=None, refit=True):
        if cull_radius == 0.0 and max_dist < 1.0e7:
            cull_radius = max_dist
        dev = device_from_torch(candidate.device)
        n_comp = len(self.components)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            if refit or self.points is None:
                self.refit(body_next, merged=n_comp == 1)
            if prev_faces is not None:
                total = len(candidate) * n_comp
                max_d = float(max_dist)
                probe_margin = min(max_d, 0.010) if max_d < 1.0 else 0.0
                self._ensure_cache(total, candidate.device, target.collision_points.data_ptr(), max_d, prev_faces)
                if n_comp == 1:
                    self.launcher.launch(_closest_planes_cached, len(candidate), inputs=[
                        (candidate, wp.vec3),
                        (body_current, wp.vec3),
                        (body_next, wp.vec3),
                        self._faces_wp,
                        wp.uint64(self.mesh.id),
                        max_d,
                        probe_margin,
                        self._bounds_lo_wp,
                        self._bounds_hi_wp,
                        float(cull_radius),
                        self._body_accum_wp,
                        self._comp_closed_wp,
                        prev_faces.reshape(-1),
                        (self._cache_pos, wp.vec3),
                        self._cache_bacc,
                        self._cache_val,
                        (target.collision_points.squeeze(1), wp.vec3),
                        (target.collision_displacement.squeeze(1), wp.vec3),
                        (target.collision_normals.squeeze(1), wp.vec3),
                    ], device=dev)
                else:
                    self.launcher.launch(_component_contacts_cached, (len(candidate), n_comp), inputs=[
                        (candidate, wp.vec3),
                        (body_current, wp.vec3),
                        (body_next, wp.vec3),
                        self.shape_array,
                        n_comp,
                        max_d,
                        probe_margin,
                        self._bounds_lo_wp,
                        self._bounds_hi_wp,
                        float(cull_radius),
                        self._body_accum_wp,
                        self._comp_closed_wp,
                        prev_faces.reshape(-1),
                        (self._cache_pos, wp.vec3),
                        self._cache_bacc,
                        self._cache_val,
                        (target.collision_points.reshape(-1, 3), wp.vec3),
                        (target.collision_displacement.reshape(-1, 3), wp.vec3),
                        (target.collision_normals.reshape(-1, 3), wp.vec3),
                    ], device=dev)
            elif n_comp == 1:
                self.launcher.launch(_closest_planes, len(candidate), inputs=[
                    (candidate, wp.vec3),
                    (body_current, wp.vec3),
                    (body_next, wp.vec3),
                    self._faces_wp,
                    wp.uint64(self.mesh.id),
                    float(max_dist),
                    self._bounds_lo_wp,
                    self._bounds_hi_wp,
                    float(cull_radius),
                    self._empty_prev_faces,
                    (target.collision_points.squeeze(1), wp.vec3),
                    (target.collision_displacement.squeeze(1), wp.vec3),
                    (target.collision_normals.squeeze(1), wp.vec3),
                ], device=dev)
            else:
                query_components(
                    candidate[None], body_next[None], body_current[None],
                    self.shape_array, n_comp, max_dist,
                    outputs=(target.collision_points[None], target.collision_displacement[None],
                             target.collision_normals[None]),
                    prev_faces=self._empty_prev_faces_3d,
                    bounds=(self._bounds_lo_wp, self._bounds_hi_wp),
                    cull_radius=cull_radius,
                    launcher=self.launcher,
                )
