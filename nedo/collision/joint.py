from dataclasses import dataclass, replace

import torch
import triton

from ..state import ContactPairs, ContactSnapshot
from ..warp_utils import KernelLauncher, from_torch
from .dat import DAT
from .hash import Detector, GridQuery, _next_capacity, query_bipartite
from .topology import contact_filter_keys, mesh_topology


@dataclass(frozen=True)
class JointBodyConfig:
    refresh_interval: int | None = 1
    self_contact: bool = False
    pair_contact_stiffness: float = 0.0
    pair_contact_radius: float | None = None


@dataclass(frozen=True)
class _JointMesh:
    rest: torch.Tensor
    faces: torch.Tensor
    edges: torch.Tensor
    config: object
    faces_i32: torch.Tensor | None = None
    edges_i32: torch.Tensor | None = None
    vertex_triangle_filter: torch.Tensor | None = None
    edge_edge_filter: torch.Tensor | None = None
    cloth_counts: tuple[int, int, int] | None = None


def _primitive_extents(positions, primitives):
    pts = positions[primitives]
    return (pts.max(1).values - pts.min(1).values).max(1).values


def _remap_keys(keys, old_cols, new_cols, row_offset=0, col_offset=0):
    return (keys // old_cols + row_offset) * new_cols + (keys % old_cols + col_offset)


class BodyDAT:
    def __init__(self, cloth, body, body_faces, solver_config, config: JointBodyConfig):
        self.nv = len(cloth.rest)
        self.nf = len(cloth.faces)
        self.ne = len(cloth.edges)
        self.config = config
        self.body_surface = torch.zeros(len(body), dtype=torch.bool, device=body.device)
        self.body_surface[body_faces.flatten()] = True
        self.has_unused_vertices = not bool(self.body_surface.all())
        self.surface_vertices = torch.cat((torch.ones(self.nv, dtype=torch.bool, device=body.device),
                                           self.body_surface))

        body_edges, _, _ = mesh_topology(body_faces)
        faces = torch.cat((cloth.faces, body_faces + self.nv))
        edges = torch.cat((cloth.edges, body_edges + self.nv))
        rest = torch.cat((cloth.rest, body))
        self.model = _JointMesh(
            rest=rest,
            faces=faces,
            edges=edges,
            config=cloth.config,
            faces_i32=faces.int().contiguous(),
            edges_i32=edges.int().contiguous(),
        )
        self.solver_config = replace(solver_config, vt_buffer_size=None, ee_buffer_size=None)

        det_model = self._build_detector_mesh(cloth, body, body_faces, body_edges, solver_config.filter_rings)
        if not config.self_contact:
            det_model = replace(det_model, cloth_counts=(self.nv, self.nf, self.ne))
        self.detector = Detector(det_model, self.solver_config)
        self.dat = DAT(self.model, query_radius=solver_config.query_radius, gamma=solver_config.dat_gamma)
        self.faces_wp = from_torch(self.model.faces_i32)
        self.edges_wp = from_torch(self.model.edges_i32)
        self.pressure_launcher = KernelLauncher()
        self._current_buf = torch.empty_like(rest)
        self._proposal_buf = torch.empty_like(rest)
        self.surface_mask_i32 = self.surface_vertices.to(torch.int32).contiguous() if self.has_unused_vertices else None
        self._jcounts = torch.zeros(6, dtype=torch.int32, device=body.device)
        self._jsafe = torch.zeros(1, dtype=torch.int32, device=body.device)
        self.snapshot = None
        self.cloth_snapshot = None
        self.updates = 0
        self.detections = 0

    def _build_detector_mesh(self, cloth, body, body_faces, body_edges, filter_rings):
        # Keep oversized collider primitives (e.g. ground planes) out of the fine spatial hash grid.
        cloth_ext = float(_primitive_extents(cloth.rest, cloth.faces).max()) if self.nf else 0.0
        large_thresh = max(4.0 * cloth_ext, 0.08)
        bf_large = None
        be_large = None
        if not self.config.self_contact:
            if len(body_faces):
                bf_large = _primitive_extents(body, body_faces) > large_thresh
            if len(body_edges):
                be_large = _primitive_extents(body, body_edges) > large_thresh
        self.has_large = bf_large is not None and bool(bf_large.any() or be_large.any())
        if (self.has_large and self.solver_config.collision_backend == "counting"
                and not self.config.self_contact):
            large_f = int(bf_large.sum()) if bf_large is not None else 0
            large_e = int(be_large.sum()) if be_large is not None else 0
            if (large_f <= 0.08 * max(len(self.model.faces), 1)
                    and large_e <= 0.08 * max(len(self.model.edges), 1)):
                self.has_large = False

        if self.has_large:
            small_bf_ids = (~bf_large).nonzero().flatten()
            large_bf_ids = bf_large.nonzero().flatten()
            small_be_ids = (~be_large).nonzero().flatten()
            large_be_ids = be_large.nonzero().flatten()
            small_faces = torch.cat((cloth.faces, body_faces[small_bf_ids] + self.nv))
            small_edges = torch.cat((cloth.edges, body_edges[small_be_ids] + self.nv))
            self.small_face_map = torch.cat((
                torch.arange(self.nf, dtype=torch.int32, device=body.device),
                (small_bf_ids + self.nf).to(torch.int32),
            ))
            self.small_edge_map = torch.cat((
                torch.arange(self.ne, dtype=torch.int32, device=body.device),
                (small_be_ids + self.ne).to(torch.int32),
            ))
            self.large_faces = (body_faces[large_bf_ids] + self.nv).int().contiguous()
            self.large_edges = (body_edges[large_be_ids] + self.nv).int().contiguous()
            self.large_face_map = (large_bf_ids + self.nf).to(torch.int32)
            self.large_edge_map = (large_be_ids + self.ne).to(torch.int32)
            self.cloth_edges_i32 = cloth.edges.int().contiguous()
            vt = _remap_keys(cloth.vertex_triangle_filter, self.nf, len(small_faces)).sort().values
            ee = _remap_keys(cloth.edge_edge_filter, self.ne, len(small_edges)).sort().values
            return _JointMesh(
                rest=self.model.rest,
                faces=small_faces,
                edges=small_edges,
                config=cloth.config,
                vertex_triangle_filter=vt,
                edge_edge_filter=ee,
            )

        vt = _remap_keys(cloth.vertex_triangle_filter, self.nf, len(self.model.faces))
        ee = _remap_keys(cloth.edge_edge_filter, self.ne, len(self.model.edges))
        if self.config.self_contact or self.solver_config.collision_backend != "counting":
            body_vt, body_ee = contact_filter_keys(body_faces, body_edges, len(body), filter_rings)
            # Both CSR key sequences are sorted, and body rows follow cloth rows.
            vt = torch.cat((vt, _remap_keys(body_vt, len(body_faces), len(self.model.faces),
                                            row_offset=self.nv, col_offset=self.nf)))
            ee = torch.cat((ee, _remap_keys(body_ee, len(body_edges), len(self.model.edges),
                                            row_offset=self.ne, col_offset=self.ne)))
        return replace(self.model, vertex_triangle_filter=vt, edge_edge_filter=ee)

    def pack(self, cloth: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        return torch.cat((cloth, body), out=self._current_buf)

    @property
    def can_gpu_partition(self) -> bool:
        return (not self.has_large and not self.config.self_contact
                and self.solver_config.collision_backend == "counting"
                and self.model.rest.is_cuda)

    @torch.no_grad()
    def detect(self, positions):
        reference = positions.clone()
        if self.can_gpu_partition:
            query = self.detector.get_query(reference, self.dat.query_radius, self.solver_config.edge_eps, True)
            summary = query.run(reference).tolist()
            _, vt_max, _, ee_max = summary
            capacities = (_next_capacity(query.vt, vt_max), _next_capacity(query.ee, ee_max))
            if capacities != query.capacities:
                query = GridQuery(
                    self.detector, query.positions, query.radius, query.epsilon, capacities,
                    capture=query.graph is not None,
                )
                self.detector.captured_query = query
                summary = query.run(query.positions).tolist()
            vt_tot, _, ee_tot, _ = summary
            dev = reference.device
            vt_cap = triton.next_power_of_2(max(vt_tot, 1))
            ee_cap = triton.next_power_of_2(max(ee_tot, 1))
            def _alloc_pairs(vc, ec):
                v_buf = torch.empty((2, vc), dtype=torch.int32, device=dev)
                e_buf = torch.empty((2, ec), dtype=torch.int32, device=dev)
                return ContactPairs(v_buf[0], v_buf[1], e_buf[0], e_buf[1])
            all_buf = _alloc_pairs(vt_cap, ee_cap)
            cloth_buf = _alloc_pairs(vt_cap, ee_cap)
            cross_buf = _alloc_pairs(vt_cap, ee_cap)
            all_bends = torch.zeros(32, dtype=torch.int32, device=dev)
            cloth_bends = torch.zeros(32, dtype=torch.int32, device=dev)
            cross_bends = torch.zeros(32, dtype=torch.int32, device=dev)
            query.counting.partition_joint_into(
                all_buf, cloth_buf, cross_buf,
                all_bends, cloth_bends, cross_bends,
                self._jcounts, self._jsafe,
                self.nv, self.nf, self.ne, self.surface_mask_i32,
            )
            av, ae, cv, ce, xv, xe = self._jcounts.tolist()
            rad = self.dat.query_radius
            all_pairs = ContactPairs(all_buf.vertex_ids[:av], all_buf.face_ids[:av],
                                     all_buf.edge_a[:ae], all_buf.edge_b[:ae],
                                     bucket_ends=all_bends, bucket_radius=rad)
            cloth_pairs = ContactPairs(cloth_buf.vertex_ids[:cv], cloth_buf.face_ids[:cv],
                                       cloth_buf.edge_a[:ce], cloth_buf.edge_b[:ce],
                                       bucket_ends=cloth_bends, bucket_radius=rad)
            cross_pairs = ContactPairs(cross_buf.vertex_ids[:xv], cross_buf.face_ids[:xv],
                                       cross_buf.edge_a[:xe], cross_buf.edge_b[:xe],
                                       bucket_ends=cross_bends, bucket_radius=rad)
            self.snapshot = ContactSnapshot(reference, all_pairs)
            self.cloth_snapshot = ContactSnapshot(reference[:self.nv], cloth_pairs)
            self.cross_pairs = cross_pairs
            self.updates = 0
            self.detections += 1
            return

        pairs = self.detector.detect(reference, self.dat.query_radius, capture=positions.is_cuda)
        # The counting search prunes body-only pairs before its narrow phase.
        # Only pay for a second compaction when this mesh needs further filtering.
        if not self.config.self_contact and self.solver_config.collision_backend != "counting":
            keep_vt = self.surface_vertices[pairs.vertex_ids] & ((pairs.vertex_ids < self.nv) | (pairs.face_ids < self.nf))
            keep_ee = (pairs.edge_a < self.ne) | (pairs.edge_b < self.ne)
            pairs = pairs.select(keep_vt, keep_ee)
        elif self.has_unused_vertices:
            vt_idx = self.surface_vertices[pairs.vertex_ids].nonzero().flatten()
            pairs = ContactPairs(pairs.vertex_ids[vt_idx], pairs.face_ids[vt_idx], pairs.edge_a, pairs.edge_b)

        vt_v = pairs.vertex_ids
        vt_f = pairs.face_ids
        ee_a = pairs.edge_a
        ee_b = pairs.edge_b
        if self.has_large:
            vt_f = self.small_face_map[vt_f]
            ee_a = self.small_edge_map[ee_a]
            ee_b = self.small_edge_map[ee_b]
            lv, lf, lea, leb = query_bipartite(
                reference, self.nv, self.cloth_edges_i32, self.large_faces, self.large_edges,
                self.dat.query_radius, self.solver_config.edge_eps)
            if lv.numel():
                vt_v = torch.cat((vt_v, lv))
                vt_f = torch.cat((vt_f, self.large_face_map[lf]))
            if lea.numel():
                ee_a = torch.cat((ee_a, lea))
                ee_b = torch.cat((ee_b, self.large_edge_map[leb]))

        if self.has_large:
            pairs = ContactPairs(vt_v, vt_f, ee_a, ee_b)
        else:
            pairs = ContactPairs(
                vt_v, vt_f, ee_a, ee_b,
                bucket_ends=pairs.bucket_ends,
                bucket_radius=pairs.bucket_radius,
            )
        self.snapshot = ContactSnapshot(reference, pairs)

        cloth_vt = (pairs.vertex_ids < self.nv) & (pairs.face_ids < self.nf)
        cloth_ee = (pairs.edge_a < self.ne) & (pairs.edge_b < self.ne)
        self.cloth_snapshot = ContactSnapshot(reference[:self.nv], pairs.select(cloth_vt, cloth_ee))

        # Cloth vertices already get nearest-body forces; keep body-vertex/cloth-face and cross EE pairs.
        cross_vt = (pairs.vertex_ids >= self.nv) & (pairs.face_ids < self.nf)
        cross_ee = (pairs.edge_a < self.ne) & (pairs.edge_b >= self.ne)
        self.cross_pairs = pairs.select(cross_vt, cross_ee)
        self.updates = 0
        self.detections += 1

    @torch.no_grad()
    def project(self, cloth, body, cloth_proposal, body_proposal, *, current=None):
        if current is None:
            current = torch.cat((cloth, body), out=self._current_buf)
        if self.snapshot is None or (self.config.refresh_interval is not None
                                      and self.updates >= self.config.refresh_interval):
            self.detect(current)
        proposal = torch.cat((cloth_proposal, body_proposal), out=self._proposal_buf)
        track_from = -1 if self.has_unused_vertices else self.nv
        result = self.dat.project(self.snapshot, proposal, current, track_moved_from=track_from)
        positions = result.positions
        self.updates += 1
        if self.has_unused_vertices:
            positions[self.nv:] = torch.where(self.body_surface[:, None], positions[self.nv:], body_proposal)
            body_moved = (positions[self.nv:] != body).any().to(torch.int32)
            refresh, moved = torch.stack((result.needs_refresh[0], body_moved)).tolist()
        else:
            refresh, moved = result.needs_refresh.tolist()
        if refresh:
            self.detect(positions)
        self.last_body_moved = bool(moved)
        return positions[:self.nv], positions[self.nv:]
