from dataclasses import dataclass
import math

import torch
import warp as wp

from ..collision import BodyContactQuery, DAT, Detector, SurfaceDetector
from ..config import SolverConfig
from ..energy import Energy, StitchEnergy, TetEnergy, scalar_terms
from ..nn.fused import FusedOptimizer
from ..nn.network import MeshGraph
from ..state import ContactPairs, ContactSnapshot, Control, History, State
from ..warp_utils import KernelLauncher, warp_stream

_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


@wp.kernel(enable_backward=False)
def _predict_step(
    positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    previous_velocity: wp.array[wp.vec3],
    vel_scale: float,
    dt: float,
    gravity_step: float,
    mode: int,
    inertial: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
):
    i = wp.tid()
    v = velocity[i]
    inert = positions[i] + vel_scale * v
    inertial[i] = inert
    if mode == 0 or gravity_step == 0.0:
        target[i] = inert
    elif mode == 2:
        target[i] = wp.vec3(inert[0], inert[1] - gravity_step, inert[2])
    else:
        dy = wp.clamp((previous_velocity[i][1] - v[1]) * dt, 0.0, gravity_step)
        target[i] = wp.vec3(inert[0], inert[1] - dy, inert[2])


@dataclass(frozen=True)
class StepResult:
    positions: torch.Tensor
    history: History
    energy: torch.Tensor | None
    terms: dict[str, torch.Tensor] | None = None


class Solver:
    """Time-stepper optimizing the incremental potential with a learned graph optimizer."""

    def __init__(self, model, network, body_faces, *, config=None, prescribe_pins=False,
                 body_query=None, detector=None, graph=None, pin_indices=None):
        self.model = model
        self.network = network
        self.pin_indices = model.pinned.nonzero().flatten() if pin_indices is None else pin_indices
        self.has_pins = self.pin_indices.numel() > 0
        self.prescribe_pins = prescribe_pins
        self.config = config or SolverConfig()
        self._fused_cache = None
        self.iteration_graph = None
        self._launcher = KernelLauncher()
        volumetric = model.tets is not None
        base_energy = Energy(model, self.config)
        self.energy = TetEnergy(base_energy) if volumetric else base_energy
        if detector is not None:
            detector.model = model
            detector.config = self.config
            self.detector = detector
        else:
            self.detector = SurfaceDetector(model, self.config) if volumetric else Detector(model, self.config)
        if body_query is not None:
            self.body_query = body_query
        else:
            self.body_query = BodyContactQuery(body_faces) if len(body_faces) else None
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=model.rest.device) for _ in range(4))
        )

        if graph is not None:
            self.graph = graph
        else:
            loops = torch.arange(len(model.rest), device=model.rest.device).expand(2, -1)
            graph_edges = model.edges if model.graph_edges is None else model.graph_edges
            edges = torch.cat((graph_edges.T, graph_edges.T.flip(0), loops), dim=1)
            self.graph = MeshGraph.build(edges, len(model.rest))

        if not network.training:
            self.inference_network()
        if self.config.dat:
            self.dat = DAT(model, query_radius=self.config.query_radius, gamma=self.config.dat_gamma)
            # Cap learned log_scale to DAT's single-step displacement radius to prevent runaway scale feedback.
            self.max_log_scale = math.log(0.5 * self.dat.gamma * self.dat.query_radius)
        else:
            self.dat = None
            self.max_log_scale = None

    def clamp_log_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        return log_scale if self.max_log_scale is None else log_scale.clamp_max(self.max_log_scale)

    @torch.no_grad()
    def detect(self, reference) -> ContactSnapshot:
        reference = reference.detach().contiguous().clone()
        contacts = self.detector.detect(
            reference,
            self.config.query_radius,
            capture=self.config.cuda_graph and not self.network.training,
        )
        return ContactSnapshot(reference, contacts)

    def constrain(self, positions, control):
        if not self.has_pins:
            return positions
        result = positions.clone()
        result[self.pin_indices] = control.pin_targets
        return result

    def _truncate(self, state, proposed):
        if self.dat is None:
            return proposed
        current = state.positions if state.candidate is None else state.candidate
        projection = self.dat.project(state.collision_snapshot, proposed, current)
        projected = projection.positions
        if projection.needs_refresh[0]:
            state.collision_snapshot = self.detect(projected)
        return projected

    def inference_network(self):
        if not FusedOptimizer.supports(self.network):
            return self.network
        version = (id(self.network), tuple(p._version for p in self.network.parameters()))
        if self._fused_cache is None or self._fused_cache[0] != version:
            self._fused_cache = (version, FusedOptimizer(self.network, self.graph, len(self.model.rest)))
            self.iteration_graph = None
        return self._fused_cache[1]

    def predict(self, state: State, control: Control, *, inertial_out=None, target_out=None):
        dt = self.model.config.dt
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        mode = _INIT_MODES[self.config.initialization]
        gravity_step = self.model.config.gravity * (dt * dt)
        if inertial_out is None:
            inertial_out = torch.empty_like(state.positions)
        if target_out is None:
            target_out = inertial_out if (mode == 0 or gravity_step == 0.0) else torch.empty_like(state.positions)
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        with wp.ScopedStream(warp_stream(state.positions.device), sync_enter=False, sync_exit=False):
            self._launcher.launch(
                _predict_step,
                len(state.positions),
                [
                    (state.positions, wp.vec3),
                    (state.velocity, wp.vec3),
                    (prev_vel, wp.vec3),
                    float(dt * damping),
                    float(dt),
                    float(gravity_step),
                    int(mode),
                    (inertial_out, wp.vec3),
                    (target_out, wp.vec3),
                ],
            )
        if self.has_pins:
            inertial_out[self.pin_indices] = control.pin_targets
            if target_out is not inertial_out:
                target_out[self.pin_indices] = control.pin_targets
        return inertial_out, target_out

    @torch.no_grad()
    def prepare(self, state: State, control: Control):
        if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
            self.energy.targets = control.attachment_targets
        if self.prescribe_pins and self.has_pins:
            state.positions = self.constrain(state.positions, control)
        if self.body_query is not None:
            state.body_contact = self.body_query.query(state.positions, control.body_next, control.body_current)
        else:
            state.body_contact = None
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        state.inertial, target = self.predict(state, control)
        if self.dat is None:
            if self.model.config.cloth_contact_stiffness == 0.0:
                state.collision_snapshot = ContactSnapshot(target.detach(), self._empty_pairs)
            else:
                state.collision_snapshot = self.detect(target)
            state.candidate = target.detach()
        else:
            if not self.config.reuse_contacts or state.collision_snapshot is None:
                state.collision_snapshot = self.detect(state.positions)
            if target is not state.inertial:
                state.candidate = state.positions.detach()
                for _ in range(8):
                    projection = self.dat.project(state.collision_snapshot, target, state.candidate)
                    state.candidate = projection.positions.detach()
                    if not projection.needs_refresh[0]:
                        break
                    state.collision_snapshot = self.detect(state.candidate)
            else:
                state.candidate = self._truncate(state, state.inertial).detach()
        state.iteration = 0
        if state.history is None:
            state.history = self.network.initial_history(state.positions[None])

    def network_inputs(self, state: State, candidate, *, body_stiffness=None, cloth_stiffness=None):
        gradient = self.energy.gradient(
            candidate,
            state.inertial,
            state.positions,
            state.body_contact,
            cloth_pairs=state.collision_snapshot.contacts,
            cloth_stiffness=cloth_stiffness,
            body_stiffness=body_stiffness,
            reference=state.collision_snapshot.reference,
        )
        return {
            "gradient": gradient[None],
            "history": state.history,
            "pinned": self.model.pinned,
            "graph": self.graph,
        }

    def evaluate_update(self, state, control, update, history, *, body_stiffness=None,
                        cloth_stiffness=None, compute_energy=True) -> StepResult:
        current = state.candidate.detach()
        proposal = self._truncate(state, self.constrain(current + update[0], control))
        energy = None
        terms = {}
        if compute_energy:
            energy, terms = self.energy.evaluate(
                proposal,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
                cloth_stiffness=cloth_stiffness,
                body_stiffness=body_stiffness,
            )
        next_history = History(
            history.last_gradient,
            (proposal - current)[None],
            self.clamp_log_scale(history.log_scale),
        )
        return StepResult(proposal, next_history, energy, terms)

    def network_update(self, inputs):
        network = self.network if self.network.training else self.inference_network()
        return network(**inputs)

    def iterate(self, state: State, control: Control, *, body_stiffness=None,
                cloth_stiffness=None, compute_energy=True) -> StepResult:
        inputs = self.network_inputs(
            state,
            state.candidate.detach(),
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
        )
        update, history = self.network_update(inputs)
        return self.evaluate_update(
            state,
            control,
            update,
            history,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
            compute_energy=compute_energy,
        )

    @torch.no_grad()
    def accept(self, state: State, result: StepResult):
        state.candidate = result.positions.detach()
        state.history = result.history.detach()
        state.iteration += 1

    @torch.no_grad()
    def finish(self, state: State, *, velocity: torch.Tensor | None = None):
        if velocity is None:
            velocity = (state.candidate - state.positions) / self.model.config.dt
        state.previous_velocity = state.velocity.detach()
        state.velocity = velocity.detach()
        state.positions = state.candidate.detach()
        state.candidate = None
        state.inertial = None
        if not self.config.reuse_contacts:
            state.collision_snapshot = None
        state.body_contact = None
        state.iteration = 0
        state.frame += 1

    @torch.no_grad()
    def step(self, state: State, control: Control, *, body_stiffness=None, cloth_stiffness=None,
             compute_energy=True):
        if self.config.cuda_graph and not self.network.training:
            from .graph import ITER_INDEX

            self.inference_network()
            graph = self.iteration_graph
            key = (body_stiffness, cloth_stiffness)
            if graph is not None and graph.is_resident(state, key):
                overflowed = graph.run_resident_batch([control], do_finish_last=not compute_energy)
                if not overflowed:
                    return self._finalize_resident(
                        graph, state, 1,
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=compute_energy,
                    )
                # Capacity overflowed inside the resident graph: rebuild and finish on host.
                state.iteration = graph.last_status[ITER_INDEX]
                state.positions = graph.state.positions.clone()
                state.velocity = graph.state.velocity.clone()
                state.previous_velocity = graph.state.previous_velocity.clone()
                graph.store(state, materialize_snapshot=False)
                if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
                    self.energy.targets = control.attachment_targets
                state.collision_snapshot = self.detect(state.candidate)
                return self._step_graph(
                    state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=compute_energy,
                )
            self.prepare(state, control)
            return self._step_graph(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=compute_energy,
            )

        self.prepare(state, control)
        for iteration in range(self.config.iterations):
            is_last = iteration == self.config.iterations - 1
            result = self.iterate(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=is_last and compute_energy,
            )
            self.accept(state, result)
        self.finish(state)
        return scalar_terms(result.terms) if compute_energy else {}

    def _finalize_resident(self, graph, state, steps, *, body_stiffness, cloth_stiffness, compute_energy):
        terms = {}
        if compute_energy:
            _, raw_terms = graph.energy.evaluate(
                graph.state.candidate,
                graph.state.inertial,
                graph.state.positions,
                graph.body,
                cloth_pairs=graph.active_pairs(),
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
            terms = scalar_terms(raw_terms)
            dt = self.model.config.dt
            graph.state.previous_velocity.copy_(graph.state.velocity)
            graph.state.velocity.copy_((graph.state.candidate - graph.state.positions) / dt)
            graph.state.positions.copy_(graph.state.candidate)
            graph.store_snapshot(state)
        else:
            # Latest contact snapshot remains resident inside `graph`; clear host snapshot so it cannot go stale.
            state.collision_snapshot = None
        state.positions = graph.state.positions.clone()
        state.velocity = graph.state.velocity.clone()
        state.previous_velocity = graph.state.previous_velocity.clone()
        state.history = graph.state.history.clone()
        state.candidate = None
        state.inertial = None
        state.body_contact = None
        state.iteration = 0
        state.frame += steps
        graph.mark_resident(state)
        return terms

    @torch.no_grad()
    def step_many(self, state: State, controls, *, body_stiffness=None, cloth_stiffness=None,
                  compute_last_energy=False):
        if not controls:
            return {}
        if len(controls) > 1 and self.config.cuda_graph and not self.network.training:
            self.inference_network()
            key = (body_stiffness, cloth_stiffness)
            graph = self.iteration_graph
            if graph is None or not graph.is_resident(state, key):
                first, *controls = controls
                self.step(
                    state, first,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=False,
                )
                graph = self.iteration_graph
            if graph is not None and graph.is_resident(state, key):
                overflowed = graph.run_resident_batch(controls, do_finish_last=not compute_last_energy)
                if not overflowed:
                    return self._finalize_resident(
                        graph, state, len(controls),
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=compute_last_energy,
                    )
                # Overflowed: drop resident state and clear any outdated host snapshot before replaying.
                graph.resident = None
                graph.snapshot_source = None
                state.collision_snapshot = None

        terms = {}
        for index, control in enumerate(controls, 1):
            terms = self.step(
                state, control,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=compute_last_energy and index == len(controls),
            )
        return terms

    def _step_graph(self, state, control, *, body_stiffness, cloth_stiffness, compute_energy):
        from .graph import IterationGraph

        key = (body_stiffness, cloth_stiffness)
        graph = self.iteration_graph
        loaded = False
        while state.iteration < self.config.iterations:
            if graph is None or graph.key != key or not graph.fits(state.collision_snapshot):
                if loaded:
                    graph.store(state)
                graph = IterationGraph(
                    self, state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                )
                self.iteration_graph = graph
                loaded = False
            if not loaded:
                graph.load(state, control)
                loaded = True
            else:
                graph.load_snapshot(state.collision_snapshot)
            state.iteration, refresh = graph.run()
            state.candidate = graph.state.candidate
            if refresh:
                state.collision_snapshot = self.detect(state.candidate)

        materialize = compute_energy or not graph.prepare_in_graph
        graph.store(state, materialize_snapshot=materialize)
        can_reside = graph.prepare_in_graph and graph.fits(state.collision_snapshot)
        terms = {}
        if compute_energy:
            _, terms = self.energy.evaluate(
                state.candidate,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
        self.finish(state)
        if can_reside:
            if not materialize:
                state.collision_snapshot = None
            graph.state.positions.copy_(state.positions)
            graph.state.velocity.copy_(state.velocity)
            graph.state.previous_velocity.copy_(state.previous_velocity)
            graph.mark_resident(state)
        return scalar_terms(terms) if compute_energy else {}
