"""Memory-bounded block calibration with aligned float and student streams."""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import importlib.metadata
import inspect
import json
import logging
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
from torch import nn

from .calibration.batches import call_batch, move_batch
from .calibration.probe import StatisticsRegistry
from .graph.schedule import QuantizationSchedule
from .pipeline import QuantizationPipeline
from .plan import QuantizationPlan
from .recipe_config import QuantizationRecipeConfig
from .t2n.model_io import load_quantized_model, save_quantized_model

LOGGER = logging.getLogger(__name__)

# Leaves that hash identically across processes. Checkpointed streams are
# reloaded with torch.load(weights_only=True), which accepts little more than
# these anyway; a default object repr would embed a memory address and make
# every restart look like a different run.
_PLAIN_LEAVES = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    torch.dtype,
    torch.device,
)


def _fingerprint(value: Any, digest: Any) -> None:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    elif isinstance(value, dict):
        digest.update(str(("dict", len(value))).encode())
        # Keys of mixed types do not sort against each other; order by type,
        # then by value within a type, and hash each key with its type so that
        # 1 and "1" stay distinct.
        for key, item in sorted(
            value.items(), key=lambda kv: (type(kv[0]).__qualname__, repr(kv[0]))
        ):
            _fingerprint(key, digest)
            _fingerprint(item, digest)
    elif isinstance(value, list | tuple):
        digest.update(str((type(value).__name__, len(value))).encode())
        for item in value:
            _fingerprint(item, digest)
    elif isinstance(value, _PLAIN_LEAVES):
        digest.update(f"{type(value).__qualname__}:{value!r}".encode())
    else:
        raise TypeError(
            f"Cannot checkpoint a block stream holding {type(value).__qualname__}: "
            "checkpointed batches and outputs must be tensor trees of dicts, "
            "lists and tuples with plain scalar leaves"
        )


def _package_version() -> str:
    """Installed neuropress version, so a release with other numerics recomputes."""
    try:
        return importlib.metadata.version("neuropress")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _device_kind(device: torch.device) -> str:
    # 'cuda' and 'cuda:0' select the same kernels; only the backend can
    # change the numerics a checkpoint captured.
    return device.type


@dataclass
class BlockCalibrationResult:
    """Adapted block and aligned CPU outputs before/after quantization.

    ``reference_outputs`` always come from the original float block applied to
    float-stream inputs. ``student_outputs`` use quantized upstream inputs and
    the adapted block. A resumed result restores both streams and the model.
    """

    name: str
    model: nn.Module
    reference_outputs: list[Any]
    student_outputs: list[Any]
    kept_float: dict[str, str]
    resumed: bool = False
    schedule: QuantizationSchedule | None = None


class BlockRefiner(Protocol):
    """Changes a stage's plan before it is applied, knowing the whole block.

    Called once per stage, after the estimator and before the adapter, with
    the block (stage targets still float, earlier stages adapted), the stage's
    plan, the student-stream input batches on the host, a callable returning
    the frozen float block on the forward device, and the forward device. It
    edits the plan in place. :class:`~neuropress.gsq_refiner.GSQRefiner` is one.
    Its ``fingerprint(name)`` (or ``fingerprint()``), if it defines one, or
    else its ``repr`` enters the checkpoint fingerprint of block *name*, so it
    must describe every setting that changes that block's result; the default
    object repr is refused. A resumed block does not
    call the refiner, so state it keeps (``GSQRefiner.history``) covers only
    the blocks fitted in this process. An optional ``needs_teacher(name)``
    returning ``False`` says the refiner fits nothing in block *name*, so the
    float copy of that block is not taken for it.
    """

    def refine(
        self,
        block: nn.Module,
        plan: QuantizationPlan,
        batches: list[Any],
        teacher: Callable[[], nn.Module],
        *,
        device: torch.device,
        name: str = "",
    ) -> None:
        """Edit the stage's *plan* in place."""
        ...


def _refiner_hook(refiner: Any, hook: str, name: str) -> None:
    """Call a refiner's optional ``start(name)`` or ``finish(name)``.

    A refiner sees one stage at a time. ``start`` runs before a block's first
    stage, ``finish`` after its last, where the refiner can tell that
    something it was given never came up in any of them.
    """
    method = getattr(refiner, hook, None)
    if callable(method):
        method(name)


def for_block(choice: Any, name: str, what: str) -> Any:
    """*choice* for block *name*: itself, or the first pattern match of a mapping.

    A mapping goes from block-name patterns (``fnmatch``) to per-block values,
    for models whose blocks differ (hybrid attention, dense first layers of an
    MoE). A block no pattern matches is refused rather than skipped.
    """
    if not isinstance(choice, Mapping):
        return choice
    for pattern, value in choice.items():
        if fnmatch.fnmatchcase(name, pattern):
            return value
    raise ValueError(f"no {what} pattern matches block {name!r}: {list(choice)}")


def _checked_stages(stages: Any) -> tuple[tuple[str, ...], ...]:
    """*stages* as a tuple of tuples, refusing a malformed schedule."""
    flat_paths = ValueError(
        "stages is a tuple of stages, each a tuple of module paths "
        '(stages=(("a", "b"),)), not a tuple of paths'
    )
    if isinstance(stages, str):
        raise flat_paths
    # materialized first, so that checking a one-shot iterable does not use it up
    stages = tuple(stages)
    if any(isinstance(s, str) for s in stages):
        raise flat_paths
    stages = tuple(tuple(stage) for stage in stages)
    flat = [path for stage in stages for path in stage]
    if not stages or not all(stages) or len(set(flat)) != len(flat):
        raise ValueError("Stages must be nonempty with distinct module paths")
    return stages


def _estimator_targets(estimator: Any) -> list[str] | None:
    """The targets a prepared estimator selects, or ``None`` if it cannot tell."""
    declare = getattr(estimator, "declare_targets", None)
    if callable(declare):
        try:
            return list(declare())
        except NotImplementedError:
            return None
    members = getattr(estimator, "estimators", None)
    if isinstance(members, list):  # CompositeEstimator
        found = [_estimator_targets(member) for member in members]
        if any(targets is None for targets in found):
            return None
        return [t for targets in found if targets is not None for t in targets]
    targets = getattr(estimator, "_target_modules", None)
    return list(targets) if isinstance(targets, dict) else None


def _estimator_aliases(estimator: Any) -> dict[str, str]:
    """Each path sharing a target's weight, mapped to that target.

    The adapter quantizes an alias with its target and keeps them tied.
    """
    members = getattr(estimator, "estimators", None)
    if isinstance(members, list):  # CompositeEstimator
        return {
            a: t for member in members for a, t in _estimator_aliases(member).items()
        }
    aliases = getattr(estimator, "_tied_aliases", None) or {}
    return {alias: target for target, names in aliases.items() for alias in names}


def _refiner_fingerprint(refiner: Any, name: str) -> str:
    """What identifies a refiner's settings for block *name* across processes.

    A ``fingerprint(name)`` (the name goes to a required positional
    parameter) or ``fingerprint()`` method if it has one, else
    its ``repr``; the default object repr holds a memory address, which would
    make every checkpoint miss, so it is refused.
    """
    fingerprint = getattr(refiner, "fingerprint", None)
    if callable(fingerprint):
        try:
            parameters = list(inspect.signature(fingerprint).parameters.values())
        except (TypeError, ValueError):
            parameters = []
        # a parameter called name gets it by keyword (keyword-only included);
        # otherwise only a required positional parameter receives it: an
        # optional one (verbose=False) or *args was not written to take it
        if any(
            p.name == "name" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            for p in parameters
        ):
            return str(fingerprint(name=name))
        takes_name = any(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            and p.default is p.empty
            for p in parameters
        )
        return str(fingerprint(name) if takes_name else fingerprint())
    if type(refiner).__repr__ is object.__repr__:
        raise ValueError(
            f"{type(refiner).__name__} has no stable repr for checkpoint "
            "fingerprints: give it a fingerprint() method or a __repr__ that "
            "describes its settings (a dataclass has one)"
        )
    return repr(refiner)


class BlockQuantizationPipeline:
    """Execute recipes one float block at a time, with optional teacher observations.

    ``input_source='float'`` collects each block's statistics on the original
    float stream, equivalent to a full float-model collection for a deterministic
    partition. ``'sequential'`` collects on the adapted upstream stream. The
    estimator's requests, including paired collectors, determine the objective.

    ``inference_model`` may supply an inference view of an adapted block, for
    example a copy with packed weights materialized for GPU calibration. It must
    not mutate the original block. Its semantics must be included in ``run_id``
    when checkpointing. Block inputs/outputs are CPU tensor trees between calls.

    ``target_paths`` enables dependency stages within each block: collect and
    adapt independent targets together, then recollect for dependent targets.
    The trace requires a functional eval forward; teacher weights stay frozen.
    ``stages`` gives the stages explicitly instead (block-relative module
    paths, in order), with no trace and no dependency check. For models whose
    blocks differ, it may map block-name patterns (``fnmatch``, first match
    wins) to each block's stages; a block no pattern matches is refused, and
    one mapped to ``()`` stays float.

    ``refiner`` (a :class:`BlockRefiner`) may rewrite each stage's plan before
    it is applied, for example to fit the codes to the float block's output.
    It needs ``input_source='sequential'``.
    """

    def __init__(
        self,
        config: QuantizationRecipeConfig,
        *,
        input_source: Literal["float", "sequential"] = "sequential",
        forward_device: str | torch.device = "cpu",
        estimation_device: str | torch.device = "cpu",
        checkpoint_dir: str | Path | None = None,
        run_id: str | None = None,
        inference_model: Callable[[nn.Module], nn.Module] | None = None,
        target_paths: tuple[str, ...] | None = None,
        stages: tuple[tuple[str, ...], ...]
        | Mapping[str, tuple[tuple[str, ...], ...]]
        | None = None,
        refiner: BlockRefiner | None = None,
    ) -> None:
        if input_source not in {"float", "sequential"}:
            raise ValueError("input_source must be float or sequential")
        if config.preprocessing:
            raise ValueError("Apply whole-model preprocessing before block calibration")
        if config.kernel_lowering is not None:
            raise ValueError(
                "Set kernel_lowering=None; lower kernels after block calibration"
            )
        if checkpoint_dir is not None and not run_id:
            raise ValueError(
                "Checkpointing requires run_id identifying the model/data/forward contract"
            )
        if target_paths is not None and input_source != "sequential":
            raise ValueError("Dependency stages require input_source=sequential")
        if stages is not None:
            if target_paths is not None:
                raise ValueError("Give either target_paths or stages")
            if input_source != "sequential":
                raise ValueError("Explicit stages require input_source=sequential")
            if isinstance(stages, Mapping):
                # per block-name pattern, for models whose blocks differ
                if not stages:
                    raise ValueError("Stages per block pattern need a pattern")
                # () keeps a block float, its targets recorded in kept_float
                stages = {p: _checked_stages(s) if s else () for p, s in stages.items()}
            else:
                stages = _checked_stages(stages)
        if refiner is not None and input_source != "sequential":
            raise ValueError("A refiner requires input_source=sequential")
        self.stages = stages
        self.refiner = refiner
        self.target_paths = tuple(target_paths) if target_paths is not None else None
        self.config = config
        self.input_source = input_source
        self.forward_device = torch.device(forward_device)
        self.estimation_device = torch.device(estimation_device)
        self.checkpoint_dir = (
            Path(checkpoint_dir) if checkpoint_dir is not None else None
        )
        self.run_id = run_id
        self.inference_model = inference_model

    @torch.no_grad()
    def forward(self, model: nn.Module, batches: list[Any]) -> list[Any]:
        """Run batches on the forward device and return detached CPU outputs."""
        outputs = self._forward(model, batches)
        model.cpu()
        return outputs

    @torch.no_grad()
    def _forward(self, model: nn.Module, batches: list[Any]) -> list[Any]:
        # Like forward(), but leaves the model on the forward device.
        model.to(self.forward_device).eval()
        return [
            move_batch(call_batch(model, move_batch(batch, self.forward_device)), "cpu")
            for batch in batches
        ]

    def _checkpoint(
        self, name: str, model: nn.Module, student: list[Any], reference: list[Any]
    ) -> tuple[Path | None, str]:
        if self.checkpoint_dir is None:
            return None, ""
        digest = hashlib.sha256()
        _fingerprint(
            {
                "schema": 3,
                **(
                    {"target_paths": self.target_paths}
                    if self.target_paths is not None
                    else {}
                ),
                **(
                    {"stages": for_block(self.stages, name, "stages")}
                    if self.stages is not None
                    else {}
                ),
                **(
                    {"refiner": _refiner_fingerprint(self.refiner, name)}
                    if self.refiner is not None
                    else {}
                ),
                "run_id": self.run_id,
                "name": name,
                "recipe": self.config.model_dump_json(),
                "input_source": self.input_source,
                "forward_device": _device_kind(self.forward_device),
                "estimation_device": _device_kind(self.estimation_device),
                "torch": torch.__version__,
                "neuropress": _package_version(),
                "model": model.state_dict(),
                "student": student,
                "reference": reference,
            },
            digest,
        )
        # One slot per fingerprint: a run with another recipe, run_id or input
        # stream computes into its own slot instead of colliding with this one.
        fingerprint = digest.hexdigest()
        block = hashlib.sha256(name.encode()).hexdigest()[:20]
        return self.checkpoint_dir / block / fingerprint[:20], fingerprint

    def _later_stages_pair(
        self, model: nn.Module, stages: tuple[tuple[str, ...] | None, ...]
    ) -> bool:
        """Whether the recipe would request paired statistics after stage one.

        Selection only filters targets, so one probe over the union of the
        later stages answers for all of them. It uses a separately built
        estimator, so the ones that run the stages are prepared exactly as
        often as in an unprobed run. The probed targets are still float here,
        as they will be when their stage runs.
        """
        later = {path for stage in stages[1:] if stage is not None for path in stage}
        if not later:
            return False
        estimator = self.config.build().param_estimator
        with estimator.select_targets(later):
            estimator.prepare(model)
            registry = StatisticsRegistry()
            registry.register_requests(estimator.declare_statistics())
            return registry.requires_pairing()

    def _outside_stages(
        self, model: nn.Module, explicit: tuple[tuple[str, ...], ...]
    ) -> dict[str, str]:
        """Estimator targets of *model* that no *explicit* stage covers.

        They are not quantized; recorded in ``kept_float`` like every other
        target left float, rather than dropped without a word.
        """
        estimator = self.config.build().param_estimator
        estimator.prepare(model)
        targets = _estimator_targets(estimator)
        if targets is None:
            LOGGER.warning(
                "%s cannot list its targets: targets in no explicit stage stay "
                "float without being recorded in kept_float",
                type(estimator).__name__,
            )
            return {}
        # Stages select by exact name (select_targets), so each stage path
        # must be a target (or a tied alias of one), not a parent module.
        aliases = _estimator_aliases(estimator)
        covered = {path for stage in explicit for path in stage}
        # A stage selects by exact name, so a target's tied aliases must be in
        # its stage: alone, an alias collects nothing (the forward calls the
        # target); left out, it stays float and the tie breaks.
        stage_of = {path: i for i, stage in enumerate(explicit) for path in stage}
        split = {
            alias: target
            for alias, target in sorted(aliases.items())
            if (alias in stage_of or target in stage_of)
            and stage_of.get(alias) != stage_of.get(target)
        }
        if split:
            raise ValueError(
                f"tied paths in different stages, or one in none: {split}; put "
                "each alias in the stage of the target it shares a weight with"
            )
        unknown = covered - set(targets) - set(aliases)
        if unknown:
            raise ValueError(
                f"stage paths that are not estimator targets: {sorted(unknown)}; "
                "stages list the target modules themselves (mlp.down_proj, "
                "not mlp), as paths of the block"
            )
        # With their aliases, as an estimator records a kept-float target.
        outside = {
            path: "in no explicit stage"
            for path in [*targets, *(a for a, t in aliases.items() if t in targets)]
            if path not in covered
        }
        if outside:
            LOGGER.warning(
                "%d estimator targets are in no explicit stage and stay float: %s",
                len(outside),
                sorted(outside),
            )
        return outside

    def _inference_view(self, model: nn.Module) -> nn.Module:
        """Return the module that statistics and the student forward observe."""
        if self.inference_model is None:
            return model
        # Build the view from a host block, so that a copying view never holds
        # two copies of the block on the forward device at once.
        model.cpu()
        return self.inference_model(model)

    def run_block(
        self,
        name: str,
        model: nn.Module,
        student_data: Iterable,
        reference_data: Iterable,
    ) -> BlockCalibrationResult:
        """Calibrate and adapt a fresh float block; return both propagated streams.

        Batches must be aligned, nonempty, and accepted by the block's forward.
        Statistics use the forward device; estimation and packing use the
        estimation device. Checkpoints validate the recipe, inputs and float
        weights before loading, and commit metadata only after saving all state.
        """
        student = [move_batch(batch, "cpu") for batch in student_data]
        reference = [move_batch(batch, "cpu") for batch in reference_data]
        if not student or len(student) != len(reference):
            raise ValueError(
                "Nonempty, aligned student and reference batches are required"
            )
        path, fingerprint = self._checkpoint(name, model, student, reference)
        if path is not None and (path / "complete.json").exists():
            metadata = json.loads((path / "complete.json").read_text())
            if metadata["fingerprint"] != fingerprint:
                # Only a truncated-fingerprint collision lands here.
                raise ValueError(
                    f"Checkpoint mismatch for block {name}; use a fresh checkpoint directory"
                )
            model.cpu()
            load_quantized_model(
                model, path / "model.safetensors", kernel_lowering=None
            )
            model.eval()
            streams = torch.load(path / "streams.pt", weights_only=True)
            return BlockCalibrationResult(
                name,
                model,
                streams["reference"],
                streams["student"],
                metadata["kept_float"],
                True,
                QuantizationSchedule(
                    tuple(tuple(stage) for stage in metadata["schedule"])
                )
                if metadata.get("schedule") is not None
                else None,
            )

        # The block stays on the forward device from the reference forward to
        # the student forward: every phase in between needs it there, or on the
        # estimation device, where QuantizationPipeline.run moves it itself. It
        # returns to the host only where a copy is taken from it, and on
        # failure the finally clause brings back everything placed on a device.
        source = reference if self.input_source == "float" else student
        explicit = (
            for_block(self.stages, name, "stages") if self.stages is not None else None
        )
        schedule = None
        teacher = None
        observed = None
        plan = QuantizationPlan()

        def place_teacher() -> nn.Module:
            assert teacher is not None
            return teacher.to(self.forward_device).eval()

        def place_teacher_view() -> nn.Module:
            # The refiner fits the inference view (``observed``), so its
            # reference forward runs through the same view of the float block.
            if teacher is None:
                raise ValueError(
                    f"the refiner asked for the float block of {name!r}, but its "
                    "needs_teacher returned False for it"
                )
            return self._inference_view(teacher).to(self.forward_device).eval()

        try:
            reference_outputs = self._forward(model, reference)
            # Without target_paths the whole block is one stage that selects
            # every estimator target, exactly like a whole-model pipeline run.
            stages: tuple[tuple[str, ...] | None, ...] = (None,)
            if explicit == ():
                stages = ()  # a block mapped to no stages stays float
            elif explicit is not None:
                schedule = QuantizationSchedule(explicit)
                stages = schedule.stages
            elif self.target_paths is not None:
                # Batches are compared on the host and only the traced ones
                # cross to the forward device.
                schedule = QuantizationSchedule.trace(
                    model, source, self.target_paths, device=self.forward_device
                )
                stages = schedule.stages
            # The first stage collects before any adaptation, so the observed
            # block is its own float teacher. Later stages see adapted weights
            # and need a frozen copy, taken now (before stage one adapts
            # anything) but only if one of them will pair; it is copied in host
            # memory and reaches the forward device only for stages that pair.
            # A refiner compares with the float block at every stage; a block
            # that runs no stages gives it nothing to refine.
            refining = self.refiner is not None and bool(stages)
            needs_teacher = getattr(self.refiner, "needs_teacher", None)
            refiner_teacher = refining and (
                not callable(needs_teacher) or bool(needs_teacher(name))
            )
            if refiner_teacher or self._later_stages_pair(model, stages):
                model.cpu()
                teacher = copy.deepcopy(model)
            if explicit is not None:
                plan.kept_float.update(self._outside_stages(model, explicit))
            if refining:
                _refiner_hook(self.refiner, "start", name)
            for index, stage in enumerate(stages):
                observed = self._inference_view(model)
                observed.to(self.forward_device).eval()
                pipeline = QuantizationPipeline(self.config.build())
                pipeline.run(
                    model,
                    (move_batch(batch, self.forward_device) for batch in source),
                    reference_data=(
                        move_batch(batch, self.forward_device) for batch in reference
                    ),
                    reference_model=place_teacher if index else None,
                    # One block's teacher outputs fit next to the block, and
                    # parking them on the host would cost two transfers each.
                    reference_device=None,
                    estimation_device=self.estimation_device,
                    collection_model=observed,
                    target_paths=set(stage) if stage is not None else None,
                    refine_plan=(
                        partial(
                            # the view: the raw block may hold packed weights
                            # from earlier stages that only the view forwards
                            self.refiner.refine,
                            observed,
                            batches=source,
                            teacher=place_teacher_view,
                            device=self.forward_device,
                            name=name,
                        )
                        if self.refiner is not None
                        else None
                    ),
                )
                plan.kept_float.update(pipeline.last_plan.kept_float)
                # A separate inference view is rebuilt for the next stage, so
                # dropping it frees its device memory without a transfer.
                observed = None
                if teacher is not None:
                    teacher.cpu()
            if refining:
                _refiner_hook(self.refiner, "finish", name)
            observed = self._inference_view(model)
            student_outputs = self._forward(observed, student)
            observed = None
        finally:
            for module in (observed, teacher, model):
                if module is not None:
                    module.cpu()
        result = BlockCalibrationResult(
            name,
            model,
            reference_outputs,
            student_outputs,
            dict(plan.kept_float),
            schedule=schedule,
        )
        if path is not None:
            path.mkdir(parents=True, exist_ok=True)
            save_quantized_model(
                model, path / "model.safetensors", self.config.model_dump_json()
            )
            torch.save(
                {"reference": reference_outputs, "student": student_outputs},
                path / "streams.pt",
            )
            temporary = path / "complete.json.tmp"
            temporary.write_text(
                json.dumps(
                    {
                        "fingerprint": fingerprint,
                        "kept_float": result.kept_float,
                        "schedule": schedule.stages if schedule else None,
                    }
                )
            )
            temporary.replace(path / "complete.json")
        return result

    def run(
        self,
        blocks: Iterable[tuple[str, nn.Module]],
        calibration_data: Iterable,
        *,
        propagate: Callable[[Any, Any], Any] | None = None,
    ) -> Iterator[BlockCalibrationResult]:
        """Yield adapted blocks while advancing aligned float/student activations.

        Blocks may be loaded lazily. ``propagate(previous_batch, output)`` forms
        the next block's batch; the default uses the output directly, so a dict
        output is passed to the next block as keyword arguments. Outputs are
        plain CPU tensor trees (see :func:`move_batch`): a ``ModelOutput`` is
        a ``dict`` here, fresh or resumed, so ``propagate`` should read
        ``output["last_hidden_state"]`` rather than the attribute. Retain only
        the results needed by the caller to preserve bounded memory.
        """
        reference = [move_batch(batch, "cpu") for batch in calibration_data]
        student = reference
        seen = set()
        # Two records, because run_block moves each block to the forward
        # device and back, which gives every parameter fresh storage: identity
        # catches a Parameter object reused by a later block, and the storage
        # snapshot catches distinct Parameters viewing the same memory (those
        # keep the original storage alive, so its weakref stays valid).
        # Keyed by id with a liveness check: Tensor.__eq__ is elementwise, so
        # set membership cannot compare Parameters by identity.
        visited: dict[int, weakref.ref] = {}
        parameters = {}
        for name, block in blocks:
            if name in seen:
                raise ValueError(f"Duplicate block name: {name}")
            seen.add(name)
            current_parameters = {}
            current_visited = {}
            for parameter in block.parameters():
                if parameter.numel() == 0:
                    continue
                storage = (
                    str(parameter.device),
                    parameter.untyped_storage().data_ptr(),
                )
                previous = parameters.get(storage)
                reused = visited.get(id(parameter))
                if (reused is not None and reused() is parameter) or (
                    previous is not None and previous() is not None
                ):
                    raise ValueError(
                        "Blocks must not share parameter storage across boundaries"
                    )
                current_parameters[storage] = weakref.ref(parameter.untyped_storage())
                current_visited[id(parameter)] = weakref.ref(parameter)
            parameters.update(current_parameters)
            visited.update(current_visited)
            result = self.run_block(name, block, student, reference)
            student = [
                propagate(batch, output) if propagate else output
                for batch, output in zip(student, result.student_outputs, strict=True)
            ]
            reference = [
                propagate(batch, output) if propagate else output
                for batch, output in zip(
                    reference, result.reference_outputs, strict=True
                )
            ]
            yield result
