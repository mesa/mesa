"""Base Scenario class."""

from __future__ import annotations

import copy
import warnings
from collections import defaultdict
from collections.abc import Sequence
from functools import partial
from itertools import count
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from mesa.utils import RNGLike, SeedLike

# Reserved replication_id for a source/parent scenario: one that has not been
# derived from spawn_replications (its rng is the original seed, not a
# spawned child). Kept as an int so RunID only uses ints for unique keys. In turn,
# this makes any Store implementation cleaner as well. See e.g., InMemoryStore.status().
# Safe as a sentinel because spawned replications are always nonnegative, so -1
# never collides with a real replication_id.
PARENT_REPLICATION_ID = -1


def rescale_samples(
    samples: np.ndarray,
    ranges: np.ndarray,
    *,
    inplace: bool = False,
) -> np.ndarray:
    """Rescale samples from the unit interval [0, 1] to parameter ranges.

    Parameters
    ----------
    samples : ndarray (n, d)
        Samples drawn from the unit interval.
    ranges : ndarray (d, 2)
        Parameter ranges given as [[min, max], ...].
    inplace : bool, optional
        If True, the input ``samples`` array is modified in place.
        If False (default), a new array containing the rescaled samples
        is returned.

    Returns:
    -------
    ndarray (n, d)
        Rescaled samples.

    Notes:
    -----
    The rescaling is performed using NumPy broadcasting. If ``inplace=True``,
    the original ``samples`` array is overwritten.
    """
    samples = np.asarray(samples)
    ranges = np.asarray(ranges)

    mins = ranges[:, 0]
    scale = ranges[:, 1] - mins

    if inplace:
        samples *= scale
        samples += mins
        return samples

    return samples * scale + mins


def _to_json_native(value: Any) -> Any:
    """Return a bit generator state with NumPy arrays and scalars as JSON-native types."""
    if isinstance(value, dict):
        return {key: _to_json_native(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class Scenario:
    """A Scenario class for defining model parameters and experiments.

    Supports both simple instantiation and type-hinted subclassing:

        # Simple usage
        scenario = Scenario(rng=42, density=0.8, minority_pc=0.5)

        # Type-hinted subclass (recommended for complex models)
        class MyScenario(Scenario):
            citizen_density: float = 0.7
            cop_vision: int = 7
            movement: bool = True

        scenario = MyScenario(rng=42, cop_vision=10)  # Override defaults

    Attributes:
        scenario_id: A unique identifier for this scenario, auto-generated starting from 0
        experiment_id: Identifies the design point (e.g., row in a QMC sample matrix)
        replication_id: Identifies the stochastic replication within a design point
        rng: Random number generator seed value

    Notes:
        All parameters are accessible via attribute access (scenario.param).
        Class-level attributes in subclasses serve as default values.
        Scenario instances are frozen after initialisation; parameters cannot be modified.
        To create replications with derived seeds, use spawn_replications().
    """

    _ids: ClassVar[defaultdict] = defaultdict(partial(count, 0))
    _scenario_defaults: ClassVar[dict[str, Any]] = {}
    __slots__ = (
        "__dict__",
        "_frozen",
        "_generator_class",
        "_replications_spawned",
        "replication_id",
        "rng",
        "scenario_id",
        "seed_sequence",
    )

    @classmethod
    def __init_subclass__(cls):
        """Called once when a subclass is created."""
        defaults = {}
        for base in reversed(cls.__mro__):
            if base is Scenario or base is object:
                continue
            annotations = getattr(base, "__annotations__", {})
            for key in annotations:
                if hasattr(cls, key) and not key.startswith("_"):
                    defaults[key] = getattr(cls, key)

        cls._scenario_defaults = defaults

    @classmethod
    def _reset_counter(cls):
        """Reset the scenario counter for this class."""
        cls._ids[cls] = count(0)

    def __init__(
        self,
        *,
        rng: RNGLike | SeedLike | None = None,
        scenario_id: int | None = None,
        replication_id: int = PARENT_REPLICATION_ID,
        **kwargs,
    ):
        """Initialize a Scenario.

        Args:
            rng: Seed for the random number generator. Accepts any value accepted by
                numpy.random.default_rng(). A SeedSequence, BitGenerator, or Generator
                is copied so the caller's object is neither shared nor mutated.
                scenario.rng is always a Generator after initialisation. The initial
                seed sequence is stored in scenario.seed_sequence and used by
                spawn_replications() to derive child seeds.
            scenario_id: Index of the design point in the experiment matrix.
            replication_id: Index of the stochastic replication for this design point.
                            defaults to PARENT_REPLICATION_ID (-1). It is advised to use spawn_replications() to create
                            replications for a given scenario, rather than handling this yourself.
            **kwargs: All other scenario parameters (override class-level defaults).
        """
        self._frozen = False
        self._replications_spawned = 0
        self.scenario_id = (
            next(self._ids[type(self)]) if scenario_id is None else scenario_id
        )
        self.replication_id = replication_id
        if isinstance(
            rng, (np.random.SeedSequence, np.random.BitGenerator, np.random.Generator)
        ):
            rng = copy.deepcopy(rng)
        self.rng = np.random.default_rng(rng)
        self.seed_sequence = self.rng.bit_generator.seed_seq
        self._generator_class = self.rng.bit_generator.__class__.__name__

        self.__dict__.update(self._scenario_defaults)
        self.__dict__.update(kwargs)
        self._frozen = True

    def __setattr__(self, name: str, value: object) -> None:
        """Prevent any modification after initialisation."""
        if getattr(self, "_frozen", False):
            raise TypeError(
                f"Scenario is frozen; cannot set '{name}'. "
                "Create a new Scenario instance instead."
            )
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        """Prevent deletion of attributes after initialisation."""
        if getattr(self, "_frozen", False):
            raise TypeError(f"Scenario is frozen; cannot delete '{name}'.")
        super().__delattr__(name)

    def __getstate__(self):
        """Return state for pickling."""
        return (
            self.__dict__.copy(),
            self.scenario_id,
            self.replication_id,
            self.seed_sequence.entropy,
            tuple(self.seed_sequence.spawn_key),
            self._generator_class,
            self._replications_spawned,
            self.seed_sequence.n_children_spawned,
            # Preserve the Generator object itself. Pickle memoization keeps it
            # shared with Model.rng when both attributes refer to the same object.
            self.rng,
        )

    def __setstate__(self, state):
        """Restore state when unpickling."""
        (
            dict_state,
            scenario_id,
            replication_id,
            entropy,
            spawn_key,
            gen_class,
            replications_spawned,
            n_children_spawned,
            rng,
        ) = state
        self._frozen = False
        self._replications_spawned = replications_spawned

        self.scenario_id = scenario_id
        self.replication_id = replication_id
        self.seed_sequence = np.random.SeedSequence(
            entropy, spawn_key=spawn_key, n_children_spawned=n_children_spawned
        )
        self._generator_class = gen_class

        try:
            bg_class = getattr(np.random, gen_class)
        except AttributeError as e:
            # highly unlikely source of trouble but at least it is caught now.
            raise NotImplementedError(
                "only default numpy generators are currently supported"
            ) from e

        if not isinstance(rng, np.random.Generator):
            raise TypeError("serialized scenario rng must be a NumPy Generator")
        if not isinstance(rng.bit_generator, bg_class):
            raise ValueError(
                "serialized scenario rng does not match its bit generator class"
            )
        self.rng = rng
        # Keep replication spawning tied to the restored Generator's SeedSequence.
        self.seed_sequence = rng.bit_generator.seed_seq

        self.__dict__.update(dict_state)

        self._frozen = True

    @property
    def _stdlib_seed(self) -> int:
        """Derive a reproducible stdlib seed from the initial rng state.

        We use SeedSequence.generate_state to create deterministically a seed value for a stdlib seed.
        It takes 128 bits, so that two different seeds don't give the same stdlib stream.

        """
        state = self.seed_sequence.generate_state(4, dtype=np.uint32)
        return int.from_bytes(state.tobytes(), "little")

    def __iter__(self):
        """Iterate over (key, value) pairs of the user specified parameters (excluding rng)."""
        return iter(self.__dict__.items())

    def __len__(self):
        """Return number of user defined parameters (excluding rng)."""
        return len(self.__dict__)

    def to_dict(self) -> dict[str, Any]:
        """Return a dict representation of the scenario, as stored in a manifest.

        The user's parameters are kept apart from Mesa's own information, so a
        parameter can have any name. A scenario rebuilt with ``from_dict``
        behaves exactly like this one: it gives the same random stream and
        spawns the same further replications.

        For example, to get just the parameters or rebuild the scenario::

            scenario = Scenario(rng=42, density=0.8)
            parameters = dict(scenario)  # {'density': 0.8}
            data = scenario.to_dict()
            restored = Scenario.from_dict(data)

        The random number generator is described by the state of its seed
        sequence and its bit generator class. If numbers were already drawn from the generator, for
        example before it was passed to the scenario, its current state is
        added as well, so the stream continues from the same position. A fresh
        generator is fully described by its seed sequence, so its state is
        left out.

        Returns:
            A dict with ``scenario_id``, ``replication_id``,
            ``replications_spawned``, ``parameters`` and ``rng``. Mesa's own
            values are JSON-native. The values in ``parameters`` are returned
            unchanged and may need conversion before you can serialize the
            dict to JSON.
        """
        rng = {
            "generator_class": self._generator_class,
            # entropy, spawn_key, pool_size and n_children_spawned
            "seed_sequence": _to_json_native(self.seed_sequence.state),
        }
        bit_generator = self.rng.bit_generator
        state = _to_json_native(bit_generator.state)
        fresh_state = _to_json_native(type(bit_generator)(self.seed_sequence).state)
        if state != fresh_state:
            rng["generator_state"] = state

        return {
            "scenario_id": self.scenario_id,
            "replication_id": self.replication_id,
            "replications_spawned": self._replications_spawned,
            "parameters": dict(self.__dict__),
            "rng": rng,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        """Rebuild a scenario from the dict that ``to_dict`` returns.

        Args:
            data: a dict as returned by ``to_dict``.

        Returns:
            A scenario that behaves exactly like the one ``data`` came from.

        Raises:
            NotImplementedError: if the bit generator class isn't one of NumPy's.
        """
        rng = data["rng"]
        seed_sequence = np.random.SeedSequence(**rng["seed_sequence"])
        try:
            bit_generator_class = getattr(np.random, rng["generator_class"])
        except AttributeError as e:
            # mirrors Scenario.__setstate__
            raise NotImplementedError(
                "only default numpy generators are currently supported"
            ) from e
        bit_generator = bit_generator_class(seed_sequence)
        if "generator_state" in rng:
            bit_generator.state = rng["generator_state"]

        scenario = cls(
            # a Generator is passed through as it is, so the bit generator
            # class is kept rather than replaced by PCG64
            rng=np.random.Generator(bit_generator),
            scenario_id=data["scenario_id"],
            replication_id=data["replication_id"],
            **data["parameters"],
        )
        object.__setattr__(
            scenario, "_replications_spawned", data["replications_spawned"]
        )
        return scenario

    def spawn_replications(self, n: int) -> list[Scenario]:
        """Spawn n replications of this scenario with deterministically derived seeds.

        Each replication has identical user provided parameters but a unique random number generator and replication_id.
        The parent's bit generator type is preserved in each replication.
        The rng is spawned from the original rng of the base scenario instance. Indexing for replication_id starts
        from 0 and continues across calls on the same instance. This assumes that the instance on which this
        is called has replication_id == PARENT_REPLICATION_ID. If this assumption does not hold, a user warning is issued.

        Args:
            n: Number of replications to create. It is passed to
                :meth:`numpy.random.SeedSequence.spawn`, so it follows the same rules,
                including which values are rejected and with which error.

        Returns:
            A list of n Scenario instances with consecutive replication ids.
        """
        child_seeds = self.seed_sequence.spawn(n)
        bit_generator = type(self.rng.bit_generator)
        if self.replication_id != PARENT_REPLICATION_ID:
            warnings.warn(
                UserWarning(
                    "spawning replications from an already replicated scenario."
                    "Replication ids might be duplicated."
                ),
                stacklevel=2,
            )
        start = self._replications_spawned
        replications = [
            self.__class__(
                rng=np.random.Generator(bit_generator(seed)),
                scenario_id=self.scenario_id,
                replication_id=i,
                **self.__dict__,
            )
            for i, seed in enumerate(child_seeds, start=start)
        ]
        object.__setattr__(self, "_replications_spawned", start + len(replications))
        return replications

    @classmethod
    def from_dataframe(
        cls,
        experiments: pd.DataFrame | pd.Series,
        *,
        rng: SeedLike | None = None,
        replications: int | None = None,
    ) -> list[Scenario]:
        """Turn a dataframe into a list of scenarios.

        Args:
           experiments: Dataframe or named Series containing the parameters for the scenarios.
           rng: Seed for the random number generator. Accepts any value accepted by
               numpy.random.default_rng(). The same value is passed to every scenario,
               so with a fixed seed or generator every design point starts from an
               independent copy of the same random stream, and so does replication k
               of each scenario (common random numbers). With None, each scenario
               gets fresh entropy.
           replications: the number of replications to create for each scenario

        Returns:
           a list of scenario instances

        Notes:
            Each row becomes a scenario whose scenario_id is the row's position,
            counting from 0 in every call. Its replications share that
            scenario_id and get replication ids 0 to replications - 1. Scenarios
            from separate calls therefore share ids, so build a whole design in
            one call before passing it to run_scenarios.

        """
        if isinstance(experiments, pd.Series):
            if experiments.name is None:
                raise ValueError(
                    "A Series passed to from_dataframe must have a name to use as the parameter name."
                )
            experiments = experiments.to_frame()

        scenarios = []

        for i, entry in enumerate(experiments.to_dict(orient="records")):
            scenario = cls(rng=rng, scenario_id=i, **entry)
            if replications is None:
                scenarios.append(scenario)
            else:
                for replication in scenario.spawn_replications(replications):
                    scenarios.append(replication)

        return scenarios

    @classmethod
    def from_ndarray(
        cls,
        experiments: np.ndarray | Sequence[Any],
        parameter_names: list[str],
        *,
        rng: SeedLike | None = None,
        replications: int | None = None,
    ) -> list[Scenario]:
        """Turn a numpy array or array-like sequence into a list of scenarios.

        Args:
           experiments: 2D array or sequence containing the parameters for the scenarios, or a 1D array or sequence when there is exactly one parameter name.
           parameter_names: the names of the parameters
           rng: Seed for the random number generator. Accepts any value accepted by
               numpy.random.default_rng(). The same value is passed to every scenario,
               so with a fixed seed or generator every design point starts from an
               independent copy of the same random stream, and so does replication k
               of each scenario (common random numbers). With None, each scenario
               gets fresh entropy.
           replications: the number of replications to create for each scenario

        Returns:
           a list of scenario instances

        Notes:
            Scenario ids are handed out as in from_dataframe: each row's
            scenario_id is its position, counting from 0 in every call.

        """
        shape_error = "experiments must be a 2D array (or a 1D array with a single parameter name)."
        if isinstance(experiments, np.ndarray):
            if experiments.ndim == 1 and len(parameter_names) == 1:
                experiments = experiments.reshape(-1, 1)
            elif experiments.ndim != 2:
                raise ValueError(shape_error)
            num_columns = experiments.shape[1]
            data = experiments
        elif isinstance(experiments, (list, tuple)):
            if all(isinstance(row, (list, tuple)) for row in experiments):
                rows = [list(row) for row in experiments]
                widths = {len(row) for row in rows}
                if len(widths) > 1:
                    raise ValueError(shape_error)
            elif all(not isinstance(row, (list, tuple)) for row in experiments):
                if len(parameter_names) != 1:
                    raise ValueError(shape_error)
                rows = [[row] for row in experiments]
            else:
                raise ValueError(shape_error)
            num_columns = len(rows[0]) if rows else len(parameter_names)
            data = rows
        else:
            raise ValueError(shape_error)

        if len(parameter_names) != num_columns:
            raise ValueError(
                "The number of parameter names does not match the number of columns in the numpy array."
            )

        return cls.from_dataframe(
            pd.DataFrame(data, columns=parameter_names),
            rng=rng,
            replications=replications,
        )
