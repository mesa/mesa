"""Base Scenario class."""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Iterable, Mapping
from functools import partial
from itertools import count, product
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
                if hasattr(base, key) and not key.startswith("_"):
                    defaults[key] = getattr(base, key)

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
                numpy.random.default_rng(). scenario.rng is always a Generator after
                initialisation. The initial seed sequence is stored in scenario.seed_sequence
                and used by spawn_replications() to derive child seeds.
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

        We use SeedSequence.generate_state to create deterministically a seed value for a stdlib seed

        """
        return int(self.seed_sequence.generate_state(1, dtype=np.uint32)[0])

    def __iter__(self):
        """Iterate over (key, value) pairs of the user specified parameters (excluding rng)."""
        return iter(self.__dict__.items())

    def __len__(self):
        """Return number of user defined parameters (excluding rng)."""
        return len(self.__dict__)

    def to_dict(self) -> dict[str, Any]:
        """Return dict representation of the scenario.

        Seed_sequence_entropy and seed_sequence_spawn_key together can be used to reconstruct the SeedSequence.

        """
        return {
            **self.__dict__,
            "scenario_id": self.scenario_id,
            "replication_id": self.replication_id,
            "seed_sequence_entropy": self.seed_sequence.entropy,
            "seed_sequence_spawn_key": tuple(self.seed_sequence.spawn_key),
            "generator_class": self._generator_class,
        }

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
               so with a fixed seed (e.g. an int) every design point starts from the
               same random stream, and so does replication k of each scenario
               (common random numbers). With None, each scenario gets fresh entropy.
               A Generator is shared as one object by all scenarios.
           replications: the number of replications to create for each scenario

        Returns:
           a list of scenario instances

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
    def from_product(
        cls,
        parameters: Mapping[str, Iterable[Any]],
        *,
        rng: SeedLike | None = None,
        replications: int | None = None,
    ) -> list[Scenario]:
        """Turn a mapping of parameter iterables into a list of scenarios.

        Args:
           parameters: Mapping of parameter names to iterables of values.
           rng: Seed for the random number generator. Accepts any value accepted by
               numpy.random.default_rng(). Passed to every scenario in the same way
               as ``from_dataframe``.
           replications: the number of replications to create for each scenario

        Returns:
           a list of scenario instances
        """
        if not isinstance(parameters, Mapping):
            raise TypeError(
                "parameters must be a mapping of parameter names to iterables"
            )
        if not parameters:
            return []

        names = list(parameters.keys())
        value_lists: list[list[Any]] = []
        for name, values in parameters.items():
            if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
                raise TypeError(
                    f"Parameter '{name}' must be an iterable of values, not {type(values).__name__}."
                )
            value_lists.append(list(values))

        scenarios = []
        for i, combo in enumerate(product(*value_lists)):
            scenario = cls(
                rng=rng, scenario_id=i, **dict(zip(names, combo, strict=True))
            )
            if replications is None:
                scenarios.append(scenario)
            else:
                scenarios.extend(scenario.spawn_replications(replications))

        return scenarios

    @classmethod
    def from_product(
        cls,
        parameters: Mapping[str, Iterable[Any]],
        *,
        rng: SeedLike | None = None,
        replications: int | None = None,
    ) -> list[Scenario]:
        """Turn a mapping of parameter iterables into a list of scenarios.

        Args:
           parameters: Mapping of parameter names to iterables of values.
           rng: Seed for the random number generator. Accepts any value accepted by
               numpy.random.default_rng(). Passed to every scenario in the same way
               as ``from_dataframe``.
           replications: the number of replications to create for each scenario

        Returns:
           a list of scenario instances
        """
        if not isinstance(parameters, Mapping):
            raise TypeError(
                "parameters must be a mapping of parameter names to iterables"
            )
        if not parameters:
            return []

        names = list(parameters.keys())
        value_lists: list[list[Any]] = []
        for name, values in parameters.items():
            if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
                raise TypeError(
                    f"Parameter '{name}' must be an iterable of values, not {type(values).__name__}."
                )
            value_lists.append(list(values))

        scenarios = []
        for i, combo in enumerate(product(*value_lists)):
            scenario = cls(
                rng=rng, scenario_id=i, **dict(zip(names, combo, strict=True))
            )
            if replications is None:
                scenarios.append(scenario)
            else:
                scenarios.extend(scenario.spawn_replications(replications))

        return scenarios

    @classmethod
    def from_ndarray(
        cls,
        experiments: np.ndarray,
        parameter_names: list[str],
        *,
        rng: SeedLike | None = None,
        replications: int | None = None,
    ) -> list[Scenario]:
        """Turn a numpy array into a list of scenarios.

        Args:
           experiments: 2D array containing the parameters for the scenarios, or a 1D array when there is exactly one parameter name.
           parameter_names: the names of the parameters
           rng: Seed for the random number generator. Accepts any value accepted by
               numpy.random.default_rng(). The same value is passed to every scenario,
               so with a fixed seed (e.g. an int) every design point starts from the
               same random stream, and so does replication k of each scenario
               (common random numbers). With None, each scenario gets fresh entropy.
               A Generator is shared as one object by all scenarios.
           replications: the number of replications to create for each scenario

        Returns:
           a list of scenario instances

        """
        if experiments.ndim == 1 and len(parameter_names) == 1:
            experiments = experiments.reshape(-1, 1)
        elif experiments.ndim != 2:
            raise ValueError(
                "experiments must be a 2D array (or a 1D array with a single parameter name)."
            )

        if len(parameter_names) != experiments.shape[1]:
            raise ValueError(
                "The number of parameter names does not match the number of columns in the numpy array."
            )

        return cls.from_dataframe(
            pd.DataFrame(experiments, columns=parameter_names),
            rng=rng,
            replications=replications,
        )
