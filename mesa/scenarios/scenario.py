"""Base Scenario class."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import sys
import warnings
from collections import defaultdict
from functools import cached_property, partial
from itertools import count
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from mesa.utils import RNGLike, SeedLike, normalize_integer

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
    if isinstance(value, (list, tuple)):
        return [_to_json_native(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _get_own_annotations(cls: type) -> dict[str, Any]:
    """Return the type hints in the body of cls, without those of its parents."""
    if sys.version_info >= (3, 14):
        import annotationlib  # noqa: PLC0415

        # A name in a type hint may not exist, for example with TYPE_CHECKING
        return annotationlib.get_annotations(
            cls, format=annotationlib.Format.FORWARDREF
        )
    return dict(vars(cls).get("__annotations__", {}))


class _Factory:
    """Stands for a default that is made by a function, in a signature."""

    def __repr__(self):
        """Look the same as in the signature of a dataclass."""
        return "<factory>"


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

    A subclass is a dataclass, so the rules for its parameters are those of a dataclass:

    - A class-level attribute with a type hint is a parameter, and its value is the
      default. Without a default, a value has to be given.
    - An attribute without a type hint isn't a parameter, which gives a warning.
      Mark a constant as ``ClassVar``, for example ``max_speed: ClassVar[int] = 5``.
    - Use ``dataclasses.field(default_factory=list)`` for a default that can be
      changed, such as a list, so that scenarios don't share it.
    - ``__post_init__`` is called at the end of initialisation, to check values. The
      scenario is already frozen then, as in a frozen dataclass, so it can't set them.
      Use a ``property`` for a value that follows from the parameters.
    - Replications share the values of their parent. So don't change a list in place,
      because it then changes for all of them.
    - Any other parameter raises an error.

    The names ``rng``, ``scenario_id``, ``replication_id`` and ``seed_sequence`` are used
    by Mesa, so a subclass can't use them. The same holds for ``seed``, because it would
    not seed anything. Give the seed when you create a scenario, as ``rng=42``.

    There are three differences. You don't add the ``@dataclass`` decorator, all
    parameters are keyword-only, and a subclass can change an inherited default without
    repeating the type hint. The type hints of a parent that isn't a ``Scenario`` count
    too, but that parent can't be a dataclass itself, because it has its own ``__init__``.

    ``Scenario`` itself, and a subclass without parameters, accept any parameter.

    Attributes:
        scenario_id: A unique identifier for this scenario, auto-generated starting from 0
        experiment_id: Identifies the design point (e.g., row in a QMC sample matrix)
        replication_id: Identifies the stochastic replication within a design point
        rng: Random number generator seed value

    Notes:
        All parameters are accessible via attribute access (scenario.param).
        Scenario instances are frozen after initialisation; parameters cannot be modified.
        To create replications with derived seeds, use spawn_replications().
        To change a parameter and keep the seed, use replace().
    """

    _ids: ClassVar[defaultdict] = defaultdict(partial(count, 0))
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
        """Make each subclass a dataclass."""
        super().__init_subclass__()
        cls._declare_inherited_parameters()
        has_docstring = bool(cls.__doc__)
        replace = cls.__replace__  # dataclass makes another one, which loses the seed
        # Scenario keeps its own __init__, so this only collects the fields
        dataclasses.dataclass(cls, init=False, repr=False, eq=False, kw_only=True)
        cls.__replace__ = replace
        cls._check_reserved_names()
        cls._warn_for_ignored_attributes()
        cls._set_signature()
        if not has_docstring:
            # Before Python 3.15, dataclass makes one with the signature of the parent
            cls.__doc__ = f"{cls.__name__}{cls.__signature__}"

    def __new__(cls, *args, **kwargs):
        """Explain what is wrong if the ``__init__`` of a dataclass is in the way."""
        owner = next(base for base in cls.__mro__ if "__init__" in vars(base))
        params = vars(owner).get("__dataclass_params__")
        if params is not None and params.init:
            raise TypeError(
                f"{owner.__name__} has the @dataclass decorator, which replaces the "
                f"__init__ of Scenario. Remove the decorator, because every subclass "
                f"of Scenario already is a dataclass."
            )
        return super().__new__(cls)

    @classmethod
    def _check_reserved_names(cls):
        """Raise an error for a name that Mesa uses, or that looks like the seed."""
        used = {name for name in Scenario.__slots__ if not name.startswith("_")}
        for name in (*cls.__dataclass_fields__, *vars(cls)):
            if name in ("rng", "seed"):
                raise TypeError(
                    f"{cls.__name__} can't have an attribute '{name}', because it would "
                    f"not seed the model. Give the seed when you create a scenario, "
                    f"for example {cls.__name__}(rng=42)."
                )
            if name in used:
                raise TypeError(
                    f"{cls.__name__} can't have an attribute '{name}', because Mesa "
                    f"uses that name."
                )

    @classmethod
    def _declare_inherited_parameters(cls):
        """Add the type hints that a dataclass needs, but doesn't look for itself.

        A dataclass only uses the type hints in its own body, and the fields of parents
        that are dataclasses. So it would ignore a new default without a type hint, and
        the type hints of a parent that isn't a dataclass.
        """
        hints, defaults = {}, {}
        for base in reversed(cls.__mro__[1:]):
            if dataclasses.is_dataclass(base):
                parameters = {f.name for f in dataclasses.fields(base)}
                for name, field in base.__dataclass_fields__.items():
                    hints[name] = field.type if name in parameters else ClassVar
                    defaults[name] = field.default
            elif base is not Scenario:
                for name, hint in _get_own_annotations(base).items():
                    hints[name] = hint
                    defaults.pop(name, None)

        annotations = _get_own_annotations(cls)
        missing = {}
        for name, hint in hints.items():
            value = getattr(cls, name, dataclasses.MISSING)
            if name in annotations or (name in defaults and value is defaults[name]):
                continue
            missing[name] = hint
            if value is not dataclasses.MISSING:
                setattr(cls, name, value)
        if missing:
            cls.__annotations__ = {**missing, **annotations}

    @classmethod
    def _warn_for_ignored_attributes(cls):
        """Warn for attributes that look like a parameter, but aren't one."""
        known = cls.__dataclass_fields__  # also has those marked as ClassVar
        for name, value in vars(cls).items():
            if (
                name in known
                or name.startswith("_")
                or hasattr(type(value), "__get__")  # such as a method or a property
                or isinstance(value, type)
            ):
                continue
            warnings.warn(
                f"{cls.__name__}.{name} has no type hint, so it isn't a parameter and "
                f"it isn't saved. Use `{name}: {type(value).__name__} = ...` to make it "
                f"a parameter, or `{name}: ClassVar = ...` if it is a constant.",
                UserWarning,
                stacklevel=3,
            )

    @classmethod
    def _set_signature(cls):
        """Show the parameters of the class in its signature, for example in ``help``.

        Python would otherwise show ``(*args, **kwargs)``, because of ``__new__``.
        """
        options = {}
        if sys.version_info >= (3, 14):
            import annotationlib  # noqa: PLC0415

            # A name in a type hint may not exist yet, such as the class itself
            options["annotation_format"] = annotationlib.Format.FORWARDREF
        # As a bound method, so without self
        signature = inspect.signature(cls.__init__.__get__(cls), **options)
        parameters = list(signature.parameters.values())
        fields = cls._get_fields()
        if fields and cls.__init__ is Scenario.__init__:
            parameters.pop()  # **kwargs, which stands for these fields
            for f in fields:
                if not f.init:
                    continue
                default = f.default
                if f.default_factory is not dataclasses.MISSING:
                    default = _Factory()
                elif default is dataclasses.MISSING:
                    default = inspect.Parameter.empty
                parameters.append(
                    inspect.Parameter(
                        f.name,
                        inspect.Parameter.KEYWORD_ONLY,
                        default=default,
                        annotation=f.type,
                    )
                )
        cls.__signature__ = signature.replace(parameters=parameters)

    @classmethod
    def _reset_counter(cls):
        """Reset the scenario counter for this class."""
        cls._ids[cls] = count(0)

    def __init__(
        self,
        *,
        rng: RNGLike | SeedLike | None = None,
        scenario_id: int | np.integer | None = None,
        replication_id: int | np.integer = PARENT_REPLICATION_ID,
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

        Raises:
            TypeError: If scenario_id or replication_id is not an integer, or is a boolean.
            TypeError: If a subclass doesn't have one of the parameters, or if a
                parameter without a default is missing.
            TypeError: If seed is given instead of rng.
        """
        # NumPy integers, e.g. from np.arange, can't be written as JSON
        if scenario_id is not None:
            scenario_id = normalize_integer(scenario_id, "scenario_id")
        replication_id = normalize_integer(replication_id, "replication_id")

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

        self.__dict__.update(self._fill_parameters(kwargs))
        self._frozen = True
        if hasattr(self, "__post_init__"):
            self.__post_init__()

    @classmethod
    def _get_fields(cls) -> tuple[dataclasses.Field, ...]:
        """Return the declared parameters, which are none for a plain Scenario."""
        return dataclasses.fields(cls) if dataclasses.is_dataclass(cls) else ()

    def _fill_parameters(self, given: dict[str, Any]) -> dict[str, Any]:
        """Check the parameters that were given and add the defaults of the others."""
        name = type(self).__name__
        if "seed" in given:
            raise TypeError(
                f"{name} has no parameter 'seed'. Use rng, for example {name}(rng=42)."
            )
        fields = self._get_fields()
        if not fields:
            return given

        accepted = [f.name for f in fields if f.init]
        if unknown := [key for key in given if key not in accepted]:
            raise TypeError(
                f"{name} has no parameter {', '.join(map(repr, unknown))}. "
                f"Its parameters are {', '.join(map(repr, accepted))}."
            )

        parameters, missing = {}, []
        for f in fields:
            if f.name in given:
                parameters[f.name] = given[f.name]
            elif f.name in self.__dict__:  # a copy or a loaded scenario has it already
                parameters[f.name] = self.__dict__[f.name]
            elif f.default is not dataclasses.MISSING:
                parameters[f.name] = f.default
            elif f.default_factory is not dataclasses.MISSING:
                parameters[f.name] = f.default_factory()
            elif f.init:
                missing.append(f.name)
        if missing:
            raise TypeError(
                f"{name} needs a value for {', '.join(map(repr, missing))}."
            )
        return parameters

    @classmethod
    def _create_from(cls, parameters: dict[str, Any], **kwargs) -> Scenario:
        """Create a scenario with the parameters of another one.

        These can have names that ``__init__`` doesn't accept, for example a parameter
        that the class only had when the scenario was saved. Those are kept.
        """
        fields = cls._get_fields()
        accepted = {f.name for f in fields if f.init} if fields else set(parameters)
        # A scenario that was saved earlier can have a seed, which did nothing
        accepted.discard("seed")
        scenario = cls.__new__(cls)
        # Before __init__, so that it doesn't make new values for those it can't accept
        scenario.__dict__.update(parameters)
        scenario.__init__(
            **{k: v for k, v in parameters.items() if k in accepted}, **kwargs
        )
        return scenario

    def _check_loaded(self):
        """Check a loaded scenario before it runs again, and fill in new defaults.

        Loading doesn't check anything, and the class can have changed since the
        scenario was saved.
        """
        accepted = {f.name for f in self._get_fields() if f.init}
        given = {k: v for k, v in self.__dict__.items() if k in accepted}
        try:
            for name, value in self._fill_parameters(given).items():
                self.__dict__.setdefault(name, value)
            if hasattr(self, "__post_init__"):
                self.__post_init__()
        except Exception as e:
            e.add_note(
                f"This is about the saved scenario {self.scenario_id}, replication "
                f"{self.replication_id}. {type(self).__name__} may have changed since."
            )
            raise

    def _get_parameters(self) -> dict[str, Any]:
        """Return the parameters, without the values of a ``cached_property``.

        Python stores those in ``__dict__`` as well, once they have been used.
        """
        return {
            name: value
            for name, value in self.__dict__.items()
            if not isinstance(getattr(type(self), name, None), cached_property)
        }

    def __repr__(self) -> str:
        """Return the class, the ids and the parameters, much like a dataclass."""
        ids = {
            "scenario_id": self.scenario_id,
            "replication_id": self.replication_id,
        }
        values = {**ids, **self._get_parameters()}
        values = ", ".join(f"{k}={v!r}" for k, v in values.items())
        return f"{type(self).__name__}({values})"

    def __setattr__(self, name: str, value: object) -> None:
        """Prevent any modification after initialisation."""
        if getattr(self, "_frozen", False):
            raise TypeError(
                f"Scenario is frozen; cannot set '{name}'. Create a new Scenario "
                "instance instead, or use a property for a value that follows from "
                "the parameters."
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
        return iter(self._get_parameters().items())

    def __contains__(self, name: str) -> bool:
        """Check if the scenario has a parameter with this name (excluding rng)."""
        return name in self._get_parameters()

    def __len__(self):
        """Return number of user defined parameters (excluding rng)."""
        return len(self._get_parameters())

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
            "parameters": self._get_parameters(),
            "rng": rng,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        """Rebuild a scenario from the dict that ``to_dict`` returns.

        The saved parameters are a record of what ran, so they are restored as they are,
        like a pickled scenario. They are not checked against the current class, and
        ``__post_init__`` isn't called.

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

        scenario = cls.__new__(cls)
        scenario.__setstate__(
            (
                data["parameters"],
                data["scenario_id"],
                data["replication_id"],
                seed_sequence.entropy,
                seed_sequence.spawn_key,
                rng["generator_class"],
                data["replications_spawned"],
                seed_sequence.n_children_spawned,
                np.random.Generator(bit_generator),
            )
        )
        return scenario

    def replace(self, *, scenario_id: int | None = None, **changes: Any) -> Scenario:
        """Return a new scenario with the same seed and some other parameters.

        For example, to compare two values with the same random numbers::

            scenario = MyScenario(rng=42, density=0.8)
            dense = scenario.replace(density=0.9)

        The new scenario keeps the ``replication_id``, and its replications get the
        same seeds as those of this scenario. ``copy.replace`` does the same, but
        ``dataclasses.replace`` gives a new random seed.

        To change a parameter in several replications, call this on the scenario they
        come from, and then use ``spawn_replications``. If you call it on each
        replication, give them all the same ``scenario_id``. They would otherwise each
        get another one, and no longer belong together in the results.

        Args:
            scenario_id: the id of the new scenario. By default the next automatic one.
                These count from 0, as in ``from_dataframe``, so give an id to run
                the new scenario together with scenarios from a dataframe.
            changes: new values for parameters, by name.

        Raises:
            TypeError: for ``rng`` and ``replication_id``, which stay the same.
            TypeError: if the class has parameters, and one of the names isn't one of
                them. A scenario of a class without parameters accepts any name.
        """
        for name in ("rng", "replication_id"):
            if name in changes:
                raise TypeError(
                    f"replace keeps the {name}. To change it, create a new scenario."
                )
        self._fill_parameters(changes)  # raises for a name that it doesn't accept
        bit_generator = self.rng.bit_generator
        seed = self.seed_sequence.state
        seed["n_children_spawned"] -= self._replications_spawned
        rng = type(bit_generator)(np.random.SeedSequence(**seed))
        rng.state = bit_generator.state
        return self._create_from(
            self._get_parameters() | changes,
            rng=rng,
            scenario_id=scenario_id,
            replication_id=self.replication_id,
        )

    __replace__ = replace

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
            self._create_from(
                self._get_parameters(),
                rng=np.random.Generator(bit_generator(seed)),
                scenario_id=self.scenario_id,
                replication_id=i,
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
               of each scenario (common random numbers). The runs only get the
               same numbers until one of them draws more or fewer than the other.
               With None, each scenario gets fresh entropy.
           replications: the number of replications to create for each scenario

        Returns:
           a list of scenario instances

        Raises:
            ValueError: if a Series has no name or column names are duplicated.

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

        duplicated = experiments.columns[experiments.columns.duplicated()]
        if not duplicated.empty:
            raise ValueError(
                f"Duplicate column/parameter names: {duplicated.unique().tolist()}"
            )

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
               so with a fixed seed or generator every design point starts from an
               independent copy of the same random stream, and so does replication k
               of each scenario (common random numbers). The runs only get the
               same numbers until one of them draws more or fewer than the other.
               With None, each scenario gets fresh entropy.
           replications: the number of replications to create for each scenario

        Returns:
           a list of scenario instances

        Raises:
            ValueError: if the array shape does not match parameter_names, or
                parameter_names contains duplicates.

        Notes:
            Scenario ids are handed out as in from_dataframe: each row's
            scenario_id is its position, counting from 0 in every call.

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


Scenario._set_signature()  # __init_subclass__ only does this for subclasses
