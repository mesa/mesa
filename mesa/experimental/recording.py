"""Recording model data over time: a pathfinding prototype, not meant to be merged.

Tables declare what can be observed in a model; recording keeps their history.

- State tables hold the state of the model (one row) or of a set of agents (one
  row per agent). Their columns are attribute names or callables.
- Event tables hold rows added as things happen, each with the model time it
  was added at.
- Field tables hold an array of fixed shape, such as a property layer.
- Recording samples a table on a ``Schedule``, as a recurring event on the
  model's event list at ``Priority.LOW``, after the model's other events at
  that time. So ``model.time`` equals the time a sample is stored under. A
  table recorded with ``manual=True`` is only sampled when the model calls
  ``sample()``.
- Samples are Arrow record batches. A column's type is fixed by its first data
  and can only widen without loss (int to float). Values are restricted to
  numbers, bools, strings and lists of these, so recorded history owns its data
  without deep copies and can always be written to disk.
- Recording knows nothing about runs: labelling and combining runs is left
  to the experiment framework. Sinks such as ``ParquetSink`` stream rows to disk.

Example:
    class Wealth(Model):
        def __init__(self, scenario=WealthScenario):
            super().__init__(scenario=scenario)
            ...
            self.data = ModelData(self)
            self.data.track_agents(self.agents, "wealth", "wealth").record()
            self.data.track_model("stats", "gini").record(Schedule(interval=5))
            self.trades = self.data.events("trades", "giver", "receiver").record()

        def step(self):
            ...
            self.trades.add_row(giver=a.unique_id, receiver=b.unique_id)

    model.run_for(100)
    model.data.to_pandas("wealth")    # columns: unique_id, wealth, time
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from mesa.agentset import AbstractAgentSet
from mesa.experimental.mesa_signals import ModelSignals
from mesa.time.events import Priority, Schedule

__all__ = ["EventTable", "FieldTable", "ModelData", "ParquetSink", "StateTable"]

RESERVED = frozenset({"time"})
_CHUNK_ROWS = 10_000  # buffered rows are converted to Arrow in chunks of this size
_SMALL_SAMPLE = 256  # samples with fewer rows are buffered, larger ones converted now


def _is_list(type_: pa.DataType) -> bool:
    return pa.types.is_list(type_) or pa.types.is_large_list(type_)


def _allowed(type_: pa.DataType) -> bool:
    """Return whether values of this Arrow type can be recorded.

    Scalars (numbers, bools, strings) and lists of scalars, e.g. positions or
    the ids of an agent's partners.
    """
    if _is_list(type_):
        type_ = type_.value_type
    return (
        pa.types.is_integer(type_)
        or pa.types.is_floating(type_)
        or pa.types.is_boolean(type_)
        or pa.types.is_string(type_)
        or pa.types.is_null(type_)
    )


def _unknown(type_: pa.DataType) -> bool:
    """Return whether a type says nothing yet: all values missing, or empty lists."""
    return pa.types.is_null(type_) or (
        _is_list(type_) and pa.types.is_null(type_.value_type)
    )


def _widens(source: pa.DataType, target: pa.DataType) -> bool:
    """Return whether values of type source fit type target without loss."""
    if pa.types.is_integer(source) and pa.types.is_floating(target):
        return True
    if _is_list(source) and _is_list(target):
        return (
            _unknown(source.value_type)
            or source.value_type == target.value_type
            or _widens(source.value_type, target.value_type)
        )
    return False


def _to_array(name: str, values: list) -> pa.Array:
    """Convert a column of values to an Arrow array, inferring its type.

    Raises:
        TypeError: if the values can't be recorded
    """
    try:
        array = pa.array(values)
    except (
        pa.ArrowInvalid,
        pa.ArrowTypeError,
        TypeError,
        ValueError,
        OverflowError,
    ) as e:
        raise TypeError(f"column '{name}': can't record these values ({e})") from e
    if not _allowed(array.type):
        raise TypeError(
            f"column '{name}': can't record values of type {array.type}. Record "
            "numbers, bools, strings, or lists of these."
        )
    return array


def _columns(
    attributes: tuple[str, ...], columns: dict[str, str | Callable]
) -> dict[str, str | Callable]:
    """Merge attribute names and named columns into one mapping."""
    merged = {attribute: attribute for attribute in attributes}
    for name in columns:
        if name in merged:
            raise ValueError(f"column '{name}' is given twice")
    return {**merged, **columns}


class _Table:
    """A named set of columns with a schema that is fixed by the first data."""

    def __init__(self, data: ModelData, name: str, names: list[str]):
        if not names:
            raise ValueError(f"table '{name}': pass one or more columns")
        clash = RESERVED & set(names)
        if clash:
            raise ValueError(f"table '{name}': column names {clash} are reserved")
        self.data = data
        self.name = name
        self.names = names
        self.types: dict[str, pa.DataType | None] = dict.fromkeys(names)

    @property
    def schema(self) -> pa.Schema:
        """Return the schema; columns without data yet have type null."""
        return pa.schema([(n, t or pa.null()) for n, t in self.types.items()])

    def _batch(self, columns: dict[str, list]) -> pa.RecordBatch:
        """Build a record batch, fixing each column's type on its first data.

        A column's type can only widen without loss (int to float, also inside
        lists); data recorded earlier gets the wider type when it is read.

        Raises:
            TypeError: if values don't fit a column's type
        """
        arrays = []
        for name in self.names:
            array, known = _to_array(name, columns[name]), self.types[name]
            if known is None or array.type == known:
                if known is None and not _unknown(array.type):
                    self.types[name] = array.type
            elif _unknown(array.type) or _widens(array.type, known):
                array = array.cast(known)
            elif _widens(known, array.type):
                self.types[name] = array.type
            else:
                raise TypeError(
                    f"column '{name}': values of type {array.type} don't fit the "
                    f"column's type {known}"
                )
            arrays.append(array)
        return pa.RecordBatch.from_arrays(arrays, names=self.names)

    def record(self, schedule: Schedule | None = None, manual: bool = False) -> _Table:
        """Keep the history of this table; see ``ModelData.record``."""
        self.data.record(self.name, schedule, manual)
        return self


class StateTable(_Table):
    """State of the model (one row) or of a set of agents (one row per agent).

    Columns are attribute names (dotted paths allowed) or callables taking the
    model or an agent.
    """

    def __init__(
        self,
        data: ModelData,
        name: str,
        source: Any,
        columns: dict[str, str | Callable],
    ):
        """Create a state table; see ``track_model`` and ``track_agents``."""
        self.source = source
        self.per_agent = isinstance(source, AbstractAgentSet)
        if "unique_id" in columns and self.per_agent:
            raise ValueError(f"table '{name}': unique_id is added automatically")
        key = ["unique_id"] if self.per_agent else []
        super().__init__(data, name, [*key, *columns] if columns else [])
        self.getters = {
            column: operator.attrgetter(getter) if isinstance(getter, str) else getter
            for column, getter in columns.items()
        }

    def current(self) -> pa.RecordBatch:
        """Return the current state as a record batch."""
        return self._batch(self.values())

    def values(self) -> dict[str, list]:
        """Return the current state as lists of values, by column."""
        if not self.per_agent:
            return {c: [getter(self.source)] for c, getter in self.getters.items()}
        agents = list(self.source)
        columns = {"unique_id": [agent.unique_id for agent in agents]}
        for column, getter in self.getters.items():
            columns[column] = [getter(agent) for agent in agents]
        return columns


class EventTable(_Table):
    """Events, added as they happen; each row gets the model time it was added at."""

    def __init__(self, data: ModelData, name: str, columns: tuple[str, ...]):
        """Create an event table; see ``ModelData.events``."""
        super().__init__(data, name, list(columns))
        self._pending: list[tuple] = []
        self.recorded = False

    def add_row(self, **row: Any) -> None:
        """Add an event at the current model time.

        Rows are only kept if the table is recorded.
        """
        if row.keys() != set(self.names):
            raise ValueError(f"table '{self.name}': expected columns {self.names}")
        if self.recorded:
            self._pending.append((self.data.model.time, *(row[n] for n in self.names)))
            if len(self._pending) >= _CHUNK_ROWS:
                self.data._compact(self.name)

    def _take_pending(self) -> pa.RecordBatch | None:
        """Return the pending events as a record batch with a time column."""
        if not self._pending:
            return None
        times, *values = zip(*self._pending)
        self._pending = []
        batch = self._batch(dict(zip(self.names, map(list, values))))
        return batch.add_column(0, "time", pa.array(times, pa.float64()))


class FieldTable:
    """An array of fixed shape, such as a property layer, sampled whole."""

    def __init__(self, data: ModelData, name: str, source: Callable[[], np.ndarray]):
        """Create a field table; see ``ModelData.field``."""
        self.data = data
        self.name = name
        self.source = source
        self.shape: tuple[int, ...] | None = None

    def current(self) -> np.ndarray:
        """Return a copy of the current array."""
        array = np.array(self.source())  # copies
        if self.shape is None:
            self.shape = array.shape
        elif array.shape != self.shape:
            raise ValueError(f"field '{self.name}': shape changed to {array.shape}")
        return array

    def record(
        self, schedule: Schedule | None = None, manual: bool = False
    ) -> FieldTable:
        """Keep the history of this field; see ``ModelData.record``."""
        self.data.record(self.name, schedule, manual)
        return self


class ParquetSink:
    """Write recorded tables to Parquet files in a directory, one file per table."""

    def __init__(self, directory: str | Path):
        """Create the sink; files are created when the first rows arrive."""
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._writers: dict[str, pq.ParquetWriter] = {}

    def write(self, name: str, table: pa.Table) -> None:
        """Append rows to the table's file."""
        if name not in self._writers:
            path = self.directory / f"{name}.parquet"
            self._writers[name] = pq.ParquetWriter(path, table.schema)
        self._writers[name].write_table(table)

    def close(self) -> None:
        """Finish all files."""
        for writer in self._writers.values():
            writer.close()
        self._writers.clear()


class ModelData:
    """The observable data of a model, and its recorded history."""

    def __init__(self, model, sinks: tuple = ()):
        """Create the model's data; declare tables with the ``track_*`` methods.

        Args:
            model: the model
            sinks: objects with ``write(name, table)`` and ``close()`` that
                recorded rows are sent to in chunks during a run, and when it
                ends; see ``flush``
        """
        self.model = model
        self.sinks = list(sinks)
        self.tables: dict[str, _Table | FieldTable] = {}
        # recorded history: Arrow batches with a time column, per table
        self._chunks: dict[str, list[pa.RecordBatch]] = {}
        # samples not yet converted to a chunk: (time, values or batch), per table
        self._pending: dict[str, list[tuple[float, Any]]] = {}
        self._pending_rows: dict[str, int] = {}
        self._fields: dict[str, list[tuple[float, np.ndarray]]] = {}
        self._written: dict[str, int] = {}  # chunks already sent to the sinks
        self._last_sample: dict[str, float] = {}
        # tables sampled on the same schedule share one event; this also keeps the
        # sampling callbacks alive, as the event list only holds weak references
        self._samplers: dict[tuple, tuple[Callable, list[str]]] = {}
        model.observe("model", ModelSignals.RUN_ENDED, self._on_run_ended)

    # --- declaring tables
    def _add(self, table):
        if table.name in self.tables:
            raise ValueError(f"table '{table.name}' already exists")
        self.tables[table.name] = table
        return table

    def track_model(
        self, name: str, *attributes: str, **columns: str | Callable
    ) -> StateTable:
        """Track the state of the model in a table with one row.

        Args:
            name: the name of the table
            attributes: model attributes, each recorded in a column of that name
            columns: columns by name: an attribute name or a callable taking the model
        """
        return self._add(
            StateTable(self, name, self.model, _columns(attributes, columns))
        )

    def track_agents(
        self,
        agents: AbstractAgentSet,
        name: str,
        *attributes: str,
        **columns: str | Callable,
    ) -> StateTable:
        """Track the state of a set of agents in a table with one row per agent.

        Args:
            agents: the agents; the table follows the set as it changes
            name: the name of the table
            attributes: agent attributes, each recorded in a column of that name
            columns: columns by name: an attribute name or a callable taking an agent
        """
        return self._add(StateTable(self, name, agents, _columns(attributes, columns)))

    def events(self, name: str, *columns: str) -> EventTable:
        """Declare a table of events; add rows with ``table.add_row(...)``."""
        return self._add(EventTable(self, name, columns))

    def field(self, name: str, source: Callable[[], np.ndarray]) -> FieldTable:
        """Track an array of fixed shape, returned by ``source()``."""
        return self._add(FieldTable(self, name, source))

    def __getitem__(self, name: str) -> _Table | FieldTable:
        """Return a table by name."""
        return self.tables[name]

    # --- recording
    def record(
        self, name: str, schedule: Schedule | None = None, manual: bool = False
    ) -> None:
        """Keep the history of a table.

        A state table is sampled on a schedule, and once more when a run ends
        between samples; so is a field table. A sample is an event at
        ``Priority.LOW``: it runs after all events at its time with a higher
        priority (``DEFAULT`` and ``HIGH``). Other ``LOW`` events at the same
        time run in the order they were scheduled, so one scheduled after
        recording started runs after the sample. With ``manual=True`` a table
        is only sampled when the model calls ``sample()``, e.g. when something
        of interest happens. An event table keeps every row added; it has no
        schedule.

        Args:
            name: the table
            schedule: when to sample; by default every time unit from now. If
                the schedule has no start, sampling starts now.
            manual: only sample when ``sample()`` is called
        """
        if name in self._chunks or name in self._fields:
            raise ValueError(f"table '{name}' is already recorded")
        if manual and schedule is not None:
            raise ValueError(f"table '{name}': pass a schedule or manual, not both")
        table = self.tables[name]
        if isinstance(table, EventTable) and (schedule is not None or manual):
            raise ValueError(f"event table '{name}' takes no schedule")
        if isinstance(table, FieldTable):
            self._fields[name] = []
        else:
            self._chunks[name], self._pending[name] = [], []
            self._pending_rows[name], self._written[name] = 0, 0
        if isinstance(table, EventTable):
            table.recorded = True
        elif not manual:
            self._schedule(name, schedule or Schedule(interval=1))

    def _schedule(self, name: str, schedule: Schedule) -> None:
        if schedule.start is None:
            schedule = Schedule(
                interval=schedule.interval,
                start=self.model.time,
                end=schedule.end,
                count=schedule.count,
            )
        key = (schedule.interval, schedule.start, schedule.end, schedule.count)
        if key in self._samplers:
            self._samplers[key][1].append(name)
            return
        names = [name]
        self._samplers[key] = (sampler := partial(self._sample_all, names), names)
        self.model.schedule_recurring(sampler, schedule, Priority.LOW)

    def _sample_all(self, names: list[str]) -> None:
        for name in names:
            self.sample(name)

    def sample(self, name: str) -> None:
        """Store the current state of a table at the current time.

        A second sample at the same time replaces the first. Small samples are
        buffered and converted to Arrow in chunks, which is much faster than
        converting each one; values that don't fit a column's type are then
        reported when the chunk is converted, not when they are sampled.
        """
        table, now = self.tables[name], self.model.time
        if isinstance(table, FieldTable):
            fields = self._fields[name]
            if fields and fields[-1][0] == now:
                fields.pop()
            fields.append((now, table.current()))
            self._last_sample[name] = now
            return
        buffer, values = self._pending[name], table.values()
        rows = len(next(iter(values.values())))
        known = None not in table.types.values()  # else convert now to fix types
        data = values if rows < _SMALL_SAMPLE and known else table._batch(values)
        if buffer and buffer[-1][0] == now:
            self._pending_rows[name] -= len(buffer[-1][1][table.names[0]])
            buffer[-1] = (now, data)
        else:
            buffer.append((now, data))
        self._pending_rows[name] += rows
        self._last_sample[name] = now
        if self._pending_rows[name] >= _CHUNK_ROWS:
            self._compact(name, keep_last=True)

    def _compact(self, name: str, keep_last: bool = False) -> None:
        """Convert buffered samples or events of a table into chunks.

        Args:
            name: the table
            keep_last: keep the newest sample buffered, as a later sample at the
                same time may still replace it
        """
        table = self.tables[name]
        if isinstance(table, EventTable):
            batch = table._take_pending()
            if batch is not None:
                self._chunks[name].append(batch)
            self._send(name)
            return
        pending = self._pending[name]
        split = len(pending) - 1 if keep_last else len(pending)
        self._chunks[name] += self._convert(self.tables[name], pending[:split])
        self._pending[name] = pending[split:]
        self._pending_rows[name] = sum(
            len(data[self.tables[name].names[0]]) for _, data in self._pending[name]
        )
        self._send(name)

    @staticmethod
    def _convert(table: StateTable, samples: list) -> list[pa.RecordBatch]:
        """Convert samples to batches with a time column.

        Consecutive buffered samples are converted together.
        """
        batches, times, columns = [], [], {c: [] for c in table.names}

        def add(times, data):
            if times:
                batch = data if isinstance(data, pa.RecordBatch) else table._batch(data)
                batches.append(
                    batch.append_column("time", pa.array(times, pa.float64()))
                )

        for time, data in samples:
            if isinstance(data, dict):
                times += [time] * len(data[table.names[0]])
                for column in table.names:
                    columns[column] += data[column]
            else:
                add(times, columns)
                times, columns = [], {c: [] for c in table.names}
                add([time] * len(data), data)
        add(times, columns)
        return batches

    def _on_run_ended(self, signal) -> None:
        """Sample state that changed after the last scheduled sample, then flush."""
        now = self.model.time
        for name in self._samplers_names():
            if self._last_sample.get(name, -np.inf) < now:
                self.sample(name)
        self.flush()

    def _samplers_names(self) -> list[str]:
        return [name for _, names in self._samplers.values() for name in names]

    # --- reading
    def history(self, name: str, since: float | None = None):
        """Return the recorded history of a table.

        Args:
            name: the table
            since: only return samples or events at or after this time

        Returns:
            A ``pyarrow.Table`` with a time column, or for a field table a tuple
            of the sample times and an array of shape ``(n_samples, *shape)``.
        """
        table = self.tables[name]
        if isinstance(table, FieldTable):
            samples = [
                (t, a) for t, a in self._fields[name] if since is None or t >= since
            ]
            arrays = [a for _, a in samples] or [np.empty((0, *(table.shape or (0,))))]
            return np.array([t for t, _ in samples]), np.stack(arrays)
        if isinstance(table, EventTable):
            self._compact(name)
            chunks = self._chunks[name]
        else:
            chunks = self._chunks[name] + self._convert(table, self._pending[name])
        return self._as_table(table, chunks, since)

    @staticmethod
    def _as_table(table: _Table, chunks: list, since: float | None) -> pa.Table:
        time = ("time", pa.float64())
        if isinstance(table, EventTable):
            schema = pa.schema([time, *table.schema])
        else:
            schema = pa.schema([*table.schema, time])
        # chunks from before a column's type was known or widened get the final type
        chunks = [c if c.schema.equals(schema) else c.cast(schema) for c in chunks]
        result = pa.Table.from_batches(chunks, schema)
        if since is not None:
            result = result.filter(pc.field("time") >= since)
        return result

    def to_pandas(self, name: str, **kwargs) -> pd.DataFrame:
        """Return the recorded history of a state or event table as a DataFrame."""
        return self.history(name, **kwargs).to_pandas()

    def to_polars(self, name: str, **kwargs):
        """Return the recorded history of a state or event table as a polars DataFrame.

        Needs polars, which is not a dependency of Mesa.
        """
        import polars as pl  # noqa: PLC0415

        return pl.from_arrow(self.history(name, **kwargs))

    # --- sinks
    def _send(self, name: str) -> None:
        """Send chunks of a table the sinks haven't received yet to the sinks.

        A column whose type widens after its rows were sent can't be written
        to the same file anymore; the sink raises.
        """
        chunks = self._chunks[name][self._written[name] :]
        if not self.sinks or not chunks:
            return
        self._written[name] = len(self._chunks[name])
        rows = self._as_table(self.tables[name], chunks, None)
        for sink in self.sinks:
            sink.write(name, rows)

    def flush(self) -> None:
        """Send all recorded rows the sinks haven't received yet to the sinks.

        Field tables are not written to sinks in this prototype.
        """
        if not self.sinks:
            return
        for name in self._chunks:
            self._compact(name)

    def close(self) -> None:
        """Flush and close the sinks."""
        self.flush()
        for sink in self.sinks:
            sink.close()
