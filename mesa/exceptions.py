"""Mesa-specific exception hierarchy."""


class MesaException(Exception):  # noqa: N818
    """Base class for all Mesa-specific exceptions."""

    def __reduce__(self):
        """Rebuild from the message, since subclasses take other arguments.

        Pickle calls the class with ``self.args``, which holds only the message,
        so an exception raised in a worker process would not reach the parent.
        """
        return Exception.__new__, (type(self), *self.args), self.__dict__


class SpaceException(MesaException):
    """Base exception for errors in the discrete_space module."""


class CellFullException(SpaceException):
    """Raised when attempting to add an agent to a cell with no available capacity."""

    def __init__(self, coordinate):
        """Initialize the exception.

        Args:
            coordinate: The coordinate tuple of the full cell.
        """
        self.coordinate = coordinate
        super().__init__(f"Cell at coordinate {coordinate} is full.")


class CellNotEmptyException(SpaceException):
    """Raised when attempting to remove a cell that contains agents."""

    def __init__(self, coordinate, agent_count):
        """Initialize the exception.

        Args:
            coordinate: The coordinate tuple of the occupied cell.
            agent_count: The number of agents occupying the cell.
        """
        self.coordinate = coordinate
        self.agent_count = agent_count
        agent_label = "agent" if agent_count == 1 else "agents"
        super().__init__(
            f"Cell at coordinate {coordinate} is not empty; it contains "
            f"{agent_count} {agent_label}."
        )


class AgentMissingException(MesaException):
    """Raised when attempting to remove an agent that is not in the cell."""

    def __init__(self, agent, coordinate):
        """Initialize the exception.

        Args:
            agent: The agent instance that was expected.
            coordinate: The coordinate tuple of the cell.
        """
        self.agent = agent
        self.coordinate = coordinate
        super().__init__(f"Agent {agent.unique_id} is not in cell {coordinate}.")


class CellMissingException(SpaceException, KeyError):  # noqa: N818
    """Raised when attempting to access or remove a cell that does not exist.

    It is also a KeyError, as looking up a cell works like looking up a key.
    """

    __str__ = Exception.__str__  # KeyError puts quotes around the message

    def __init__(self, coordinate):
        """Initialize the exception.

        Args:
            coordinate: The coordinate tuple of the missing cell.
        """
        self.coordinate = coordinate
        super().__init__(f"Cell at coordinate {coordinate} does not exist.")


class ConnectionMissingException(SpaceException):
    """Raised when attempting to disconnect a cell that is not connected."""

    def __init__(self, cell, other):
        """Initialize the exception.

        Args:
            cell: The source cell instance.
            other: The target cell instance that was not connected.
        """
        self.cell = cell
        self.other = other
        super().__init__(
            f"Connection between {cell.coordinate} and {other.coordinate} does not exist."
        )


class TableMissingException(MesaException, ValueError):  # noqa: N818
    """Raised when attempting to access a table that does not exist in the DataCollector."""

    def __init__(self, table_name):
        """Initialize the exception.

        Args:
            table_name: The name of the missing table.
        """
        self.table_name = table_name
        super().__init__(f"Table '{table_name}' does not exist.")


class DimensionException(MesaException, ValueError):  # noqa: N818
    """Raised when spatial dimensions do not match expectations or are invalid."""

    def __init__(self, message):
        """Initialize the exception.

        Args:
            message: The error message describing the dimension mismatch.
        """
        super().__init__(message)
