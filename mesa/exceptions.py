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


def _describe_cell(coordinate, node_id=None) -> str:
    """Name a cell by its node if it is in a network, and else by its coordinate.

    The coordinate of a cell in a network only follows from the order of the nodes,
    so it says little to a user. None can't be a node of a NetworkX graph.
    """
    if node_id is not None:
        return f"cell of node {node_id!r}"
    return f"cell at coordinate {coordinate}"


class CellFullException(SpaceException):
    """Raised when attempting to add an agent to a cell with no available capacity."""

    def __init__(self, coordinate, node_id=None):
        """Initialize the exception.

        Args:
            coordinate: The coordinate of the full cell.
            node_id: The node of the cell, if it is in a network.
        """
        self.coordinate = coordinate
        self.node_id = node_id
        super().__init__(f"The {_describe_cell(coordinate, node_id)} is full.")


class CellNotEmptyException(SpaceException):
    """Raised when attempting to remove a cell that contains agents."""

    def __init__(self, coordinate, agent_count, node_id=None):
        """Initialize the exception.

        Args:
            coordinate: The coordinate of the occupied cell.
            agent_count: The number of agents occupying the cell.
            node_id: The node of the cell, if it is in a network.
        """
        self.coordinate = coordinate
        self.node_id = node_id
        self.agent_count = agent_count
        agent_label = "agent" if agent_count == 1 else "agents"
        super().__init__(
            f"The {_describe_cell(coordinate, node_id)} is not empty; it contains "
            f"{agent_count} {agent_label}."
        )


class AgentMissingException(MesaException):
    """Raised when attempting to remove an agent that is not in the cell."""

    def __init__(self, agent, coordinate, node_id=None):
        """Initialize the exception.

        Args:
            agent: The agent instance that was expected.
            coordinate: The coordinate of the cell.
            node_id: The node of the cell, if it is in a network.
        """
        self.agent = agent
        self.coordinate = coordinate
        self.node_id = node_id
        super().__init__(
            f"Agent {agent.unique_id} is not in the "
            f"{_describe_cell(coordinate, node_id)}."
        )


class CellMissingException(SpaceException, KeyError):  # noqa: N818
    """Raised when attempting to access or remove a cell that does not exist.

    It is also a KeyError, as looking up a cell works like looking up a key.
    """

    __str__ = Exception.__str__  # KeyError puts quotes around the message

    def __init__(self, coordinate=None, node_id=None):
        """Initialize the exception.

        Args:
            coordinate: The coordinate of the missing cell.
            node_id: The node of the missing cell, if it was looked up in a network.
        """
        self.coordinate = coordinate
        self.node_id = node_id
        super().__init__(f"The {_describe_cell(coordinate, node_id)} does not exist.")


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
        names = [_describe_cell(c.coordinate, c._node_id) for c in (cell, other)]
        super().__init__(f"The {names[0]} is not connected to the {names[1]}.")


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
